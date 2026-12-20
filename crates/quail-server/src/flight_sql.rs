use std::collections::BTreeSet;
use std::sync::Arc;

use arrow::array::{ArrayRef, Int32Array, RecordBatch, StringArray, UInt8Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::ipc::writer::IpcWriteOptions;
use arrow_flight::error::FlightError;
use arrow_flight::sql::metadata::{SqlInfoDataBuilder, XdbcTypeInfo, XdbcTypeInfoDataBuilder};
use arrow_flight::sql::{
    ActionCreatePreparedStatementRequest, ActionCreatePreparedStatementResult, Any, Command,
    CommandStatementIngest, DoPutPreparedStatementResult, DoPutUpdateResult, Nullable,
    ProstMessageExt, Searchable, SqlInfo, SqlSupportedTransaction, XdbcDataType,
};
use arrow_flight::{IpcMessage, SchemaAsIpc};
use datafusion::catalog::TableProvider;
use datafusion::common::{
    Constraint, DataFusionError, Result, ScalarValue, TableReference, not_impl_err,
    plan_datafusion_err, plan_err,
};
use datafusion::datasource::MemTable;
use datafusion::logical_expr::TableType;
use prost::Message;
use quail::Session;

pub(crate) const DIALECT_HEADER: &str = "x-quail-dialect";
pub(crate) const DIALECT: &str = "snowflake";
const IF_NOT_EXIST_CREATE: i32 = 1;
const IF_EXISTS_APPEND: i32 = 2;
const IF_EXISTS_REPLACE: i32 = 3;

pub(crate) fn command(bytes: &[u8]) -> Option<Command> {
    match Command::try_from(Any::decode(bytes).ok()?).ok()? {
        Command::Unknown(_) => None,
        command => Some(command),
    }
}

struct Statement {
    sql: String,
    dialect: String,
}

impl Statement {
    fn held(handle: &[u8]) -> Result<Self> {
        let held: serde_json::Value = serde_json::from_slice(handle)
            .map_err(|_| plan_datafusion_err!("the handle names no prepared statement"))?;
        match (held["sql"].as_str(), held["dialect"].as_str()) {
            (Some(sql), Some(dialect)) => Ok(Self {
                sql: sql.to_string(),
                dialect: dialect.to_string(),
            }),
            _ => plan_err!("the handle names no prepared statement"),
        }
    }

    fn asked(command: &Command, dialect: &str) -> Result<Option<Self>> {
        match command {
            Command::CommandStatementQuery(asked) => Ok(Some(Self {
                sql: asked.query.clone(),
                dialect: dialect.to_string(),
            })),
            Command::CommandPreparedStatementQuery(asked) => {
                Self::held(&asked.prepared_statement_handle).map(Some)
            }
            _ => Ok(None),
        }
    }

    fn handle(&self) -> Vec<u8> {
        serde_json::json!({"sql": self.sql, "dialect": self.dialect})
            .to_string()
            .into_bytes()
    }

    fn schema(&self, session: &Session) -> Result<SchemaRef> {
        session.schema(&self.sql, Some(&self.dialect))
    }

    fn bound(&self, session: &Session, parameters: &RecordBatch, row: usize) -> Result<Self> {
        let values = (parameters.columns().iter())
            .map(|column| ScalarValue::try_from_array(column, row))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            sql: session.bind(&self.sql, Some(&self.dialect), &values)?,
            dialect: self.dialect.clone(),
        })
    }

    fn run(&self, session: &Session) -> Result<i64> {
        let (_, batches) = session.sql_in_dialect(&self.sql, Some(&self.dialect))?;
        Ok(batches.iter().map(|batch| batch.num_rows() as i64).sum())
    }
}

pub(crate) fn schema_message(schema: &SchemaRef) -> Result<Vec<u8>> {
    let IpcMessage(message) = SchemaAsIpc::new(schema, &IpcWriteOptions::default()).try_into()?;
    Ok(message.to_vec())
}

pub(crate) fn planned(
    session: &Session,
    asked: &[u8],
    dialect: &str,
) -> Result<Option<(SchemaRef, Vec<u8>)>> {
    let Some(command) = command(asked) else {
        return Ok(None);
    };
    if let Some(statement) = Statement::asked(&command, dialect)? {
        return Ok(Some((statement.schema(session)?, statement.handle())));
    }
    Ok(metadata(session, command)?.map(|batch| (batch.schema(), asked.to_vec())))
}

pub(crate) fn prepared(session: &Session, body: &[u8], dialect: &str) -> Result<Vec<u8>> {
    let asked: ActionCreatePreparedStatementRequest = Any::decode(body)
        .ok()
        .and_then(|asked| asked.unpack().ok().flatten())
        .ok_or_else(|| plan_datafusion_err!("the body is no statement to prepare"))?;
    let statement = Statement {
        sql: session.number_parameters(&asked.query, Some(dialect))?,
        dialect: dialect.to_string(),
    };
    let parameters = session.parameter_types(&statement.sql, Some(dialect))?;
    let parameters: Vec<Field> = (parameters.into_iter().enumerate())
        .map(|(index, kind)| {
            let kind = kind.unwrap_or(DataType::Utf8);
            Field::new(format!("${}", index + 1), kind, true)
        })
        .collect();
    let found = ActionCreatePreparedStatementResult {
        prepared_statement_handle: statement.handle().into(),
        dataset_schema: schema_message(&statement.schema(session)?)?.into(),
        parameter_schema: schema_message(&Arc::new(Schema::new(parameters)))?.into(),
    };
    Ok(found.as_any().encode_to_vec())
}

pub(crate) fn runs_a_query(command: &Command) -> bool {
    match command {
        Command::CommandStatementUpdate(_) | Command::CommandPreparedStatementUpdate(_) => true,
        Command::CommandStatementIngest(asked) => (asked.table_definition_options)
            .is_some_and(|found| found.if_exists == IF_EXISTS_APPEND),
        _ => false,
    }
}

pub(crate) fn put(
    session: &Session,
    command: Command,
    dialect: &str,
    uploaded: Option<(SchemaRef, Vec<RecordBatch>)>,
    identity: &str,
) -> Result<Vec<u8>> {
    let rows: Vec<(RecordBatch, usize)> = (uploaded.iter())
        .flat_map(|(_, batches)| batches)
        .flat_map(|batch| (0..batch.num_rows()).map(move |row| (batch.clone(), row)))
        .collect();
    let counted = |record_count: i64| DoPutUpdateResult { record_count }.encode_to_vec();
    match command {
        Command::CommandStatementIngest(asked) => {
            let (schema, batches) =
                uploaded.ok_or_else(|| plan_datafusion_err!("the ingest sent no table"))?;
            ingest(session, &asked, schema, batches, identity).map(counted)
        }
        Command::CommandStatementUpdate(asked) => {
            let statement = Statement {
                sql: asked.query,
                dialect: dialect.to_string(),
            };
            statement.run(session).map(counted)
        }
        Command::CommandPreparedStatementUpdate(asked) => {
            let statement = Statement::held(&asked.prepared_statement_handle)?;
            if rows.is_empty() {
                return statement.run(session).map(counted);
            }
            let mut record_count = 0;
            for (parameters, row) in &rows {
                record_count += statement.bound(session, parameters, *row)?.run(session)?;
            }
            Ok(counted(record_count))
        }
        Command::CommandPreparedStatementQuery(asked) => {
            let statement = Statement::held(&asked.prepared_statement_handle)?;
            let statement = match rows.first() {
                Some((parameters, row)) => statement.bound(session, parameters, *row)?,
                None => statement,
            };
            let found = DoPutPreparedStatementResult {
                prepared_statement_handle: Some(statement.handle().into()),
            };
            Ok(found.encode_to_vec())
        }
        _ => not_impl_err!("Quail Server takes no such upload"),
    }
}

fn id_column(table: &Arc<dyn TableProvider>) -> Option<String> {
    let schema = table.schema();
    let keys = table.constraints()?.iter().find_map(|found| match found {
        Constraint::PrimaryKey(keys) => Some(keys.clone()),
        Constraint::Unique(_) => None,
    })?;
    Some(schema.field(*keys.first()?).name().clone())
}

fn ingest(
    session: &Session,
    asked: &CommandStatementIngest,
    schema: SchemaRef,
    mut batches: Vec<RecordBatch>,
    identity: &str,
) -> Result<i64> {
    let name = &asked.table;
    if asked.catalog.is_some() || asked.schema.is_some() {
        return plan_err!("Quail Server ingests the table {name} into its default schema only");
    }
    let record_count = batches.iter().map(|batch| batch.num_rows() as i64).sum();
    let tables = session.tables()?;
    let existing = (tables.iter()).find(|(table, _)| table.table() == name);
    let (if_exists, if_not_exist) = (asked.table_definition_options)
        .map(|options| (options.if_exists, options.if_not_exist))
        .unwrap_or_default();
    let mut id = None;
    match (existing, if_exists, if_not_exist) {
        (Some(_), IF_EXISTS_REPLACE, _) => {}
        (Some((table, held)), IF_EXISTS_APPEND, _) => {
            if held.schema().fields() != schema.fields() {
                return plan_err!("the rows differ from the columns of the table {table}");
            }
            let quoted = TableReference::bare(name.as_str()).to_quoted_string();
            let (_, rows) = session.sql_in_dialect(&format!("SELECT * FROM {quoted}"), None)?;
            let rows = (rows.into_iter())
                .map(|batch| RecordBatch::try_new(Arc::clone(&schema), batch.columns().to_vec()))
                .collect::<Result<Vec<_>, _>>()?;
            id = id_column(held);
            batches.splice(0..0, rows);
        }
        (Some(_), _, _) => return plan_err!("the table {name} already exists"),
        (None, _, IF_NOT_EXIST_CREATE) => {}
        (None, _, _) => return plan_err!("no table {name}"),
    }
    let table = MemTable::try_new(schema, vec![batches])?;
    if existing.is_some() {
        session.deregister_table(name)?;
    }
    session.register_scanned_table(name, Arc::new(table), id.as_deref(), identity)?;
    Ok(record_count)
}

fn external(error: FlightError) -> DataFusionError {
    DataFusionError::External(Box::new(error))
}

fn texts(values: Vec<Option<String>>) -> ArrayRef {
    Arc::new(StringArray::from(values))
}

fn keys(names: &[(&str, DataType, bool)], columns: Vec<ArrayRef>) -> Result<RecordBatch> {
    let fields: Vec<Field> = (names.iter())
        .map(|(name, kind, nullable)| Field::new(*name, kind.clone(), *nullable))
        .collect();
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns,
    )?)
}

fn foreign_keys() -> Result<RecordBatch> {
    let text = |name: &'static str, nullable: bool| (name, DataType::Utf8, nullable);
    let names = [
        text("pk_catalog_name", true),
        text("pk_db_schema_name", true),
        text("pk_table_name", false),
        text("pk_column_name", false),
        text("fk_catalog_name", true),
        text("fk_db_schema_name", true),
        text("fk_table_name", false),
        text("fk_column_name", false),
        ("key_sequence", DataType::Int32, false),
        text("fk_key_name", true),
        text("pk_key_name", true),
        ("update_rule", DataType::UInt8, false),
        ("delete_rule", DataType::UInt8, false),
    ];
    let columns = (names.iter())
        .map(|(_, kind, _)| match kind {
            DataType::Int32 => Arc::new(Int32Array::from(Vec::<i32>::new())) as ArrayRef,
            DataType::UInt8 => Arc::new(UInt8Array::from(Vec::<u8>::new())),
            _ => texts(Vec::new()),
        })
        .collect();
    keys(&names, columns)
}

fn type_info() -> Result<arrow_flight::sql::metadata::XdbcTypeInfoData> {
    let mut found = XdbcTypeInfoDataBuilder::new();
    let kinds = [
        ("VARCHAR", XdbcDataType::XdbcVarchar, Some("'")),
        ("BIGINT", XdbcDataType::XdbcBigint, None),
        ("INTEGER", XdbcDataType::XdbcInteger, None),
        ("DOUBLE", XdbcDataType::XdbcDouble, None),
        ("FLOAT", XdbcDataType::XdbcFloat, None),
        ("BOOLEAN", XdbcDataType::XdbcBit, None),
        ("DATE", XdbcDataType::XdbcDate, Some("'")),
        ("TIMESTAMP", XdbcDataType::XdbcTimestamp, Some("'")),
        ("VARBINARY", XdbcDataType::XdbcVarbinary, None),
    ];
    for (name, kind, quote) in kinds {
        found.append(XdbcTypeInfo {
            type_name: name.to_string(),
            data_type: kind,
            literal_prefix: quote.map(str::to_string),
            literal_suffix: quote.map(str::to_string),
            nullable: Nullable::NullabilityNullable,
            case_sensitive: quote.is_some(),
            searchable: Searchable::Full,
            sql_data_type: kind,
            ..Default::default()
        });
    }
    found.build().map_err(external)
}

pub(crate) fn metadata(session: &Session, command: Command) -> Result<Option<RecordBatch>> {
    let kind = |table: &Arc<dyn TableProvider>| match table.table_type() {
        TableType::Base => "TABLE",
        TableType::View => "VIEW",
        TableType::Temporary => "LOCAL TEMPORARY",
    };
    let batch = match command {
        Command::CommandGetSqlInfo(asked) => {
            let mut infos = SqlInfoDataBuilder::new();
            infos.append(SqlInfo::FlightSqlServerName, "Quail Server");
            infos.append(SqlInfo::FlightSqlServerVersion, env!("CARGO_PKG_VERSION"));
            infos.append(SqlInfo::FlightSqlServerArrowVersion, "1.3");
            infos.append(SqlInfo::FlightSqlServerReadOnly, false);
            infos.append(SqlInfo::FlightSqlServerSql, true);
            infos.append(SqlInfo::FlightSqlServerSubstrait, false);
            infos.append(
                SqlInfo::FlightSqlServerTransaction,
                SqlSupportedTransaction::None as i32,
            );
            infos.append(SqlInfo::FlightSqlServerCancel, true);
            infos.append(SqlInfo::SqlIdentifierQuoteChar, "\"");
            let infos = infos.build().map_err(external)?;
            asked.into_builder(&infos).build().map_err(external)?
        }
        Command::CommandGetXdbcTypeInfo(asked) => {
            (asked.into_builder(&type_info()?).build()).map_err(external)?
        }
        Command::CommandGetTableTypes(asked) => {
            let mut found = asked.into_builder();
            found.append("TABLE");
            found.append("VIEW");
            found.build().map_err(external)?
        }
        Command::CommandGetCatalogs(asked) => {
            let mut found = asked.into_builder();
            let tables = session.tables()?;
            let catalogs: BTreeSet<&str> = (tables.iter())
                .filter_map(|(table, _)| table.catalog())
                .collect();
            for catalog in catalogs {
                found.append(catalog);
            }
            found.build().map_err(external)?
        }
        Command::CommandGetDbSchemas(asked) => {
            let mut found = asked.into_builder();
            let tables = session.tables()?;
            let schemas: BTreeSet<(&str, &str)> = (tables.iter())
                .filter_map(|(table, _)| Some((table.catalog()?, table.schema()?)))
                .collect();
            for (catalog, schema) in schemas {
                found.append(catalog, schema);
            }
            found.build().map_err(external)?
        }
        Command::CommandGetTables(asked) => {
            let mut found = asked.into_builder();
            for (table, held) in session.tables()? {
                let (catalog, schema) = (table.catalog(), table.schema());
                found
                    .append(
                        catalog.unwrap_or_default(),
                        schema.unwrap_or_default(),
                        table.table(),
                        kind(&held),
                        &held.schema(),
                    )
                    .map_err(external)?;
            }
            found.build().map_err(external)?
        }
        Command::CommandGetPrimaryKeys(asked) => {
            let tables = session.tables()?;
            let wanted = |part: &Option<String>, found: Option<&str>| {
                part.as_deref().is_none_or(|part| Some(part) == found)
            };
            let found: Vec<(&TableReference, String)> = (tables.iter())
                .filter(|(table, _)| {
                    table.table() == asked.table
                        && wanted(&asked.catalog, table.catalog())
                        && wanted(&asked.db_schema, table.schema())
                })
                .filter_map(|(table, held)| Some((table, id_column(held)?)))
                .collect();
            let part = |part: fn(&TableReference) -> Option<&str>| {
                texts(
                    (found
                        .iter()
                        .map(|(table, _)| part(table).map(str::to_string)))
                    .collect(),
                )
            };
            let names = [
                ("catalog_name", DataType::Utf8, true),
                ("db_schema_name", DataType::Utf8, true),
                ("table_name", DataType::Utf8, false),
                ("column_name", DataType::Utf8, false),
                ("key_name", DataType::Utf8, true),
                ("key_sequence", DataType::Int32, false),
            ];
            let columns = vec![
                part(|table| table.catalog()),
                part(|table| table.schema()),
                part(|table| Some(table.table())),
                texts((found.iter().map(|(_, column)| Some(column.clone()))).collect()),
                texts(vec![None; found.len()]),
                Arc::new(Int32Array::from(vec![1; found.len()])),
            ];
            keys(&names, columns)?
        }
        Command::CommandGetExportedKeys(_)
        | Command::CommandGetImportedKeys(_)
        | Command::CommandGetCrossReference(_) => foreign_keys()?,
        _ => return Ok(None),
    };
    Ok(Some(batch))
}
