use std::collections::BTreeSet;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Int32Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::ipc::reader::StreamReader;
use arrow::ipc::writer::{IpcWriteOptions, StreamWriter};
use arrow_flight::error::FlightError;
use arrow_flight::sql::metadata::{SqlInfoDataBuilder, XdbcTypeInfo, XdbcTypeInfoDataBuilder};
use arrow_flight::sql::{
    ActionCreatePreparedStatementRequest, ActionCreatePreparedStatementResult, Any, Command,
    CommandStatementIngest, DoPutPreparedStatementResult, DoPutUpdateResult, Nullable,
    ProstMessageExt, Searchable, SqlInfo, SqlSupportedTransaction, XdbcDataType,
};
use arrow_flight::{IpcMessage, SchemaAsIpc};
use base64::Engine;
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
    parameters: Option<RecordBatch>,
}

impl Statement {
    fn new(sql: String, dialect: &str) -> Self {
        Self {
            sql,
            dialect: dialect.to_string(),
            parameters: None,
        }
    }

    fn held(handle: &[u8]) -> Result<Self> {
        let unknown = || plan_datafusion_err!("the handle names no prepared statement");
        let held: serde_json::Value = serde_json::from_slice(handle).map_err(|_| unknown())?;
        let (Some(sql), Some(dialect)) = (held["sql"].as_str(), held["dialect"].as_str()) else {
            return Err(unknown());
        };
        let parameters = match held["parameters"].as_str() {
            Some(encoded) => {
                let stream = (base64::engine::general_purpose::STANDARD.decode(encoded))
                    .map_err(|_| unknown())?;
                let mut rows = StreamReader::try_new(stream.as_slice(), None)?;
                Some(rows.next().ok_or_else(unknown)??)
            }
            None => None,
        };
        Ok(Self {
            parameters,
            ..Self::new(sql.to_string(), dialect)
        })
    }

    fn asked(command: &Command, dialect: &str) -> Result<Option<Self>> {
        match command {
            Command::CommandStatementQuery(asked) => {
                Ok(Some(Self::new(asked.query.clone(), dialect)))
            }
            Command::CommandPreparedStatementQuery(asked) => {
                Self::held(&asked.prepared_statement_handle).map(Some)
            }
            _ => Ok(None),
        }
    }

    fn handle(&self) -> Result<Vec<u8>> {
        let mut held = serde_json::json!({"sql": self.sql, "dialect": self.dialect});
        if let Some(parameters) = &self.parameters {
            let mut stream = StreamWriter::try_new(Vec::new(), &parameters.schema())?;
            stream.write(parameters)?;
            let encoded = base64::engine::general_purpose::STANDARD.encode(stream.into_inner()?);
            held["parameters"] = serde_json::json!(encoded);
        }
        Ok(held.to_string().into_bytes())
    }

    fn values(&self) -> Result<Vec<ScalarValue>> {
        let columns = self.parameters.iter().flat_map(|row| row.columns());
        columns
            .map(|column| ScalarValue::try_from_array(column, 0))
            .collect()
    }

    fn schema(&self, session: &Session) -> Result<SchemaRef> {
        session.schema(&self.sql, Some(&self.dialect), &self.values()?)
    }

    fn run(&self, session: &Session) -> Result<i64> {
        let (_, batches) =
            session.sql_in_dialect(&self.sql, Some(&self.dialect), &self.values()?)?;
        Ok(batches.iter().map(|batch| batch.num_rows() as i64).sum())
    }
}

pub(crate) fn rows(session: &Session, ticket: &[u8]) -> Result<quail::RowStream> {
    let statement = Statement::held(ticket)?;
    session.sql_stream(
        &statement.sql,
        Some(&statement.dialect),
        &statement.values()?,
    )
}

pub(crate) fn ran(session: &Session, ticket: &[u8]) -> Result<()> {
    Statement::held(ticket)?.run(session).map(|_| ())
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
        return Ok(Some((statement.schema(session)?, statement.handle()?)));
    }
    Ok(metadata_schema(command)?.map(|schema| (schema, asked.to_vec())))
}

pub(crate) fn prepared(session: &Session, body: &[u8], dialect: &str) -> Result<Vec<u8>> {
    let asked: ActionCreatePreparedStatementRequest = Any::decode(body)
        .ok()
        .and_then(|asked| asked.unpack().ok().flatten())
        .ok_or_else(|| plan_datafusion_err!("the body is no statement to prepare"))?;
    let statement = Statement::new(
        session.number_parameters(&asked.query, Some(dialect))?,
        dialect,
    );
    let parameters = session.parameter_types(&statement.sql, Some(dialect))?;
    let parameters: Vec<Field> = (parameters.into_iter().enumerate())
        .map(|(index, kind)| {
            let kind = kind.unwrap_or(DataType::Utf8);
            Field::new(format!("${}", index + 1), kind, true)
        })
        .collect();
    let found = ActionCreatePreparedStatementResult {
        prepared_statement_handle: statement.handle()?.into(),
        dataset_schema: schema_message(&statement.schema(session)?)?.into(),
        parameter_schema: schema_message(&Arc::new(Schema::new(parameters)))?.into(),
    };
    Ok(found.as_any().encode_to_vec())
}

pub(crate) fn runs_a_query(command: &Command) -> bool {
    matches!(
        command,
        Command::CommandStatementUpdate(_) | Command::CommandPreparedStatementUpdate(_)
    )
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
        Command::CommandStatementUpdate(asked) => Statement::new(asked.query, dialect)
            .run(session)
            .map(counted),
        Command::CommandPreparedStatementUpdate(asked) => {
            let mut statement = Statement::held(&asked.prepared_statement_handle)?;
            if rows.is_empty() {
                return statement.run(session).map(counted);
            }
            let mut record_count = 0;
            for (parameters, row) in &rows {
                statement.parameters = Some(parameters.slice(*row, 1));
                record_count += statement.run(session)?;
            }
            Ok(counted(record_count))
        }
        Command::CommandPreparedStatementQuery(asked) => {
            let mut statement = Statement::held(&asked.prepared_statement_handle)?;
            statement.parameters =
                (rows.first()).map(|(parameters, row)| parameters.slice(*row, 1));
            let found = DoPutPreparedStatementResult {
                prepared_statement_handle: Some(statement.handle()?.into()),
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
    let table = TableReference::bare(name.as_str());
    let existing = session.table(&table)?;
    let (if_exists, if_not_exist) = (asked.table_definition_options)
        .map(|options| (options.if_exists, options.if_not_exist))
        .unwrap_or_default();
    let mut id = None;
    match (&existing, if_exists, if_not_exist) {
        (Some(_), IF_EXISTS_REPLACE, _) => {}
        (Some(held), IF_EXISTS_APPEND, _) => {
            if held.schema().fields() != schema.fields() {
                return plan_err!("the rows differ from the columns of the table {name}");
            }
            let rows = (session.rows(&table)?.into_iter())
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

fn keys(names: &[(&str, DataType, bool)], columns: Option<Vec<ArrayRef>>) -> Result<RecordBatch> {
    let fields: Vec<Field> = (names.iter())
        .map(|(name, kind, nullable)| Field::new(*name, kind.clone(), *nullable))
        .collect();
    let schema = Arc::new(Schema::new(fields));
    match columns {
        Some(columns) => Ok(RecordBatch::try_new(schema, columns)?),
        None => Ok(RecordBatch::new_empty(schema)),
    }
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
    keys(&names, None)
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

fn liked<'a>(pattern: &Option<String>, names: impl Iterator<Item = &'a str>) -> Result<Vec<bool>> {
    let names = StringArray::from_iter_values(names);
    let Some(pattern) = pattern else {
        return Ok(vec![true; names.len()]);
    };
    let liked = arrow::compute::like(&names, &StringArray::new_scalar(pattern.as_str()))?;
    Ok(liked.iter().map(|liked| liked == Some(true)).collect())
}

fn kind(kind: TableType) -> &'static str {
    match kind {
        TableType::Base => "TABLE",
        TableType::View => "VIEW",
        TableType::Temporary => "LOCAL TEMPORARY",
    }
}

const PRIMARY_KEYS: [(&str, DataType, bool); 6] = [
    ("catalog_name", DataType::Utf8, true),
    ("db_schema_name", DataType::Utf8, true),
    ("table_name", DataType::Utf8, false),
    ("column_name", DataType::Utf8, false),
    ("key_name", DataType::Utf8, true),
    ("key_sequence", DataType::Int32, false),
];

fn server_info() -> Result<arrow_flight::sql::metadata::SqlInfoData> {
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
    infos.build().map_err(external)
}

fn metadata_schema(command: Command) -> Result<Option<SchemaRef>> {
    Ok(Some(match command {
        Command::CommandGetSqlInfo(asked) => asked.into_builder(&server_info()?).schema(),
        Command::CommandGetXdbcTypeInfo(asked) => asked.into_builder(&type_info()?).schema(),
        Command::CommandGetTableTypes(asked) => asked.into_builder().schema(),
        Command::CommandGetCatalogs(asked) => asked.into_builder().schema(),
        Command::CommandGetDbSchemas(asked) => asked.into_builder().schema(),
        Command::CommandGetTables(asked) => asked.into_builder().schema(),
        Command::CommandGetPrimaryKeys(_) => keys(&PRIMARY_KEYS, None)?.schema(),
        Command::CommandGetExportedKeys(_)
        | Command::CommandGetImportedKeys(_)
        | Command::CommandGetCrossReference(_) => foreign_keys()?.schema(),
        _ => return Ok(None),
    }))
}

pub(crate) fn metadata(session: &Session, command: Command) -> Result<Option<RecordBatch>> {
    let wanted = |part: &Option<String>, found: Option<&str>| {
        part.as_deref().is_none_or(|part| Some(part) == found)
    };
    let batch = match command {
        Command::CommandGetSqlInfo(asked) => {
            (asked.into_builder(&server_info()?).build()).map_err(external)?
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
            let tables = session.tables()?;
            let schemas = (tables.iter()).map(|(table, _)| table.schema().unwrap_or_default());
            let in_schema = liked(&asked.db_schema_filter_pattern, schemas)?;
            let names = tables.iter().map(|(table, _)| table.table());
            let named = liked(&asked.table_name_filter_pattern, names)?;
            let (catalog, with_columns) = (asked.catalog.clone(), asked.include_schema);
            let mut found = asked.into_builder();
            let empty = Arc::new(Schema::empty());
            for (index, (table, held)) in tables.iter().enumerate() {
                if !(in_schema[index] && named[index] && wanted(&catalog, table.catalog())) {
                    continue;
                }
                let columns = match with_columns {
                    true => match session.table(table) {
                        Ok(Some(held)) => held.schema(),
                        _ => continue,
                    },
                    false => Arc::clone(&empty),
                };
                found
                    .append(
                        table.catalog().unwrap_or_default(),
                        table.schema().unwrap_or_default(),
                        table.table(),
                        kind(*held),
                        &columns,
                    )
                    .map_err(external)?;
            }
            found.build().map_err(external)?
        }
        Command::CommandGetPrimaryKeys(asked) => {
            let tables = session.tables()?;
            let mut found: Vec<(&TableReference, String)> = Vec::new();
            for (table, _) in &tables {
                let asked_for = table.table() == asked.table
                    && wanted(&asked.catalog, table.catalog())
                    && wanted(&asked.db_schema, table.schema());
                if asked_for && let Some(id) = session.table(table)?.as_ref().and_then(id_column) {
                    found.push((table, id));
                }
            }
            let part = |part: fn(&TableReference) -> Option<&str>| {
                texts(
                    (found
                        .iter()
                        .map(|(table, _)| part(table).map(str::to_string)))
                    .collect(),
                )
            };
            let columns = vec![
                part(|table| table.catalog()),
                part(|table| table.schema()),
                part(|table| Some(table.table())),
                texts((found.iter().map(|(_, column)| Some(column.clone()))).collect()),
                texts(vec![None; found.len()]),
                Arc::new(Int32Array::from(vec![1; found.len()])) as ArrayRef,
            ];
            keys(&PRIMARY_KEYS, Some(columns))?
        }
        Command::CommandGetExportedKeys(_)
        | Command::CommandGetImportedKeys(_)
        | Command::CommandGetCrossReference(_) => foreign_keys()?,
        _ => return Ok(None),
    };
    Ok(Some(batch))
}
