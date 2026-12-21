use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Int32Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::ipc::writer::IpcWriteOptions;
use arrow_flight::error::FlightError;
use arrow_flight::sql::metadata::{
    SqlInfoData, SqlInfoDataBuilder, XdbcTypeInfo, XdbcTypeInfoDataBuilder,
};
use arrow_flight::sql::{
    ActionClosePreparedStatementRequest, ActionCreatePreparedStatementRequest,
    ActionCreatePreparedStatementResult, Any, Command, Nullable, ProstMessageExt, Searchable,
    SqlInfo, SqlSupportedCaseSensitivity, TicketStatementQuery, XdbcDataType,
};
use arrow_flight::{IpcMessage, SchemaAsIpc};
use datafusion::common::{DataFusionError, Result, TableReference, plan_datafusion_err};
use datafusion::logical_expr::TableType;
use prost::Message;
use quail::Session;

use crate::statement::{Statement, plain_schema};
use crate::uploads::id_column;

pub(crate) const DIALECT_HEADER: &str = "x-quail-dialect";
pub(crate) const DIALECT: &str = "snowflake";

pub(crate) fn command(bytes: &[u8]) -> Option<Command> {
    match Command::try_from(Any::decode(bytes).ok()?).ok()? {
        Command::Unknown(_) => None,
        command => Some(command),
    }
}

pub(crate) fn ticket(handle: Vec<u8>) -> Vec<u8> {
    let ticket = TicketStatementQuery {
        statement_handle: handle.into(),
    };
    ticket.as_any().encode_to_vec()
}

pub(crate) fn schema_message(schema: &Schema) -> Result<Vec<u8>> {
    let schema = plain_schema(schema);
    let IpcMessage(message) = SchemaAsIpc::new(&schema, &IpcWriteOptions::default()).try_into()?;
    Ok(message.to_vec())
}

fn asked<T: ProstMessageExt>(body: &[u8]) -> Result<T> {
    let asked = Any::decode(body).ok();
    asked
        .and_then(|asked| asked.unpack().ok().flatten())
        .ok_or_else(|| plan_datafusion_err!("the action's body is no such request"))
}

pub(crate) fn prepare(body: &[u8]) -> Result<String> {
    let asked: ActionCreatePreparedStatementRequest = asked(body)?;
    Ok(asked.query)
}

pub(crate) fn prepared(
    session: &Session,
    query: &str,
    dialect: &str,
    hold: impl FnOnce(Statement) -> Vec<u8>,
) -> Result<Vec<u8>> {
    let (statement, parameters) = Statement::prepared(session, query, dialect)?;
    let rows = statement.schema(session, false)?;
    let rows = rows.unwrap_or_else(|| Arc::new(Schema::empty()));
    let found = ActionCreatePreparedStatementResult {
        prepared_statement_handle: hold(statement).into(),
        dataset_schema: schema_message(&rows)?.into(),
        parameter_schema: schema_message(&parameters)?.into(),
    };
    Ok(found.as_any().encode_to_vec())
}

pub(crate) fn closed(body: &[u8]) -> Result<Vec<u8>> {
    let asked: ActionClosePreparedStatementRequest = asked(body)?;
    Ok(asked.prepared_statement_handle.to_vec())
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

const NUMERIC_FUNCTIONS: [&str; 12] = [
    "abs", "ceil", "exp", "floor", "ln", "log", "pi", "power", "random", "round", "sqrt", "trunc",
];
const STRING_FUNCTIONS: [&str; 12] = [
    "concat",
    "length",
    "lower",
    "ltrim",
    "regexp_replace",
    "replace",
    "rtrim",
    "split_part",
    "strpos",
    "substr",
    "trim",
    "upper",
];
const SYSTEM_FUNCTIONS: [&str; 4] = ["arrow_typeof", "coalesce", "nullif", "version"];
const DATETIME_FUNCTIONS: [&str; 6] = [
    "current_date",
    "date_part",
    "date_trunc",
    "now",
    "to_date",
    "to_timestamp",
];

fn server_info(session: &Session, max_statement_bytes: usize) -> Result<SqlInfoData> {
    use SqlInfo::*;

    let held = |names: &[&str]| -> Vec<String> {
        let names = names.iter().filter(|name| session.has_function(name));
        names.map(|name| name.to_string()).collect()
    };
    let mut infos = SqlInfoDataBuilder::new();
    infos.append(FlightSqlServerName, "Quail Server");
    infos.append(FlightSqlServerVersion, env!("CARGO_PKG_VERSION"));
    infos.append(FlightSqlServerArrowVersion, "1.3");
    infos.append(SqlIdentifierQuoteChar, "\"");
    infos.append(SqlSearchStringEscape, "\\");
    infos.append(SqlExtraNameCharacters, "");
    infos.append(SqlSchemaTerm, "schema");
    infos.append(SqlProcedureTerm, "procedure");
    infos.append(SqlCatalogTerm, "catalog");
    infos.append(SqlKeywords, Vec::<String>::new());
    infos.append(SqlNumericFunctions, held(&NUMERIC_FUNCTIONS));
    infos.append(SqlStringFunctions, held(&STRING_FUNCTIONS));
    infos.append(SqlSystemFunctions, held(&SYSTEM_FUNCTIONS));
    infos.append(SqlDatetimeFunctions, held(&DATETIME_FUNCTIONS));
    infos.append(SqlSupportsConvert, HashMap::<i32, Vec<i32>>::new());
    for (info, held) in [
        (FlightSqlServerReadOnly, false),
        (FlightSqlServerSql, true),
        (FlightSqlServerSubstrait, false),
        (FlightSqlServerCancel, true),
        (FlightSqlServerBulkIngestion, true),
        (FlightSqlServerIngestTransactionsSupported, false),
        (SqlDdlCatalog, false),
        (SqlDdlSchema, true),
        (SqlDdlTable, true),
        (SqlAllTablesAreSelectable, true),
        (SqlSupportsColumnAliasing, true),
        (SqlNullPlusNullIsNull, true),
        (SqlSupportsTableCorrelationNames, true),
        (SqlSupportsDifferentTableCorrelationNames, false),
        (SqlSupportsExpressionsInOrderBy, true),
        (SqlSupportsOrderByUnrelated, true),
        (SqlSupportsLikeEscapeClause, true),
        (SqlSupportsNonNullableColumns, true),
        (SqlSupportsIntegrityEnhancementFacility, false),
        (SqlCatalogAtStart, true),
        (SqlSelectForUpdateSupported, false),
        (SqlStoredProceduresSupported, false),
        (SqlCorrelatedSubqueriesSupported, true),
        (SqlMaxRowSizeIncludesBlobs, true),
        (SqlTransactionsSupported, false),
        (SqlDataDefinitionCausesTransactionCommit, false),
        (SqlDataDefinitionsInTransactionsIgnored, false),
        (SqlBatchUpdatesSupported, true),
        (SqlSavepointsSupported, false),
        (SqlNamedParametersSupported, false),
        (SqlLocatorsUpdateCopy, false),
        (SqlStoredFunctionsUsingCallSyntaxSupported, false),
    ] {
        infos.append(info, held);
    }
    let lowercase = SqlSupportedCaseSensitivity::SqlCaseSensitivityLowercase as i32;
    let unknown = SqlSupportedCaseSensitivity::SqlCaseSensitivityUnknown as i32;
    for (info, held) in [
        (FlightSqlServerTransaction, 0),
        (FlightSqlServerStatementTimeout, 0),
        (FlightSqlServerTransactionTimeout, 0),
        (SqlIdentifierCase, lowercase),
        (SqlQuotedIdentifierCase, unknown),
        (
            SqlNullOrdering,
            arrow_flight::sql::SqlNullOrdering::SqlNullsSortedHigh as i32,
        ),
        (SqlSupportedGroupBy, 0b11),
        (SqlSupportedGrammar, 0b11),
        (SqlAnsi92SupportedLevel, 0b1),
        (SqlOuterJoinsSupportLevel, 0b110),
        (SqlSchemasSupportedActions, 0),
        (SqlCatalogsSupportedActions, 0),
        (SqlSupportedPositionedCommands, 0),
        (SqlSupportedSubqueries, 0b111),
        (SqlSupportedUnions, 0b11),
        (SqlSupportedTransactionsIsolationLevels, 0b1),
        (SqlSupportedResultSetTypes, 0b10),
        (SqlSupportedConcurrenciesForResultSetUnspecified, 0),
        (SqlSupportedConcurrenciesForResultSetForwardOnly, 0b10),
        (SqlSupportedConcurrenciesForResultSetScrollSensitive, 0),
        (SqlSupportedConcurrenciesForResultSetScrollInsensitive, 0),
    ] {
        infos.append(info, held);
    }
    for (info, held) in [
        (SqlMaxStatementLength, max_statement_bytes as i64),
        (SqlDefaultTransactionIsolation, 0),
        (SqlMaxBinaryLiteralLength, 0),
        (SqlMaxCharLiteralLength, 0),
        (SqlMaxColumnNameLength, 0),
        (SqlMaxColumnsInGroupBy, 0),
        (SqlMaxColumnsInIndex, 0),
        (SqlMaxColumnsInOrderBy, 0),
        (SqlMaxColumnsInSelect, 0),
        (SqlMaxColumnsInTable, 0),
        (SqlMaxConnections, 0),
        (SqlMaxCursorNameLength, 0),
        (SqlMaxIndexLength, 0),
        (SqlDbSchemaNameLength, 0),
        (SqlMaxProcedureNameLength, 0),
        (SqlMaxCatalogNameLength, 0),
        (SqlMaxRowSize, 0),
        (SqlMaxStatements, 0),
        (SqlMaxTableNameLength, 0),
        (SqlMaxTablesInSelect, 0),
        (SqlMaxUsernameLength, 0),
    ] {
        infos.append(info, held);
    }
    infos.build().map_err(external)
}

pub(crate) fn metadata_schema(command: Command) -> Result<Option<SchemaRef>> {
    Ok(Some(match command {
        Command::CommandGetSqlInfo(_) => Arc::new(SqlInfoDataBuilder::schema().clone()),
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

pub(crate) fn metadata(
    session: &Session,
    command: Command,
    max_statement_bytes: usize,
) -> Result<Option<RecordBatch>> {
    let wanted = |part: &Option<String>, found: Option<&str>| {
        part.as_deref().is_none_or(|part| Some(part) == found)
    };
    let batch = match command {
        Command::CommandGetSqlInfo(asked) => {
            let infos = server_info(session, max_statement_bytes)?;
            (asked.into_builder(&infos).build()).map_err(external)?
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
            let schemas = session.schemas();
            let catalogs: BTreeSet<&str> =
                (schemas.iter().map(|(catalog, _)| catalog.as_str())).collect();
            for catalog in catalogs {
                found.append(catalog);
            }
            found.build().map_err(external)?
        }
        Command::CommandGetDbSchemas(asked) => {
            let mut found = asked.into_builder();
            for (catalog, schema) in session.schemas() {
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
                        Ok(Some(held)) => plain_schema(&held.schema()),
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
