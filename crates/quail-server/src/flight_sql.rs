use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Int32Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::ipc::writer::IpcWriteOptions;
use arrow_flight::error::FlightError;
use arrow_flight::sql::metadata::{SqlInfoDataBuilder, XdbcTypeInfo, XdbcTypeInfoDataBuilder};
use arrow_flight::sql::{
    ActionClosePreparedStatementRequest, ActionCreatePreparedStatementRequest,
    ActionCreatePreparedStatementResult, Any, Command, Nullable, ProstMessageExt, Searchable,
    SqlInfo, SqlNullOrdering, SqlOuterJoinsSupportLevel, SqlSupportedCaseSensitivity,
    SqlSupportedGroupBy, SqlSupportedResultSetType, SqlSupportedSubqueries,
    SqlSupportedTransaction, SqlSupportedUnions, SqlTransactionIsolationLevel, SupportedSqlGrammar,
    TicketStatementQuery, XdbcDataType,
};
use arrow_flight::{IpcMessage, SchemaAsIpc};
use datafusion::common::{DataFusionError, Result, TableReference, plan_datafusion_err};
use datafusion::logical_expr::TableType;
use prost::Message;
use quail::Session;

use crate::statement::{Statement, plain_schema};
use crate::uploads::key_columns;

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

pub(crate) fn schema_message(schema: &SchemaRef) -> Result<Vec<u8>> {
    let IpcMessage(message) = SchemaAsIpc::new(schema, &IpcWriteOptions::default()).try_into()?;
    Ok(message.to_vec())
}

fn asked<T: ProstMessageExt>(body: &[u8]) -> Result<T> {
    let asked = Any::decode(body).ok();
    asked
        .and_then(|asked| asked.unpack().ok().flatten())
        .ok_or_else(|| plan_datafusion_err!("the action's body is no such request"))
}

pub(crate) fn prepared(
    session: &Session,
    body: &[u8],
    dialect: &str,
    hold: impl FnOnce(Statement) -> Vec<u8>,
) -> Result<Vec<u8>> {
    let asked: ActionCreatePreparedStatementRequest = asked(body)?;
    let (statement, parameters) = Statement::prepared(session, &asked.query, dialect)?;
    let rows = statement.schema(session)?;
    let rows = rows.unwrap_or_else(|| Arc::new(Schema::empty()));
    let found = ActionCreatePreparedStatementResult {
        prepared_statement_handle: hold(statement).into(),
        dataset_schema: schema_message(&rows)?.into(),
        parameter_schema: schema_message(&Arc::new(parameters))?.into(),
    };
    Ok(found.as_any().encode_to_vec())
}

pub(crate) fn closed(body: &[u8]) -> Result<Vec<u8>> {
    let asked: ActionClosePreparedStatementRequest = asked(body)?;
    Ok(asked.prepared_statement_handle.to_vec())
}

const SESSION_OPTIONS: [(&str, &str); 2] = [("catalog", "datafusion"), ("schema", "public")];
const INVALID_NAME: i32 = 1;
const INVALID_VALUE: i32 = 2;
const CLOSED: i32 = 1;

#[derive(Clone, PartialEq, prost::Oneof)]
enum OptionValue {
    #[prost(string, tag = "1")]
    Text(String),
    #[prost(bool, tag = "2")]
    Bool(bool),
    #[prost(sfixed64, tag = "3")]
    Int64(i64),
    #[prost(double, tag = "4")]
    Double(f64),
    #[prost(message, tag = "5")]
    Texts(Texts),
}

#[derive(Clone, PartialEq, prost::Message)]
struct Texts {
    #[prost(string, repeated, tag = "1")]
    values: Vec<String>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct SessionOptionValue {
    #[prost(oneof = "OptionValue", tags = "1, 2, 3, 4, 5")]
    option_value: Option<OptionValue>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct SessionOptions {
    #[prost(map = "string, message", tag = "1")]
    session_options: HashMap<String, SessionOptionValue>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct Code {
    #[prost(int32, tag = "1")]
    value: i32,
}

#[derive(Clone, PartialEq, prost::Message)]
struct SessionOptionErrors {
    #[prost(map = "string, message", tag = "1")]
    errors: HashMap<String, Code>,
}

pub(crate) fn set_session_options(body: &[u8]) -> Result<Vec<u8>> {
    let asked = SessionOptions::decode(body)
        .map_err(|_| plan_datafusion_err!("the action's body is no SetSessionOptionsRequest"))?;
    let refused = (asked.session_options.into_iter()).filter_map(|(name, asked)| {
        let held = SESSION_OPTIONS.iter().find(|(held, _)| *held == name);
        let value = match held {
            None => INVALID_NAME,
            Some((_, held)) if asked.option_value == Some(OptionValue::Text(held.to_string())) => {
                return None;
            }
            Some(_) => INVALID_VALUE,
        };
        Some((name, Code { value }))
    });
    let errors = refused.collect();
    Ok(SessionOptionErrors { errors }.encode_to_vec())
}

pub(crate) fn session_options() -> Vec<u8> {
    let held = SESSION_OPTIONS.iter().map(|(name, value)| {
        let value = Some(OptionValue::Text(value.to_string()));
        let value = SessionOptionValue {
            option_value: value,
        };
        (name.to_string(), value)
    });
    let session_options = held.collect();
    SessionOptions { session_options }.encode_to_vec()
}

pub(crate) fn closed_session() -> Vec<u8> {
    Code { value: CLOSED }.encode_to_vec()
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
    let quoted = Some("'");
    let kinds = [
        ("VARCHAR", XdbcDataType::XdbcVarchar, quoted, i32::MAX, None),
        ("BIGINT", XdbcDataType::XdbcBigint, None, 19, Some(10)),
        ("INTEGER", XdbcDataType::XdbcInteger, None, 10, Some(10)),
        ("SMALLINT", XdbcDataType::XdbcSmallint, None, 5, Some(10)),
        ("TINYINT", XdbcDataType::XdbcTinyint, None, 3, Some(10)),
        ("DECIMAL", XdbcDataType::XdbcDecimal, None, 38, Some(10)),
        ("DOUBLE", XdbcDataType::XdbcDouble, None, 53, Some(2)),
        ("FLOAT", XdbcDataType::XdbcFloat, None, 24, Some(2)),
        ("BOOLEAN", XdbcDataType::XdbcBit, None, 1, None),
        ("DATE", XdbcDataType::XdbcDate, quoted, 10, None),
        ("TIME", XdbcDataType::XdbcTime, quoted, 18, None),
        ("TIMESTAMP", XdbcDataType::XdbcTimestamp, quoted, 29, None),
        (
            "VARBINARY",
            XdbcDataType::XdbcVarbinary,
            None,
            i32::MAX,
            None,
        ),
    ];
    for (name, kind, quote, column_size, num_prec_radix) in kinds {
        let decimal = kind == XdbcDataType::XdbcDecimal;
        found.append(XdbcTypeInfo {
            type_name: name.to_string(),
            data_type: kind,
            column_size: Some(column_size),
            literal_prefix: quote.map(str::to_string),
            literal_suffix: quote.map(str::to_string),
            create_params: decimal.then(|| vec!["precision".into(), "scale".into()]),
            nullable: Nullable::NullabilityNullable,
            case_sensitive: kind == XdbcDataType::XdbcVarchar,
            searchable: Searchable::Full,
            minimum_scale: decimal.then_some(0),
            maximum_scale: decimal.then_some(38),
            sql_data_type: kind,
            num_prec_radix,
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
    infos.append(SqlInfo::FlightSqlServerArrowVersion, arrow::ARROW_VERSION);
    infos.append(SqlInfo::FlightSqlServerReadOnly, false);
    infos.append(SqlInfo::FlightSqlServerSql, true);
    infos.append(SqlInfo::FlightSqlServerSubstrait, false);
    infos.append(
        SqlInfo::FlightSqlServerTransaction,
        SqlSupportedTransaction::None as i32,
    );
    infos.append(SqlInfo::FlightSqlServerCancel, true);
    infos.append(SqlInfo::FlightSqlServerBulkIngestion, true);
    infos.append(SqlInfo::FlightSqlServerIngestTransactionsSupported, false);
    infos.append(SqlInfo::FlightSqlServerStatementTimeout, 0_i32);
    infos.append(
        SqlInfo::SqlIdentifierCase,
        SqlSupportedCaseSensitivity::SqlCaseSensitivityLowercase as i32,
    );
    infos.append(
        SqlInfo::SqlQuotedIdentifierCase,
        SqlSupportedCaseSensitivity::SqlCaseSensitivityUnknown as i32,
    );
    infos.append(
        SqlInfo::SqlNullOrdering,
        SqlNullOrdering::SqlNullsSortedHigh as i32,
    );
    infos.append(SqlInfo::SqlIdentifierQuoteChar, "\"");
    for (info, text) in [
        (SqlInfo::SqlSearchStringEscape, "\\"),
        (SqlInfo::SqlExtraNameCharacters, ""),
        (SqlInfo::SqlSchemaTerm, "schema"),
        (SqlInfo::SqlProcedureTerm, "procedure"),
        (SqlInfo::SqlCatalogTerm, "catalog"),
    ] {
        infos.append(info, text);
    }
    for (info, names) in [
        (SqlInfo::SqlKeywords, ""),
        (
            SqlInfo::SqlNumericFunctions,
            "abs acos asin atan atan2 ceil cos cot degrees exp floor ln log log10 pi power radians round sin sqrt tan trunc",
        ),
        (
            SqlInfo::SqlStringFunctions,
            "ascii btrim char_length concat left length lower lpad ltrim repeat replace right rpad rtrim strpos substr translate upper",
        ),
        (SqlInfo::SqlSystemFunctions, ""),
        (
            SqlInfo::SqlDatetimeFunctions,
            "current_date current_time date_bin date_part date_trunc from_unixtime now to_timestamp",
        ),
    ] {
        let names: Vec<String> = names.split_whitespace().map(str::to_string).collect();
        infos.append(info, names);
    }
    for (info, supported) in [
        (SqlInfo::SqlSupportsColumnAliasing, true),
        (SqlInfo::SqlNullPlusNullIsNull, true),
        (SqlInfo::SqlSupportsTableCorrelationNames, true),
        (SqlInfo::SqlSupportsDifferentTableCorrelationNames, false),
        (SqlInfo::SqlSupportsExpressionsInOrderBy, true),
        (SqlInfo::SqlSupportsOrderByUnrelated, true),
        (SqlInfo::SqlSupportsLikeEscapeClause, false),
        (SqlInfo::SqlSupportsNonNullableColumns, true),
        (SqlInfo::SqlSupportsIntegrityEnhancementFacility, false),
        (SqlInfo::SqlCatalogAtStart, true),
        (SqlInfo::SqlSelectForUpdateSupported, false),
        (SqlInfo::SqlStoredProceduresSupported, false),
        (SqlInfo::SqlCorrelatedSubqueriesSupported, true),
        (SqlInfo::SqlMaxRowSizeIncludesBlobs, false),
        (SqlInfo::SqlTransactionsSupported, false),
        (SqlInfo::SqlDataDefinitionCausesTransactionCommit, false),
        (SqlInfo::SqlDataDefinitionsInTransactionsIgnored, false),
        (SqlInfo::SqlBatchUpdatesSupported, true),
        (SqlInfo::SqlSavepointsSupported, false),
        (SqlInfo::SqlNamedParametersSupported, false),
        (SqlInfo::SqlLocatorsUpdateCopy, false),
        (SqlInfo::SqlStoredFunctionsUsingCallSyntaxSupported, false),
    ] {
        infos.append(info, supported);
    }
    let bits = |options: &[i32]| options.iter().fold(0, |bits, option| bits | 1 << option);
    for (info, options) in [
        (
            SqlInfo::SqlSupportedGroupBy,
            bits(&[
                SqlSupportedGroupBy::SqlGroupByUnrelated as i32,
                SqlSupportedGroupBy::SqlGroupByBeyondSelect as i32,
            ]),
        ),
        (
            SqlInfo::SqlSupportedGrammar,
            bits(&[
                SupportedSqlGrammar::SqlMinimumGrammar as i32,
                SupportedSqlGrammar::SqlCoreGrammar as i32,
            ]),
        ),
        (SqlInfo::SqlAnsi92SupportedLevel, 0),
        (
            SqlInfo::SqlOuterJoinsSupportLevel,
            bits(&[
                SqlOuterJoinsSupportLevel::SqlLimitedOuterJoins as i32,
                SqlOuterJoinsSupportLevel::SqlFullOuterJoins as i32,
            ]),
        ),
        (SqlInfo::SqlSchemasSupportedActions, 0),
        (SqlInfo::SqlCatalogsSupportedActions, 0),
        (SqlInfo::SqlSupportedPositionedCommands, 0),
        (
            SqlInfo::SqlSupportedSubqueries,
            bits(&[
                SqlSupportedSubqueries::SqlSubqueriesInComparisons as i32,
                SqlSupportedSubqueries::SqlSubqueriesInExists as i32,
                SqlSupportedSubqueries::SqlSubqueriesInIns as i32,
            ]),
        ),
        (
            SqlInfo::SqlSupportedUnions,
            bits(&[
                SqlSupportedUnions::SqlUnion as i32,
                SqlSupportedUnions::SqlUnionAll as i32,
            ]),
        ),
        (
            SqlInfo::SqlSupportedResultSetTypes,
            bits(&[SqlSupportedResultSetType::SqlResultSetTypeForwardOnly as i32]),
        ),
        (
            SqlInfo::SqlSupportedTransactionsIsolationLevels,
            bits(&[SqlTransactionIsolationLevel::SqlTransactionNone as i32]),
        ),
    ] {
        infos.append(info, options);
    }
    infos.append(
        SqlInfo::SqlDefaultTransactionIsolation,
        SqlTransactionIsolationLevel::SqlTransactionNone as i64,
    );
    for info in [
        SqlInfo::SqlMaxBinaryLiteralLength,
        SqlInfo::SqlMaxCharLiteralLength,
        SqlInfo::SqlMaxColumnNameLength,
        SqlInfo::SqlMaxColumnsInGroupBy,
        SqlInfo::SqlMaxColumnsInIndex,
        SqlInfo::SqlMaxColumnsInOrderBy,
        SqlInfo::SqlMaxColumnsInSelect,
        SqlInfo::SqlMaxColumnsInTable,
        SqlInfo::SqlMaxConnections,
        SqlInfo::SqlMaxCursorNameLength,
        SqlInfo::SqlMaxIndexLength,
        SqlInfo::SqlDbSchemaNameLength,
        SqlInfo::SqlMaxProcedureNameLength,
        SqlInfo::SqlMaxCatalogNameLength,
        SqlInfo::SqlMaxRowSize,
        SqlInfo::SqlMaxStatementLength,
        SqlInfo::SqlMaxStatements,
        SqlInfo::SqlMaxTableNameLength,
        SqlInfo::SqlMaxTablesInSelect,
        SqlInfo::SqlMaxUsernameLength,
    ] {
        infos.append(info, 0_i64);
    }
    infos.append(
        SqlInfo::SqlSupportsConvert,
        BTreeMap::<i32, Vec<i32>>::new(),
    );
    infos.build().map_err(external)
}

pub(crate) fn metadata_schema(command: Command) -> Result<Option<SchemaRef>> {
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
                        Ok(Some(held)) => plain_schema(&held.schema(), false),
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
            let mut found: Vec<(&TableReference, String, i32)> = Vec::new();
            for (table, _) in &tables {
                let asked_for = table.table() == asked.table
                    && wanted(&asked.catalog, table.catalog())
                    && wanted(&asked.db_schema, table.schema());
                if asked_for && let Some(held) = session.table(table)? {
                    for (sequence, column) in (1..).zip(key_columns(&held)) {
                        found.push((table, column, sequence));
                    }
                }
            }
            found.sort_by(|(left, _, first), (right, _, second)| {
                let named = |table: &TableReference| {
                    (
                        table.catalog().map(str::to_string),
                        table.schema().map(str::to_string),
                    )
                };
                (named(left), left.table(), first).cmp(&(named(right), right.table(), second))
            });
            let part = |part: fn(&TableReference) -> Option<&str>| {
                texts(
                    (found
                        .iter()
                        .map(|(table, _, _)| part(table).map(str::to_string)))
                    .collect(),
                )
            };
            let sequences: Vec<i32> = found.iter().map(|(_, _, sequence)| *sequence).collect();
            let columns = vec![
                part(|table| table.catalog()),
                part(|table| table.schema()),
                part(|table| Some(table.table())),
                texts((found.iter().map(|(_, column, _)| Some(column.clone()))).collect()),
                texts(vec![None; found.len()]),
                Arc::new(Int32Array::from(sequences)) as ArrayRef,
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
