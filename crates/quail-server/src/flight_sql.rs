use std::collections::BTreeSet;
use std::sync::Arc;

use arrow::array::{Array, RecordBatch, StringArray};
use arrow::datatypes::{Schema, SchemaRef};
use arrow::ipc::writer::IpcWriteOptions;
use arrow_flight::error::FlightError;
use arrow_flight::sql::metadata::SqlInfoDataBuilder;
use arrow_flight::sql::{
    ActionCreatePreparedStatementResult, Command, ProstMessageExt, SqlInfo,
    SqlSupportedTransaction, TicketStatementQuery,
};
use arrow_flight::{IpcMessage, SchemaAsIpc};
use datafusion::common::{DataFusionError, Result, not_impl_err};
use datafusion::logical_expr::TableType;
use prost::Message;
use quail::Session;

use crate::statement::{Statement, plain_schema};

pub(crate) const DIALECT_HEADER: &str = "x-quail-dialect";
pub(crate) const SESSION_HEADER: &str = "x-quail-session";
pub(crate) const TIMEOUT_HEADER: &str = "x-quail-timeout-s";
pub(crate) const ID_COLUMN_HEADER: &str = "x-quail-id-column";
pub(crate) const DIALECT: &str = "snowflake";

pub(crate) fn ticket(handle: Vec<u8>) -> Vec<u8> {
    let ticket = TicketStatementQuery {
        statement_handle: handle.into(),
    };
    ticket.as_any().encode_to_vec()
}

fn schema_message(schema: &SchemaRef) -> Result<Vec<u8>> {
    let IpcMessage(message) = SchemaAsIpc::new(schema, &IpcWriteOptions::default()).try_into()?;
    Ok(message.to_vec())
}

pub(crate) fn prepared(
    session: &Arc<Session>,
    query: &str,
    dialect: &str,
    hold: impl FnOnce(Statement) -> Vec<u8>,
) -> Result<ActionCreatePreparedStatementResult> {
    let (statement, parameters) = Statement::prepared(session, query, dialect)?;
    let rows = statement.schema(session)?;
    let rows = rows.unwrap_or_else(|| Arc::new(Schema::empty()));
    Ok(ActionCreatePreparedStatementResult {
        prepared_statement_handle: hold(statement).into(),
        dataset_schema: schema_message(&rows)?.into(),
        parameter_schema: schema_message(&Arc::new(parameters))?.into(),
    })
}

fn external(error: FlightError) -> DataFusionError {
    DataFusionError::External(Box::new(error))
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
    infos.build().map_err(external)
}

pub(crate) fn metadata_schema(command: Command) -> Result<SchemaRef> {
    Ok(match command {
        Command::CommandGetSqlInfo(asked) => asked.into_builder(&server_info()?).schema(),
        Command::CommandGetTableTypes(asked) => asked.into_builder().schema(),
        Command::CommandGetCatalogs(asked) => asked.into_builder().schema(),
        Command::CommandGetDbSchemas(asked) => asked.into_builder().schema(),
        Command::CommandGetTables(asked) => asked.into_builder().schema(),
        _ => return not_impl_err!("the server lacks the Flight SQL command"),
    })
}

pub(crate) fn metadata(session: &Session, command: Command) -> Result<RecordBatch> {
    let wanted = |part: &Option<String>, found: Option<&str>| {
        part.as_deref().is_none_or(|part| Some(part) == found)
    };
    Ok(match command {
        Command::CommandGetSqlInfo(asked) => {
            (asked.into_builder(&server_info()?).build()).map_err(external)?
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
        _ => return not_impl_err!("the server lacks the Flight SQL command"),
    })
}
