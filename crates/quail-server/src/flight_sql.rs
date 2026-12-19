use std::collections::BTreeSet;

use arrow::array::RecordBatch;
use arrow::datatypes::SchemaRef;
use arrow::ipc::writer::IpcWriteOptions;
use arrow_flight::error::FlightError;
use arrow_flight::sql::metadata::SqlInfoDataBuilder;
use arrow_flight::sql::{
    ActionCreatePreparedStatementRequest, ActionCreatePreparedStatementResult, Any, Command,
    CommandStatementIngest, ProstMessageExt, SqlInfo, SqlSupportedTransaction,
};
use arrow_flight::{IpcMessage, SchemaAsIpc};
use datafusion::common::{DataFusionError, Result, not_impl_err, plan_datafusion_err, plan_err};
use datafusion::logical_expr::TableType;
use prost::Message;
use quail::Session;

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

pub(crate) fn statement(command: &Command) -> Option<String> {
    match command {
        Command::CommandStatementQuery(asked) => Some(asked.query.clone()),
        Command::CommandPreparedStatementQuery(asked) => {
            String::from_utf8(asked.prepared_statement_handle.to_vec()).ok()
        }
        _ => None,
    }
}

pub(crate) fn prepared(session: &Session, body: &[u8]) -> Result<Vec<u8>> {
    let asked: ActionCreatePreparedStatementRequest = Any::decode(body)
        .ok()
        .and_then(|asked| asked.unpack().ok().flatten())
        .ok_or_else(|| plan_datafusion_err!("the body is no statement to prepare"))?;
    let schema = session.schema(&asked.query, Some(DIALECT))?;
    let found = ActionCreatePreparedStatementResult {
        prepared_statement_handle: asked.query.into(),
        dataset_schema: schema_message(&schema)?.into(),
        parameter_schema: Default::default(),
    };
    Ok(found.as_any().encode_to_vec())
}

fn external(error: FlightError) -> DataFusionError {
    DataFusionError::External(Box::new(error))
}

pub(crate) fn schema_message(schema: &SchemaRef) -> Result<Vec<u8>> {
    let IpcMessage(message) = SchemaAsIpc::new(schema, &IpcWriteOptions::default()).try_into()?;
    Ok(message.to_vec())
}

pub(crate) fn metadata(session: &Session, command: Command) -> Result<Option<RecordBatch>> {
    let batch = match command {
        Command::CommandGetSqlInfo(asked) => {
            let mut infos = SqlInfoDataBuilder::new();
            infos.append(SqlInfo::FlightSqlServerName, "Quail Server");
            infos.append(SqlInfo::FlightSqlServerVersion, env!("CARGO_PKG_VERSION"));
            infos.append(SqlInfo::FlightSqlServerReadOnly, false);
            infos.append(SqlInfo::FlightSqlServerSql, true);
            infos.append(
                SqlInfo::FlightSqlServerTransaction,
                SqlSupportedTransaction::None as i32,
            );
            asked
                .into_builder(&infos.build().map_err(external)?)
                .build()
                .map_err(external)?
        }
        Command::CommandGetCatalogs(asked) => {
            let mut found = asked.into_builder();
            let tables = session.tables()?;
            let catalogs: BTreeSet<&str> = (tables.iter())
                .filter_map(|(table, _, _)| table.catalog())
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
                .filter_map(|(table, _, _)| Some((table.catalog()?, table.schema()?)))
                .collect();
            for (catalog, schema) in schemas {
                found.append(catalog, schema);
            }
            found.build().map_err(external)?
        }
        Command::CommandGetTables(asked) => {
            let mut found = asked.into_builder();
            for (table, kind, schema) in session.tables()? {
                let kind = match kind {
                    TableType::Base => "TABLE",
                    TableType::View => "VIEW",
                    TableType::Temporary => "LOCAL TEMPORARY",
                };
                found
                    .append(
                        table.catalog().unwrap_or_default(),
                        table.schema().unwrap_or_default(),
                        table.table(),
                        kind,
                        &schema,
                    )
                    .map_err(external)?;
            }
            found.build().map_err(external)?
        }
        _ => return Ok(None),
    };
    Ok(Some(batch))
}

pub(crate) fn ingests(session: &Session, asked: &CommandStatementIngest) -> Result<()> {
    let name = &asked.table;
    if asked.catalog.is_some() || asked.schema.is_some() {
        return plan_err!("Quail Server ingests the table {name} into its default schema only");
    }
    let exists = (session.tables()?.iter()).any(|(table, _, _)| table.table() == name);
    let (if_exists, if_not_exist) = (asked.table_definition_options)
        .map(|options| (options.if_exists, options.if_not_exist))
        .unwrap_or_default();
    match (exists, if_exists, if_not_exist) {
        (true, IF_EXISTS_REPLACE, _) => session.deregister_table(name),
        (false, _, IF_NOT_EXIST_CREATE) => Ok(()),
        (true, IF_EXISTS_APPEND, _) => {
            not_impl_err!("Quail Server cannot append to the table {name}")
        }
        (true, _, _) => plan_err!("the table {name} already exists"),
        (false, _, _) => plan_err!("no table {name}"),
    }
}
