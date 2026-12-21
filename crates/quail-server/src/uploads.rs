use std::sync::Arc;

use arrow_flight::sql::CommandStatementIngest;
use datafusion::catalog::TableProvider;
use datafusion::common::{Constraint, Result, TableReference, plan_err};
use quail::shared::Table;
use quail::{CatalogError, Session};

const IF_NOT_EXIST_CREATE: i32 = 1;
const IF_EXISTS_APPEND: i32 = 2;
const IF_EXISTS_REPLACE: i32 = 3;

pub(crate) fn id_column(table: &Arc<dyn TableProvider>) -> Option<String> {
    let schema = table.schema();
    let keys = table.constraints()?.iter().find_map(|found| match found {
        Constraint::PrimaryKey(keys) => Some(keys.clone()),
        Constraint::Unique(_) => None,
    })?;
    Some(schema.field(*keys.first()?).name().clone())
}

pub(crate) fn register(
    session: &Session,
    name: &str,
    id_column: Option<&str>,
    uploaded: Table,
) -> Result<()> {
    if let Some(column) = id_column
        && uploaded.0.index_of(column).is_err()
    {
        return plan_err!("the table has no id column {column}");
    }
    session.register_rows(name, uploaded, id_column)
}

pub(crate) fn ingest(
    session: &Session,
    asked: &CommandStatementIngest,
    uploaded: Option<Table>,
) -> Result<i64> {
    let name = asked.table.as_str();
    let table = match (&asked.catalog, &asked.schema) {
        (None, None) => TableReference::bare(name),
        (None, Some(schema)) => TableReference::partial(schema.as_str(), name),
        (Some(catalog), Some(schema)) => {
            TableReference::full(catalog.as_str(), schema.as_str(), name)
        }
        (Some(_), None) => return plan_err!("name the schema of the table {name}"),
    };
    let held = session.table(&table)?;
    let (if_exists, if_not_exist) = (asked.table_definition_options)
        .map(|options| (options.if_exists, options.if_not_exist))
        .unwrap_or_default();
    let appends = match (&held, if_exists, if_not_exist) {
        (Some(_), IF_EXISTS_REPLACE, _) | (None, _, IF_NOT_EXIST_CREATE) => false,
        (Some(_), IF_EXISTS_APPEND, _) => true,
        (Some(_), _, _) => return Err(CatalogError::exists(format!("the table {table}"))),
        (None, _, _) => return Err(CatalogError::missing(format!("the table {table}"))),
    };
    let Some(uploaded) = uploaded else {
        return Ok(0);
    };
    if appends {
        return Ok(session.append_rows(table, uploaded)? as i64);
    }
    let num_rows: usize = uploaded.1.iter().map(|batch| batch.num_rows()).sum();
    let id = (held.as_ref().and_then(id_column)).filter(|id| uploaded.0.index_of(id).is_ok());
    session.register_rows(table, uploaded, id.as_deref())?;
    Ok(num_rows as i64)
}
