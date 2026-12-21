use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use arrow::array::{ArrayRef, RecordBatch};
use arrow::compute::CastOptions;
use arrow::datatypes::{FieldRef, SchemaRef};
use arrow_flight::sql::CommandStatementIngest;
use datafusion::catalog::TableProvider;
use datafusion::common::config::CatalogOptions;
use datafusion::common::{Constraint, Result, TableReference, exec_err, plan_err};
use datafusion::datasource::MemTable;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::execution::SessionStateBuilder;
use datafusion::logical_expr::TableType;
use datafusion::logical_expr::dml::InsertOp;
use quail::Session;

const IF_NOT_EXIST_CREATE: i32 = 1;
const IF_EXISTS_APPEND: i32 = 2;
const IF_EXISTS_REPLACE: i32 = 3;

pub(crate) type Uploaded = (SchemaRef, Vec<RecordBatch>);

pub(crate) fn key_columns(table: &Arc<dyn TableProvider>) -> Vec<String> {
    let schema = table.schema();
    let keys = table.constraints().and_then(|constraints| {
        constraints.iter().find_map(|found| match found {
            Constraint::PrimaryKey(keys) => Some(keys.clone()),
            Constraint::Unique(_) => None,
        })
    });
    let keys = keys.unwrap_or_default();
    (keys.iter().map(|index| schema.field(*index).name().clone())).collect()
}

fn kept(column: &ArrayRef, field: &FieldRef) -> Result<ArrayRef> {
    let options = CastOptions {
        safe: false,
        ..Default::default()
    };
    let cast = arrow::compute::cast_with_options(column, field.data_type(), &options)?;
    let back = arrow::compute::cast_with_options(&cast, column.data_type(), &options)?;
    if back.as_ref() != column.as_ref() {
        let (name, kind) = (field.name(), field.data_type());
        return plan_err!("the column {name} loses values as the table's {kind}");
    }
    Ok(cast)
}

struct Ingest {
    table: TableReference,
    held: Option<Arc<dyn TableProvider>>,
}

impl Ingest {
    fn new(session: &Session, asked: &CommandStatementIngest) -> Result<Self> {
        let name = asked.table.as_str();
        if asked.temporary {
            return plan_err!("the server shares every table, so it keeps no temporary table");
        }
        if asked.transaction_id.is_some() {
            return plan_err!("the server runs no transactions");
        }
        let table = match (&asked.catalog, &asked.schema) {
            (None, None) => TableReference::bare(name),
            (None, Some(schema)) => TableReference::partial(schema.as_str(), name),
            (Some(catalog), Some(schema)) => {
                TableReference::full(catalog.as_str(), schema.as_str(), name)
            }
            (Some(catalog), None) => {
                let schema = CatalogOptions::default().default_schema;
                TableReference::full(catalog.as_str(), schema.as_str(), name)
            }
        };
        let existing = session.table(&table)?;
        let (if_exists, if_not_exist) = (asked.table_definition_options)
            .map(|options| (options.if_exists, options.if_not_exist))
            .unwrap_or_default();
        let held = match (existing, if_exists, if_not_exist) {
            (Some(view), IF_EXISTS_APPEND | IF_EXISTS_REPLACE, _)
                if view.table_type() == TableType::View =>
            {
                return plan_err!("{table} is a view; ingest into a table");
            }
            (Some(_), IF_EXISTS_REPLACE, _) => None,
            (Some(held), IF_EXISTS_APPEND, _) if held.is::<MemTable>() => Some(held),
            (Some(_), IF_EXISTS_APPEND, _) => {
                return plan_err!(
                    "{table} takes no appended rows; append to a table that CREATE TABLE \
                     or an ingest made"
                );
            }
            (Some(_), _, _) => return exec_err!("the table {table} already exists"),
            (None, _, IF_NOT_EXIST_CREATE) => {
                let defaults = CatalogOptions::default();
                let resolved =
                    (table.clone()).resolve(&defaults.default_catalog, &defaults.default_schema);
                let named = (resolved.catalog.to_string(), resolved.schema.to_string());
                if !session.schemas().contains(&named) {
                    let (catalog, schema) = named;
                    return exec_err!("the schema {catalog}.{schema} doesn't exist");
                }
                None
            }
            (None, _, _) => return exec_err!("the table {table} doesn't exist"),
        };
        Ok(Self { table, held })
    }

    fn run(self, session: &Session, (sent, batches): Uploaded) -> Result<i64> {
        let Self { table, held } = self;
        let record_count = batches.iter().map(|batch| batch.num_rows() as i64).sum();
        let mut names = HashSet::new();
        let mut sent_names = sent.fields().iter().map(|field| field.name());
        if let Some(name) = sent_names.find(|name| !names.insert(*name)) {
            return plan_err!("the rows have two columns {name}");
        }
        let Some(held) = held else {
            let rows = MemTable::try_new(sent, vec![batches])?;
            session.replace_table(table, Arc::new(rows))?;
            return Ok(record_count);
        };
        let schema = held.schema();
        let mut extra = sent.fields().iter().map(|field| field.name());
        if let Some(name) = extra.find(|name| schema.index_of(name).is_err()) {
            return plan_err!("the table {table} has no column {name}");
        }
        let mut indices = Vec::new();
        for field in schema.fields() {
            let Ok(index) = sent.index_of(field.name()) else {
                let name = field.name();
                return plan_err!("the rows lack the column {name} of the table {table}");
            };
            indices.push(index);
        }
        let added = (batches.iter())
            .map(|batch| {
                let columns = (indices.iter().zip(schema.fields()))
                    .map(|(index, field)| kept(batch.column(*index), field))
                    .collect::<Result<Vec<_>>>()?;
                Ok(RecordBatch::try_new(Arc::clone(&schema), columns)?)
            })
            .collect::<Result<Vec<_>>>()?;
        let input = MemorySourceConfig::try_new_exec(&[added], schema, None)?;
        let state = SessionStateBuilder::new().build();
        tokio::runtime::Handle::current().block_on(async {
            let plan = held.insert_into(&state, input, InsertOp::Append).await?;
            datafusion::physical_plan::collect(plan, state.task_ctx()).await
        })?;
        Ok(record_count)
    }
}

#[derive(Default)]
pub(crate) struct Uploads {
    ingesting: Mutex<()>,
    num_uploads: AtomicUsize,
}

impl Uploads {
    fn identity(&self) -> String {
        format!(
            "upload:{}",
            self.num_uploads.fetch_add(1, Ordering::Relaxed)
        )
    }

    pub(crate) fn register(
        &self,
        session: &Session,
        name: &str,
        id_column: Option<&str>,
        (schema, batches): Uploaded,
    ) -> Result<()> {
        if let Some(column) = id_column
            && schema.index_of(column).is_err()
        {
            return plan_err!("the table has no id column {column}");
        }
        let table = MemTable::try_new(schema, vec![batches])?;
        let identity = format!("{}:{name}", self.identity());
        session.register_scanned_table(name, Arc::new(table), id_column, &identity)
    }

    pub(crate) fn check(session: &Session, asked: &CommandStatementIngest) -> Result<()> {
        Ingest::new(session, asked).map(drop)
    }

    pub(crate) fn ingest(
        &self,
        session: &Session,
        asked: &CommandStatementIngest,
        uploaded: Uploaded,
    ) -> Result<i64> {
        let _ingesting = (self.ingesting.lock()).unwrap_or_else(PoisonError::into_inner);
        Ingest::new(session, asked)?.run(session, uploaded)
    }
}
