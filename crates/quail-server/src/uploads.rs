use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use arrow::array::{ArrayRef, RecordBatch};
use arrow::compute::CastOptions;
use arrow::datatypes::{FieldRef, SchemaRef};
use arrow_flight::sql::CommandStatementIngest;
use datafusion::catalog::TableProvider;
use datafusion::common::config::CatalogOptions;
use datafusion::common::{Result, TableReference, exec_err, plan_err};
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
    temporary: bool,
    held: Option<Arc<dyn TableProvider>>,
    id_column: Option<String>,
}

impl Ingest {
    fn new(
        session: &Session,
        asked: &CommandStatementIngest,
        id_column: Option<String>,
    ) -> Result<Self> {
        let name = asked.table.as_str();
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
        let existing = match asked.temporary {
            true => session.temporary_table(&table)?,
            false => session.table(&table)?,
        };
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
                     or an ingest without an id column made"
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
        if held.is_some() && id_column.is_some() {
            return plan_err!("an append takes no id column; {table} exists");
        }
        Ok(Self {
            table,
            temporary: asked.temporary,
            held,
            id_column,
        })
    }

    fn run(self, session: &Session, (sent, batches): Uploaded, number: usize) -> Result<i64> {
        let Self {
            table,
            temporary,
            held,
            id_column,
        } = self;
        let record_count = batches.iter().map(|batch| batch.num_rows() as i64).sum();
        let mut names = HashSet::new();
        let mut sent_names = sent.fields().iter().map(|field| field.name());
        if let Some(name) = sent_names.find(|name| !names.insert(*name)) {
            return plan_err!("the rows have two columns {name}");
        }
        let Some(held) = held else {
            let id_column = id_column.as_deref();
            if let Some(name) = id_column.filter(|name| sent.index_of(name).is_err()) {
                return plan_err!("the table has no id column {name}");
            }
            let mut rows: Arc<dyn TableProvider> =
                Arc::new(MemTable::try_new(sent, vec![batches])?);
            if let Some(id_column) = id_column {
                let identity = format!("upload:{number}:{table}");
                rows = session.scanned_table(rows, id_column, &identity);
            }
            match temporary {
                true => session.replace_temporary_table(&table, rows)?,
                false => session.replace_table(table, rows)?,
            }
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
    pub(crate) fn check(
        session: &Session,
        asked: &CommandStatementIngest,
        id_column: Option<&str>,
    ) -> Result<()> {
        Ingest::new(session, asked, id_column.map(str::to_string)).map(drop)
    }

    pub(crate) fn ingest(
        &self,
        session: &Session,
        asked: &CommandStatementIngest,
        id_column: Option<String>,
        uploaded: Uploaded,
    ) -> Result<i64> {
        let _ingesting = (self.ingesting.lock()).unwrap_or_else(PoisonError::into_inner);
        let number = self.num_uploads.fetch_add(1, Ordering::Relaxed);
        Ingest::new(session, asked, id_column)?.run(session, uploaded, number)
    }
}
