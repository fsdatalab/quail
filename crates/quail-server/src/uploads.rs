use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use arrow::array::RecordBatch;
use arrow::datatypes::{DataType, Schema, SchemaRef};
use arrow_flight::sql::CommandStatementIngest;
use datafusion::catalog::TableProvider;
use datafusion::common::{Constraint, Result, TableReference, plan_err};
use datafusion::datasource::MemTable;
use quail::Session;

const IF_NOT_EXIST_CREATE: i32 = 1;
const IF_EXISTS_APPEND: i32 = 2;
const IF_EXISTS_REPLACE: i32 = 3;
const MAX_MERGED_ROWS: usize = 1 << 16;

pub(crate) type Uploaded = (SchemaRef, Vec<RecordBatch>);

pub(crate) fn id_column(table: &Arc<dyn TableProvider>) -> Option<String> {
    let schema = table.schema();
    let keys = table.constraints()?.iter().find_map(|found| match found {
        Constraint::PrimaryKey(keys) => Some(keys.clone()),
        Constraint::Unique(_) => None,
    })?;
    Some(schema.field(*keys.first()?).name().clone())
}

fn merged(mut batches: Vec<RecordBatch>, added: Vec<RecordBatch>) -> Result<Vec<RecordBatch>> {
    for batch in added {
        batches.push(batch);
        while let [.., before, last] = batches.as_slice()
            && before.num_rows() <= 2 * last.num_rows()
            && before.num_rows() + last.num_rows() <= MAX_MERGED_ROWS
        {
            let merged = arrow::compute::concat_batches(&last.schema(), [before, last])?;
            batches.truncate(batches.len() - 2);
            batches.push(merged);
        }
    }
    Ok(batches)
}

struct Ingest {
    table: TableReference,
    held: Option<Arc<dyn TableProvider>>,
}

impl Ingest {
    fn new(session: &Session, asked: &CommandStatementIngest) -> Result<Self> {
        let name = asked.table.as_str();
        let table = match (&asked.catalog, &asked.schema) {
            (None, None) => TableReference::bare(name),
            (None, Some(schema)) => TableReference::partial(schema.as_str(), name),
            (Some(catalog), Some(schema)) => {
                TableReference::full(catalog.as_str(), schema.as_str(), name)
            }
            (Some(_), None) => return plan_err!("name the schema of the table {name}"),
        };
        let existing = session.table(&table)?;
        let (if_exists, if_not_exist) = (asked.table_definition_options)
            .map(|options| (options.if_exists, options.if_not_exist))
            .unwrap_or_default();
        let held = match (existing, if_exists, if_not_exist) {
            (Some(_), IF_EXISTS_REPLACE, _) => None,
            (Some(held), IF_EXISTS_APPEND, _) => Some(held),
            (Some(_), _, _) => return plan_err!("the table {table} already exists"),
            (None, _, IF_NOT_EXIST_CREATE) => None,
            (None, _, _) => return plan_err!("no table {table}"),
        };
        Ok(Self { table, held })
    }

    fn run(
        self,
        session: &Session,
        (schema, mut batches): Uploaded,
        identity: &str,
    ) -> Result<i64> {
        let Self { table, held } = self;
        let record_count = batches.iter().map(|batch| batch.num_rows() as i64).sum();
        let (mut schema, mut id) = (schema, None);
        if let Some(held) = &held {
            let kinds = |schema: &Schema| -> Vec<(String, DataType)> {
                let fields = schema.fields().iter();
                fields
                    .map(|field| (field.name().clone(), field.data_type().clone()))
                    .collect()
            };
            if kinds(&held.schema()) != kinds(&schema) {
                return plan_err!("the rows differ from the columns of the table {table}");
            }
            schema = held.schema();
            let added = (batches.iter())
                .map(|batch| RecordBatch::try_new(Arc::clone(&schema), batch.columns().to_vec()))
                .collect::<Result<Vec<_>, _>>()?;
            batches = merged(session.rows(&table)?, added)?;
            id = id_column(held);
        }
        let rows = MemTable::try_new(schema, vec![batches])?;
        session.register_scanned_table(table, Arc::new(rows), id.as_deref(), identity)?;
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
        Ingest::new(session, asked)?.run(session, uploaded, &self.identity())
    }
}
