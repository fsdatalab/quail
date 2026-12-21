use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, PoisonError, RwLock};

use async_trait::async_trait;
use datafusion::arrow::array::{Array, RecordBatch};
use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::row::{OwnedRow, RowConverter, SortField};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::catalog::{SchemaProvider, Session, TableProvider};
use datafusion::common::{Result, SchemaExt, exec_err, not_impl_err, plan_err};
use datafusion::datasource::TableType;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::sink::{DataSink, DataSinkExec};
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::Expr;
use datafusion::logical_expr::dml::InsertOp;
use datafusion::physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan};
use futures::TryStreamExt;

const MAX_MERGED_ROWS: usize = 1 << 16;

#[derive(Debug, Default)]
struct Held {
    batches: Vec<RecordBatch>,
    ids: HashSet<OwnedRow>,
    version: Version,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Version {
    written: u64,
    replaced: u64,
}

impl Version {
    pub(crate) fn extends_to(self, later: Version) -> bool {
        self.replaced == later.replaced && self.written < later.written
    }
}

#[derive(Debug)]
pub(crate) struct IdColumn(usize, RowConverter);

impl IdColumn {
    pub(crate) fn try_new(schema: &SchemaRef, column: usize) -> Result<Self> {
        let kind = schema.field(column).data_type().clone();
        Ok(Self(column, RowConverter::new(vec![SortField::new(kind)])?))
    }

    pub(crate) fn taken(
        &self,
        schema: &SchemaRef,
        added: &[RecordBatch],
        held: &HashSet<OwnedRow>,
    ) -> Result<Vec<OwnedRow>> {
        let name = schema.field(self.0).name();
        let mut ids = HashSet::new();
        for batch in added {
            let values = batch.column(self.0);
            if values.logical_null_count() > 0 {
                return plan_err!("the id column {name} takes no NULL");
            }
            let rows = self.1.convert_columns(&[Arc::clone(values)])?;
            for (row, id) in rows.iter().enumerate() {
                let id = id.owned();
                if held.contains(&id) || !ids.insert(id) {
                    let id = array_value_to_string(values, row)?;
                    return plan_err!(
                        "the id column {name} holds each id once, and {id} comes twice"
                    );
                }
            }
        }
        Ok(ids.into_iter().collect())
    }
}

#[derive(Debug)]
struct Uploaded {
    schema: SchemaRef,
    id: Option<IdColumn>,
    held: RwLock<Held>,
}

impl Uploaded {
    fn new_ids(&self, added: &[RecordBatch], held: &HashSet<OwnedRow>) -> Result<Vec<OwnedRow>> {
        match &self.id {
            Some(id) => id.taken(&self.schema, added, held),
            None => Ok(Vec::new()),
        }
    }

    fn write(&self, added: Vec<RecordBatch>, replace: bool) -> Result<()> {
        let mut held = self.held.write().unwrap_or_else(PoisonError::into_inner);
        let mut next = Held::default();
        if !replace {
            next.batches = held.batches.clone();
        }
        let added: Vec<RecordBatch> = (added.into_iter())
            .filter(|batch| batch.num_rows() > 0)
            .map(|batch| RecordBatch::try_new(Arc::clone(&self.schema), batch.columns().to_vec()))
            .collect::<Result<_, _>>()?;
        let ids = self.new_ids(&added, if replace { &next.ids } else { &held.ids })?;
        for batch in added {
            next.batches.push(batch);
            while let [.., before, last] = next.batches.as_slice()
                && before.num_rows() <= 2 * last.num_rows()
                && before.num_rows() + last.num_rows() <= MAX_MERGED_ROWS
            {
                let merged = concat_batches(&self.schema, [before, last])?;
                next.batches.truncate(next.batches.len() - 2);
                next.batches.push(merged);
            }
        }
        let written = held.version.written + 1;
        if !replace {
            next.ids = std::mem::take(&mut held.ids);
        }
        next.ids.extend(ids);
        next.version = Version {
            written,
            replaced: if replace {
                written
            } else {
                held.version.replaced
            },
        };
        *held = next;
        Ok(())
    }

    fn version(&self) -> Version {
        (self.held.read().unwrap_or_else(PoisonError::into_inner)).version
    }

    fn scan(&self, projection: Option<&Vec<usize>>) -> Result<Arc<dyn ExecutionPlan>> {
        let batches = (self.held.read().unwrap_or_else(PoisonError::into_inner))
            .batches
            .clone();
        let schema = Arc::clone(&self.schema);
        let source = MemorySourceConfig::try_new(&[batches], schema, projection.cloned())?;
        Ok(DataSourceExec::from_data_source(source))
    }

    fn appended(
        self: &Arc<Self>,
        input: Arc<dyn ExecutionPlan>,
        insert_op: InsertOp,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if insert_op != InsertOp::Append {
            return not_impl_err!("{insert_op} into an uploaded table");
        }
        (self.schema).logically_equivalent_names_and_types(&input.schema())?;
        let sink = Arc::clone(self) as Arc<dyn DataSink>;
        Ok(Arc::new(DataSinkExec::new(input, sink, None)))
    }
}

impl DisplayAs for Uploaded {
    fn fmt_as(&self, _format: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("UploadedTable")
    }
}

#[async_trait]
impl DataSink for Uploaded {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    async fn write_all(
        &self,
        data: SendableRecordBatchStream,
        _context: &Arc<TaskContext>,
    ) -> Result<u64> {
        let added: Vec<RecordBatch> = data.try_collect().await?;
        let count = added.iter().map(|batch| batch.num_rows() as u64).sum();
        self.write(added, false)?;
        Ok(count)
    }
}

#[derive(Debug)]
pub(crate) struct UploadedTable(Arc<Uploaded>);

impl UploadedTable {
    pub(crate) fn try_new(
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
        id_column: Option<usize>,
    ) -> Result<Self> {
        let id = id_column
            .map(|column| IdColumn::try_new(&schema, column))
            .transpose()?;
        let uploaded = Uploaded {
            schema,
            id,
            held: RwLock::default(),
        };
        uploaded.write(batches, true)?;
        Ok(Self(Arc::new(uploaded)))
    }

    pub(crate) fn replace(&self, batches: Vec<RecordBatch>) -> Result<()> {
        self.0.write(batches, true)
    }

    pub(crate) fn version(&self) -> Version {
        self.0.version()
    }
}

#[async_trait]
impl TableProvider for UploadedTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(DataSink::schema(self.0.as_ref()))
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.0.scan(projection)
    }

    async fn insert_into(
        &self,
        _state: &dyn Session,
        input: Arc<dyn ExecutionPlan>,
        insert_op: InsertOp,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.0.appended(input, insert_op)
    }
}

#[derive(Debug, Default)]
pub(crate) struct Tables(RwLock<HashMap<String, Arc<dyn TableProvider>>>);

impl Tables {
    pub(crate) fn replace(&self, name: &str, table: Arc<dyn TableProvider>) {
        let mut tables = self.0.write().unwrap_or_else(PoisonError::into_inner);
        tables.insert(name.to_string(), table);
    }
}

#[async_trait]
impl SchemaProvider for Tables {
    fn table_names(&self) -> Vec<String> {
        let tables = self.0.read().unwrap_or_else(PoisonError::into_inner);
        tables.keys().cloned().collect()
    }

    async fn table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        let tables = self.0.read().unwrap_or_else(PoisonError::into_inner);
        Ok(tables.get(name).cloned())
    }

    fn register_table(
        &self,
        name: String,
        table: Arc<dyn TableProvider>,
    ) -> Result<Option<Arc<dyn TableProvider>>> {
        match (self.0.write().unwrap_or_else(PoisonError::into_inner)).entry(name) {
            Entry::Occupied(held) => exec_err!("The table {} already exists", held.key()),
            Entry::Vacant(free) => {
                free.insert(table);
                Ok(None)
            }
        }
    }

    fn deregister_table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        let mut tables = self.0.write().unwrap_or_else(PoisonError::into_inner);
        Ok(tables.remove(name))
    }

    fn table_exist(&self, name: &str) -> bool {
        let tables = self.0.read().unwrap_or_else(PoisonError::into_inner);
        tables.contains_key(name)
    }
}
