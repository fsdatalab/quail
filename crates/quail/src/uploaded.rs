use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use async_trait::async_trait;
use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::{Result, SchemaExt, not_impl_err};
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

#[derive(Debug)]
struct Uploaded {
    schema: SchemaRef,
    batches: RwLock<Vec<RecordBatch>>,
    version: AtomicU64,
}

impl Uploaded {
    fn write(&self, added: Vec<RecordBatch>, replace: bool) -> Result<()> {
        let mut held = (self.batches.write()).unwrap_or_else(PoisonError::into_inner);
        let mut batches = if replace { Vec::new() } else { held.clone() };
        for batch in added.into_iter().filter(|batch| batch.num_rows() > 0) {
            let columns = batch.columns().to_vec();
            batches.push(RecordBatch::try_new(Arc::clone(&self.schema), columns)?);
            while let [.., before, last] = batches.as_slice()
                && before.num_rows() <= 2 * last.num_rows()
                && before.num_rows() + last.num_rows() <= MAX_MERGED_ROWS
            {
                let merged = concat_batches(&self.schema, [before, last])?;
                batches.truncate(batches.len() - 2);
                batches.push(merged);
            }
        }
        *held = batches;
        self.version.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn version(&self) -> u64 {
        self.version.load(Ordering::SeqCst)
    }

    fn scan(&self, projection: Option<&Vec<usize>>) -> Result<Arc<dyn ExecutionPlan>> {
        let batches = (self.batches.read())
            .unwrap_or_else(PoisonError::into_inner)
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
    pub(crate) fn try_new(schema: SchemaRef, batches: Vec<RecordBatch>) -> Result<Self> {
        let uploaded = Uploaded {
            schema,
            batches: RwLock::default(),
            version: AtomicU64::new(0),
        };
        uploaded.write(batches, true)?;
        Ok(Self(Arc::new(uploaded)))
    }

    pub(crate) fn replace(&self, batches: Vec<RecordBatch>) -> Result<()> {
        self.0.write(batches, true)
    }

    pub(crate) fn version(&self) -> u64 {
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
