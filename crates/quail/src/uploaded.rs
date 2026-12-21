use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, PoisonError, RwLock};

use async_trait::async_trait;
use datafusion::arrow::array::{
    Array, ArrayRef, BooleanArray, RecordBatch, RecordBatchOptions, UInt64Array,
};
use datafusion::arrow::compute::kernels::zip::zip;
use datafusion::arrow::compute::{and, concat_batches, filter_record_batch};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::row::{OwnedRow, RowConverter, SortField};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::catalog::{SchemaProvider, Session, TableProvider};
use datafusion::common::{DFSchema, Result, SchemaExt, exec_err, not_impl_err, plan_err};
use datafusion::datasource::TableType;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::sink::{DataSink, DataSinkExec};
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::dml::InsertOp;
use datafusion::logical_expr::{Expr, ExprSchemable};
use datafusion::physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan};
use futures::TryStreamExt;

const MAX_MERGED_ROWS: usize = 1 << 16;

#[derive(Debug, Clone, Default)]
pub(crate) struct Held {
    batches: Vec<RecordBatch>,
    ids: Arc<HashSet<OwnedRow>>,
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
    defaults: HashMap<String, Expr>,
    memory: MemoryReservation,
    held: RwLock<Held>,
}

fn num_bytes(batches: &[RecordBatch]) -> usize {
    let columns = batches.iter().flat_map(RecordBatch::columns);
    let sizes = columns.map(|column| column.to_data().get_slice_memory_size());
    sizes.sum::<Result<usize, _>>().unwrap_or(usize::MAX)
}

pub(crate) fn rebuilt(
    schema: &SchemaRef,
    columns: Vec<ArrayRef>,
    num_rows: usize,
) -> Result<RecordBatch> {
    let rows = RecordBatchOptions::new().with_row_count(Some(num_rows));
    Ok(RecordBatch::try_new_with_options(
        Arc::clone(schema),
        columns,
        &rows,
    )?)
}

fn counted(count: u64) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "count",
        DataType::UInt64,
        false,
    )]));
    let counts = Arc::new(UInt64Array::from(vec![count])) as ArrayRef;
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![counts])?;
    let source = MemorySourceConfig::try_new(&[vec![batch]], schema, None)?;
    Ok(DataSourceExec::from_data_source(source))
}

impl Uploaded {
    fn held(&self) -> std::sync::RwLockWriteGuard<'_, Held> {
        self.held.write().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self, added: Vec<RecordBatch>, replace: bool) -> Result<()> {
        let mut held = self.held();
        self.swap(&mut held, added, replace)
    }

    fn swap(&self, held: &mut Held, added: Vec<RecordBatch>, replace: bool) -> Result<()> {
        let mut batches = match replace {
            true => Vec::new(),
            false => held.batches.clone(),
        };
        let added: Vec<RecordBatch> = (added.into_iter())
            .filter(|batch| batch.num_rows() > 0)
            .map(|batch| rebuilt(&self.schema, batch.columns().to_vec(), batch.num_rows()))
            .collect::<Result<_>>()?;
        let ids = match (&self.id, replace) {
            (Some(id), true) => id.taken(&self.schema, &added, &HashSet::new())?,
            (Some(id), false) => id.taken(&self.schema, &added, &held.ids)?,
            (None, _) => Vec::new(),
        };
        for batch in added {
            batches.push(batch);
            while let [.., before, last] = batches.as_slice()
                && before.num_rows() <= 2 * last.num_rows()
                && before.num_rows() + last.num_rows() <= MAX_MERGED_ROWS
            {
                let merged = concat_batches(&self.schema, [before, last])?;
                batches.truncate(batches.len() - 2);
                batches.push(merged);
            }
        }
        self.memory.try_resize(num_bytes(&batches))?;
        let mut kept = match replace {
            true => Arc::default(),
            false => std::mem::take(&mut held.ids),
        };
        Arc::make_mut(&mut kept).extend(ids);
        let written = held.version.written + 1;
        let replaced = if replace {
            written
        } else {
            held.version.replaced
        };
        *held = Held {
            batches,
            ids: kept,
            version: Version { written, replaced },
        };
        Ok(())
    }

    fn changed(
        &self,
        change: impl Fn(&RecordBatch) -> Result<(Option<RecordBatch>, usize)>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let mut held = self.held();
        let (mut batches, mut count) = (Vec::new(), 0);
        for batch in &held.batches {
            let (changed, num_rows) = change(batch)?;
            count += num_rows;
            batches.push(changed.unwrap_or_else(|| batch.clone()));
        }
        if count > 0 {
            self.swap(&mut held, batches, true)?;
        }
        counted(count as u64)
    }

    fn mask(
        &self,
        state: &dyn Session,
        filters: &[Expr],
        batch: &RecordBatch,
    ) -> Result<BooleanArray> {
        let schema = DFSchema::try_from(Arc::clone(&self.schema))?;
        let mut mask = BooleanArray::from(vec![true; batch.num_rows()]);
        for filter in filters {
            let tested = state.create_physical_expr(filter.clone(), &schema)?;
            let tested = tested.evaluate(batch)?.into_array(batch.num_rows())?;
            let tested = (tested.as_any().downcast_ref::<BooleanArray>()).ok_or_else(|| {
                datafusion::common::internal_datafusion_err!("a WHERE that is not true or false")
            })?;
            mask = and(&mask, tested)?;
        }
        Ok(mask.iter().map(|kept| Some(kept == Some(true))).collect())
    }

    fn deleted(&self, state: &dyn Session, filters: &[Expr]) -> Result<Arc<dyn ExecutionPlan>> {
        self.changed(|batch| {
            let mask = self.mask(state, filters, batch)?;
            let count = mask.true_count();
            let kept = datafusion::arrow::compute::not(&mask)?;
            Ok((
                (count > 0)
                    .then(|| filter_record_batch(batch, &kept))
                    .transpose()?,
                count,
            ))
        })
    }

    fn updated(
        &self,
        state: &dyn Session,
        assignments: &[(String, Expr)],
        filters: &[Expr],
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = DFSchema::try_from(Arc::clone(&self.schema))?;
        let mut computed = HashMap::new();
        for (name, value) in assignments {
            let kind = self.schema.field_with_name(name)?.data_type();
            let value = match value.get_type(&schema)? == *kind {
                true => value.clone(),
                false => datafusion::logical_expr::cast(value.clone(), kind.clone()),
            };
            computed.insert(name.as_str(), state.create_physical_expr(value, &schema)?);
        }
        self.changed(|batch| {
            let mask = self.mask(state, filters, batch)?;
            let count = mask.true_count();
            if count == 0 {
                return Ok((None, 0));
            }
            let columns = (self.schema.fields().iter().zip(batch.columns()))
                .map(|(field, held)| match computed.get(field.name().as_str()) {
                    None => Ok(Arc::clone(held)),
                    Some(value) => {
                        let value = value.evaluate_selection(batch, &mask)?;
                        let value = value.into_array(batch.num_rows())?;
                        Ok(zip(&mask, &value.as_ref(), &held.as_ref())?)
                    }
                })
                .collect::<Result<Vec<ArrayRef>>>()?;
            Ok((
                Some(rebuilt(&self.schema, columns, batch.num_rows())?),
                count,
            ))
        })
    }

    fn kept(&self) -> Held {
        self.held
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn restore(&self, kept: Held) {
        let mut held = self.held();
        let written = held.version.written + 1;
        self.memory.resize(num_bytes(&kept.batches));
        *held = Held {
            version: Version {
                written,
                replaced: written,
            },
            ..kept
        };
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
            return not_impl_err!("{insert_op} into a table in memory");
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

pub(crate) struct Kept(Arc<Uploaded>, Held);

impl Kept {
    pub(crate) fn restore(self) {
        self.0.restore(self.1);
    }
}

impl UploadedTable {
    pub(crate) fn try_new(
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
        id_column: Option<usize>,
        memory: MemoryReservation,
    ) -> Result<Self> {
        Self::with_defaults(schema, batches, id_column, HashMap::new(), memory)
    }

    pub(crate) fn with_defaults(
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
        id_column: Option<usize>,
        defaults: HashMap<String, Expr>,
        memory: MemoryReservation,
    ) -> Result<Self> {
        let id = id_column
            .map(|column| IdColumn::try_new(&schema, column))
            .transpose()?;
        let uploaded = Uploaded {
            schema,
            id,
            defaults,
            memory,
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

    pub(crate) fn kept(&self) -> Kept {
        Kept(Arc::clone(&self.0), self.0.kept())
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

    fn get_column_default(&self, column: &str) -> Option<&Expr> {
        self.0.defaults.get(column)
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

    async fn delete_from(
        &self,
        state: &dyn Session,
        filters: Vec<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.0.deleted(state, &filters)
    }

    async fn update(
        &self,
        state: &dyn Session,
        assignments: Vec<(String, Expr)>,
        filters: Vec<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.0.updated(state, &assignments, &filters)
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
