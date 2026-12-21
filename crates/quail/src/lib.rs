#[cfg(test)]
use quail_dylib as _;

mod depth;
mod executor;
pub mod finished;
mod images;
pub mod planning;
pub mod region_run;
pub mod report;
pub mod request;
pub mod results;
pub mod shared;
pub mod stages;
mod uploaded;
pub mod workers;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use datafusion::arrow::array::{ArrayRef, AsArray, RecordBatch, RecordBatchOptions, StringArray};
use datafusion::arrow::compute::{can_cast_types, cast};
use datafusion::arrow::datatypes::{DataType, Schema, SchemaRef, UInt64Type};
use datafusion::catalog::{CatalogProvider, SchemaProvider, TableProvider};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{
    Constraint, Constraints, DataFusionError, Result, ScalarValue, TableReference, plan_err,
};
use datafusion::dataframe::DataFrame;
use datafusion::datasource::{MemTable, provider_as_source};
use datafusion::execution::SessionState;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::logical_expr::dml::InsertOp;
use datafusion::logical_expr::{
    DdlStatement, DmlStatement, Expr, LogicalPlan, LogicalPlanBuilder, Statement, TableType,
    WriteOp,
};
use datafusion::optimizer::Optimizer;
use datafusion::optimizer::simplify_expressions::SimplifyExpressions;
use datafusion::prelude::SessionContext;
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use quail_datafusion::{
    IdentifiedTable, InputRows, ModelRegion, RegionRunner, SharedInput, quail_column_names,
    quail_schema,
};
use tokio::runtime::Runtime;
use tokio::sync::mpsc::unbounded_channel;

use crate::executor::RegionCall;
use crate::uploaded::{IdColumn, Tables, UploadedTable};

pub fn runtime() -> std::io::Result<Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(quail_datafusion::PLANNING_STACK_BYTES)
        .build()
}
pub use quail_datafusion as extension;
pub use quail_planner as planner;

pub use crate::images::{ImageSizing, image_size};

pub use crate::executor::{
    EngineRegion, Executor, InputHint, Observer, RegionEngine, RegionEvent, RegionRan, RegionSink,
    ScannedTable, region_json,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    pub model: String,
    pub device: String,
    pub gpus: usize,
    pub backend: String,
}

impl EngineConfig {
    pub fn new(model: impl Into<String>, device: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            device: device.into(),
            gpus: 1,
            backend: "quail".to_string(),
        }
    }
}

pub struct Session {
    context: SessionContext,
    base: Option<SessionContext>,
    runtime: Option<Runtime>,
    runner: Arc<Executor>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session").finish_non_exhaustive()
    }
}

fn check_name(name: &TableReference) -> Result<()> {
    let separator = quail_planner::operators::INPUT_SEPARATOR;
    match name.table().contains(separator) {
        true => plan_err!(
            "table name {:?} has {separator:?}, which Quail keeps for the \
             inputs of model regions",
            name.table()
        ),
        false => Ok(()),
    }
}

pub fn register_table(
    context: &SessionContext,
    name: impl Into<TableReference>,
    table: Arc<dyn TableProvider>,
) -> Result<()> {
    let name = name.into();
    check_name(&name)?;
    context.register_table(name, table)?;
    Ok(())
}

pub type AttachedDatabase = (Arc<dyn SchemaProvider>, Arc<dyn CatalogProvider>);

pub fn attach_database(
    context: &SessionContext,
    name: &str,
    open: impl FnOnce() -> Result<AttachedDatabase>,
) -> Result<()> {
    let separator = quail_planner::operators::INPUT_SEPARATOR;
    if name.is_empty() || name.len() > 255 || name.contains(separator) || name.contains('\0') {
        return datafusion::common::plan_err!(
            "An attached database's name has 1 to 255 bytes, and neither {separator:?} nor NUL"
        );
    }
    let state = context.state();
    let default = context
        .catalog(&state.config_options().catalog.default_catalog)
        .ok_or_else(|| {
            datafusion::common::internal_datafusion_err!("Expected a default catalog")
        })?;
    static RESERVING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let reserved = {
        let _reserving = RESERVING.lock().expect("the attach lock");
        let free = context.catalog(name).is_none() && default.schema(name).is_none();
        if free {
            default.register_schema(name, Arc::new(Opening(name.to_string())))?;
        }
        free
    };
    if !reserved {
        return datafusion::common::plan_err!("The name {name} is already attached");
    }
    match open() {
        Ok((tables, schemas)) => {
            default.register_schema(name, tables)?;
            context.register_catalog(name, schemas);
            Ok(())
        }
        Err(error) => {
            let _ = default.deregister_schema(name, false);
            Err(error)
        }
    }
}

#[derive(Debug)]
struct Opening(String);

#[async_trait::async_trait]
impl SchemaProvider for Opening {
    fn table_names(&self) -> Vec<String> {
        Vec::new()
    }

    async fn table(&self, _name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        Ok(None)
    }

    fn register_table(
        &self,
        _name: String,
        _table: Arc<dyn TableProvider>,
    ) -> Result<Option<Arc<dyn TableProvider>>> {
        datafusion::common::plan_err!(
            "The database {} is still opening; it takes no table",
            self.0
        )
    }

    fn table_exist(&self, _name: &str) -> bool {
        false
    }
}

pub fn register_scanned_table(
    context: &SessionContext,
    name: impl Into<TableReference>,
    table: Arc<dyn TableProvider>,
    id_column: Option<&str>,
    identity: &str,
) -> Result<()> {
    let schema = table.schema();
    let key = id_column.and_then(|column| schema.index_of(column).ok());
    if let (Some(key), Some(memory)) = (key, table.downcast_ref::<MemTable>()) {
        let mut batches = Vec::new();
        for partition in &memory.batches {
            let held = partition.try_read().map_err(|_| {
                datafusion::common::internal_datafusion_err!("a statement writes the table")
            })?;
            batches.extend(held.iter().cloned());
        }
        IdColumn::try_new(&schema, key)?.taken(&schema, &batches, &Default::default())?;
    }
    register_table(context, name, identified(context, table, key, identity))
}

fn identified(
    context: &SessionContext,
    table: Arc<dyn TableProvider>,
    key: Option<usize>,
    identity: &str,
) -> Arc<dyn TableProvider> {
    let keys = key.map(|key| Constraint::PrimaryKey(vec![key]));
    let constraints = Constraints::new_unverified(keys.into_iter().collect());
    let state = context.state();
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(state.config().clone())
        .with_runtime_env(Arc::clone(state.runtime_env()))
        .with_default_features()
        .build();
    let table = ScannedTable::new(table, state, constraints);
    Arc::new(IdentifiedTable::new(Arc::new(table), identity))
}

impl Session {
    pub fn new(config: &EngineConfig) -> Result<Self> {
        Self::with_executor(Arc::new(Executor::open(config)?))
    }

    pub fn with_executor(executor: Arc<Executor>) -> Result<Self> {
        let context = quail_datafusion::session_context_with_rules(
            Arc::clone(&executor) as Arc<dyn RegionRunner>,
            executor.rules.clone(),
        )?;
        let state = context.state();
        let defaults = &state.config_options().catalog;
        if let Some(catalog) = context.catalog(&defaults.default_catalog) {
            catalog.register_schema(&defaults.default_schema, Arc::new(Tables::default()))?;
        }
        Ok(Self {
            context,
            base: None,
            runtime: Some(runtime()?),
            runner: executor,
        })
    }

    pub fn with_executor_on(executor: Arc<Executor>, base: SessionContext) -> Result<Self> {
        let state =
            quail_datafusion::QuailExtension::new(Arc::clone(&executor) as Arc<dyn RegionRunner>)
                .with_logical_rules(executor.rules.clone())?
                .register(base.state())?;
        Ok(Self {
            context: SessionContext::new_with_state(state),
            base: Some(base),
            runtime: Some(runtime()?),
            runner: executor,
        })
    }

    pub fn observe(&self, observer: Option<Observer>, answers: bool) {
        self.runner.observe(observer, answers);
    }

    pub fn interrupt(&self) {
        self.runner.interrupt();
    }

    pub fn resume(&self) {
        self.runner.resume();
    }

    pub fn progress(&self) -> Option<serde_json::Value> {
        self.runner.progress()
    }

    pub fn take_regions<T, E>(
        &self,
        each: impl FnMut(RegionRan) -> std::result::Result<T, E>,
    ) -> std::result::Result<Vec<T>, E> {
        self.runner.take_regions(each)
    }

    pub fn discard_regions(&self) {
        self.runner.discard_regions();
    }

    pub fn context(&self) -> &SessionContext {
        &self.context
    }

    pub fn reserve_memory(&self, consumer: &str) -> MemoryReservation {
        MemoryConsumer::new(consumer).register(&self.context.runtime_env().memory_pool)
    }

    pub fn has_function(&self, name: &str) -> bool {
        self.context.state().scalar_functions().contains_key(name)
    }

    pub fn register_table(&self, name: &str, table: Arc<dyn TableProvider>) -> Result<()> {
        register_table(&self.context, name, table)
    }

    pub fn attach_database(
        &self,
        name: &str,
        open: impl FnOnce() -> Result<AttachedDatabase>,
    ) -> Result<()> {
        attach_database(&self.context, name, open)
    }

    pub fn register_rows(
        &self,
        name: impl Into<TableReference>,
        (schema, batches): shared::Table,
        id_column: Option<&str>,
    ) -> Result<()> {
        static NUM_UPLOADS: AtomicU64 = AtomicU64::new(0);
        let name = name.into();
        let held = self.table(&name)?;
        let scanned = (held.as_ref())
            .and_then(|held| held.downcast_ref::<IdentifiedTable>())
            .and_then(|held| held.inner().downcast_ref::<ScannedTable>());
        if let Some(scanned) = scanned
            && scanned.replace_rows(&schema, id_column, &batches)?
        {
            return Ok(());
        }
        check_name(&name)?;
        let key = id_column.and_then(|column| schema.index_of(column).ok());
        let table = UploadedTable::try_new(schema, batches, key)?;
        let identity = format!("upload:{}", NUM_UPLOADS.fetch_add(1, Ordering::Relaxed));
        let table = identified(&self.context, Arc::new(table), key, &identity);
        let tables = self.schema_of(&name);
        match tables
            .as_ref()
            .and_then(|(tables, _)| tables.downcast_ref::<Tables>())
        {
            Some(tables) => tables.replace(name.table(), table),
            None => {
                self.context.deregister_table(name.clone())?;
                self.context.register_table(name, table)?;
            }
        }
        Ok(())
    }

    fn schema_of(&self, table: &TableReference) -> Option<(Arc<dyn SchemaProvider>, String)> {
        let state = self.context.state();
        let defaults = &state.config_options().catalog;
        let resolved = (table.clone()).resolve(&defaults.default_catalog, &defaults.default_schema);
        let schema = (self.context.catalog(&resolved.catalog))
            .and_then(|catalog| catalog.schema(&resolved.schema))?;
        Some((schema, resolved.table.to_string()))
    }

    pub fn append_rows(&self, table: TableReference, rows: shared::Table) -> Result<u64> {
        let (_, counts) = self.collected(Asked::Append(table, rows), &[])?;
        let counts = counts.iter().filter_map(|batch| batch.columns().first());
        Ok(counts
            .filter_map(|counts| counts.as_primitive_opt::<UInt64Type>())
            .map(|counts| counts.iter().flatten().sum::<u64>())
            .sum())
    }

    pub fn sql(&self, query: &str) -> Result<Vec<RecordBatch>> {
        Ok(self.sql_in_dialect(query, None, &[])?.1)
    }

    pub fn sql_in_dialect(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
    ) -> Result<(SchemaRef, Vec<RecordBatch>)> {
        self.collected(Asked::sql(query, dialect), parameters)
    }

    fn collected(
        &self,
        asked: Asked,
        parameters: &[ScalarValue],
    ) -> Result<(SchemaRef, Vec<RecordBatch>)> {
        let (sender, received) = std::sync::mpsc::channel();
        self.query_run(asked, parameters).run(&sender)?;
        drop(sender);
        let mut schema = None;
        let mut batches = Vec::new();
        for streamed in received {
            match streamed {
                Streamed::Schema(found, _) => schema = Some(found),
                Streamed::Batch(batch) => batches.push(batch),
                Streamed::Failed(error) => return Err(error),
                Streamed::Done => {}
            }
        }
        let schema = schema
            .ok_or_else(|| DataFusionError::Execution("the query returned no schema".into()))?;
        Ok((schema, batches))
    }

    pub fn sql_stream(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
    ) -> Result<RowStream> {
        let (sender, received) = std::sync::mpsc::channel();
        let run = self.query_run(Asked::sql(query, dialect), parameters);
        std::thread::Builder::new()
            .name("quail-query".into())
            .stack_size(quail_datafusion::PLANNING_STACK_BYTES)
            .spawn(move || {
                let failed = sender.clone();
                if let Err(error) = run.run(&sender) {
                    let _ = failed.send(Streamed::Failed(error));
                }
            })?;
        match received.recv() {
            Ok(Streamed::Schema(schema, returns_rows)) => Ok(RowStream {
                schema,
                returns_rows,
                received,
                ended: false,
            }),
            Ok(Streamed::Failed(error)) => Err(error),
            _ => Err(DataFusionError::Execution(
                "the query ended before its schema".into(),
            )),
        }
    }

    fn query_run(&self, asked: Asked, parameters: &[ScalarValue]) -> QueryRun {
        QueryRun {
            context: self.context.clone(),
            base: self.base.clone(),
            runtime: self.runtime().handle().clone(),
            runner: Arc::clone(&self.runner),
            asked,
            parameters: parameters.to_vec(),
        }
    }

    pub fn schemas(&self) -> Vec<(String, String)> {
        let mut found = Vec::new();
        for catalog_name in self.context.catalog_names() {
            let Some(catalog) = self.context.catalog(&catalog_name) else {
                continue;
            };
            for schema_name in catalog.schema_names() {
                found.push((catalog_name.clone(), schema_name));
            }
        }
        found
    }

    pub fn tables(&self) -> Result<Vec<(TableReference, TableType)>> {
        let separator = quail_planner::operators::INPUT_SEPARATOR;
        self.runtime().block_on(async {
            let mut found = Vec::new();
            for catalog_name in self.context.catalog_names() {
                let Some(catalog) = self.context.catalog(&catalog_name) else {
                    continue;
                };
                for schema_name in catalog.schema_names() {
                    let Some(schema) = catalog.schema(&schema_name) else {
                        continue;
                    };
                    for name in schema.table_names() {
                        if name.contains(separator) {
                            continue;
                        }
                        if let Ok(Some(kind)) = schema.table_type(&name).await {
                            let reference = TableReference::full(
                                catalog_name.as_str(),
                                schema_name.as_str(),
                                name.as_str(),
                            );
                            found.push((reference, kind));
                        }
                    }
                }
            }
            Ok(found)
        })
    }

    pub fn table(&self, table: &TableReference) -> Result<Option<Arc<dyn TableProvider>>> {
        let Some((schema, name)) = self.schema_of(table) else {
            return Ok(None);
        };
        self.runtime().block_on(schema.table(&name))
    }

    pub fn parameter_types(
        &self,
        query: &str,
        dialect: Option<&str>,
    ) -> Result<Vec<Option<DataType>>> {
        let run = self.query_run(Asked::sql(query, dialect), &[]);
        let types = self.planned(async {
            let frame = run.frame(false).await?;
            frame.logical_plan().get_parameter_types()
        })?;
        let mut found = vec![None; num_parameters(types.keys())?];
        for (name, kind) in types {
            found[position(&name)? - 1] = kind;
        }
        Ok(found)
    }

    pub fn number_parameters(&self, query: &str, dialect: Option<&str>) -> Result<String> {
        use datafusion::sql::sqlparser::{dialect, tokenizer};

        let named = dialect.unwrap_or("generic");
        let named = if named == "bq" { "bigquery" } else { named };
        let Some(dialect) = dialect::dialect_from_str(named) else {
            return Ok(query.to_string());
        };
        let Ok(tokens) =
            tokenizer::Tokenizer::new(dialect.as_ref(), query).tokenize_with_location()
        else {
            return Ok(query.to_string());
        };
        let lines: Vec<&str> = query.split_inclusive('\n').collect();
        let offset = |at: tokenizer::Location| {
            let line = (at.line as usize).saturating_sub(1);
            let before: usize = lines.iter().take(line).map(|line| line.len()).sum();
            let column = (at.column as usize).saturating_sub(1);
            let inside = lines.get(line).map_or(0, |line| {
                (line.char_indices().nth(column)).map_or(line.len(), |(index, _)| index)
            });
            before + inside
        };
        let (mut numbered, mut copied, mut next) = (String::with_capacity(query.len() + 8), 0, 0);
        let marked = |token: &tokenizer::TokenWithSpan, numbered: bool| matches!(&token.token, tokenizer::Token::Placeholder(name) if (name == "?") != numbered);
        if tokens.iter().any(|token| marked(token, false))
            && tokens.iter().any(|token| marked(token, true))
        {
            return datafusion::common::plan_err!(
                "the statement marks parameters with both ? and $n; use one of them"
            );
        }
        for token in tokens {
            if marked(&token, false) {
                let start = offset(token.span.start);
                next += 1;
                numbered.push_str(&query[copied..start]);
                numbered.push_str(&format!("${next}"));
                copied = start + 1;
            }
        }
        numbered.push_str(&query[copied..]);
        Ok(numbered)
    }

    pub fn schema(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: Option<&[ScalarValue]>,
    ) -> Result<Option<SchemaRef>> {
        let run = self.query_run(Asked::sql(query, dialect), parameters.unwrap_or_default());
        self.planned(async {
            let frame = run.frame(parameters.is_some()).await?;
            Ok(run.resolved(frame).await?.2)
        })
    }

    pub fn explain(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
        verbose: bool,
    ) -> Result<Vec<(String, String)>> {
        let run = self.query_run(Asked::sql(query, dialect), parameters);
        self.planned(async { run.explain(run.frame(false).await?, verbose).await })
    }

    pub fn explain_plan(
        &self,
        query: &str,
        dialect: Option<&str>,
        verbose: bool,
    ) -> Result<Vec<(String, String)>> {
        let run = self.query_run(Asked::sql(query, dialect), &[]);
        self.planned(async { Ok(plan_rows(run.frame(false).await?, verbose).await?.1) })
    }

    pub fn explain_statement(
        &self,
        query: &str,
        dialect: Option<&str>,
    ) -> Result<Option<(bool, bool)>> {
        self.planned(async {
            let (_, statement) = parsed(&self.context, query, dialect)?;
            Ok(match statement {
                datafusion::sql::parser::Statement::Explain(explain) => {
                    Some((explain.options.analyze, explain.options.verbose))
                }
                _ => None,
            })
        })
    }

    pub fn optimized_plan(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
    ) -> Result<LogicalPlan> {
        let run = self.query_run(Asked::sql(query, dialect), parameters);
        self.planned(async { run.claimed(run.frame(false).await?) })
    }

    pub fn regions(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
    ) -> Result<Vec<ModelRegion>> {
        regions(&self.optimized_plan(query, dialect, parameters)?)
    }
}

fn regions(plan: &LogicalPlan) -> Result<Vec<ModelRegion>> {
    let mut regions = Vec::new();
    let mut shared = Vec::new();
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Extension(extension) = node {
            if let Some(region) = extension.node.as_any().downcast_ref::<ModelRegion>() {
                regions.push(region.clone());
            }
            if let Some(input) = extension.node.as_any().downcast_ref::<SharedInput>() {
                if shared.contains(&input.key) {
                    return Ok(TreeNodeRecursion::Jump);
                }
                shared.push(input.key);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(regions)
}

pub type RegionInput = (String, SchemaRef, Vec<RecordBatch>);

pub type PlannedEntry = (String, Option<planning::PlannedRegion>);

impl Session {
    pub fn region_inputs(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
    ) -> Result<Vec<Vec<RegionInput>>> {
        let regions = self.regions(query, dialect, parameters)?;
        let run = self.query_run(Asked::sql(query, dialect), parameters);
        self.planned(run.region_inputs(&regions))
    }

    pub fn region_report(
        &self,
        region: &RegionRan,
    ) -> Result<(serde_json::Value, Vec<shared::Table>)> {
        self.runner.region_report(region)
    }

    pub fn plans(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
    ) -> Result<Vec<PlannedEntry>> {
        let regions = self.regions(query, dialect, parameters)?;
        let run = self.query_run(Asked::sql(query, dialect), parameters);
        self.planned(run.plans(&regions))
    }
}

impl Session {
    fn runtime(&self) -> &Runtime {
        self.runtime
            .as_ref()
            .expect("a session's runtime until it drops")
    }

    fn planned<T: Send>(&self, plan: impl Future<Output = Result<T>> + Send) -> Result<T> {
        std::thread::scope(|scope| {
            let planner = std::thread::Builder::new()
                .name("quail-plan".into())
                .stack_size(quail_datafusion::PLANNING_STACK_BYTES)
                .spawn_scoped(scope, || self.runtime().block_on(plan))?;
            planner
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

enum Streamed {
    Schema(SchemaRef, bool),
    Batch(RecordBatch),
    Failed(DataFusionError),
    Done,
}

pub struct RowStream {
    schema: SchemaRef,
    returns_rows: bool,
    received: std::sync::mpsc::Receiver<Streamed>,
    ended: bool,
}

impl std::fmt::Debug for RowStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RowStream").finish_non_exhaustive()
    }
}

impl RowStream {
    pub fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    pub fn returns_rows(&self) -> bool {
        self.returns_rows
    }
}

impl Iterator for RowStream {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.ended {
            return None;
        }
        let found = match self.received.recv() {
            Ok(Streamed::Batch(batch)) => return Some(Ok(batch)),
            Ok(Streamed::Failed(error)) => Some(Err(error)),
            Ok(Streamed::Done) => None,
            Ok(Streamed::Schema(_, _)) => Some(Err(DataFusionError::Internal(
                "a query sent its schema twice".into(),
            ))),
            Err(_) => Some(Err(DataFusionError::Execution(
                "the query stopped before its end".into(),
            ))),
        };
        self.ended = true;
        found
    }
}

enum Asked {
    Sql(String, Option<String>),
    Append(TableReference, shared::Table),
}

impl Asked {
    fn sql(query: &str, dialect: Option<&str>) -> Self {
        Self::Sql(query.to_string(), dialect.map(str::to_string))
    }
}

struct QueryRun {
    context: SessionContext,
    base: Option<SessionContext>,
    runtime: tokio::runtime::Handle,
    runner: Arc<Executor>,
    asked: Asked,
    parameters: Vec<ScalarValue>,
}

type Batches = BoxStream<'static, Result<RecordBatch>>;

impl QueryRun {
    fn run(self, sent: &std::sync::mpsc::Sender<Streamed>) -> Result<()> {
        let (runtime, runner) = (self.runtime.clone(), Arc::clone(&self.runner));
        let (sender, mut calls) = unbounded_channel::<RegionCall>();
        let _caller = runner.enter(sender)?;
        let mut stopped = runner.stopped();
        let mut failed = None;
        let out = sent.clone();
        runtime.block_on(async {
            let query = runtime.spawn(async move { self.stream(&out).await });
            tokio::pin!(query);
            loop {
                tokio::select! {
                    biased;
                    done = &mut query => break done
                        .map_err(|error| DataFusionError::External(Box::new(error)))
                        .and_then(|done| done),
                    Some(call) = calls.recv() => match &failed {
                        None => failed = runner.serve(call).err(),
                        Some(error) => call.refuse(error),
                    },
                    Ok(_) = stopped.wait_for(|stopped| *stopped) => {
                        query.abort();
                        break (&mut query).await.unwrap_or_else(|_| Err(stopped_query()));
                    }
                }
            }
        })?;
        let _ = sent.send(Streamed::Done);
        Ok(())
    }

    async fn stream(&self, out: &std::sync::mpsc::Sender<Streamed>) -> Result<()> {
        let frame = self.frame(true).await?;
        let (state, plan, schema) = self.resolved(frame).await?;
        if *self.runner.stopped().borrow() {
            return Err(stopped_query());
        }
        let mut analyzed = None;
        let (shown, mut batches) = match (plan, &schema) {
            (LogicalPlan::Statement(statement), _) => {
                if let Some(base) = &self.base
                    && matches!(
                        statement,
                        Statement::SetVariable(_) | Statement::ResetVariable(_)
                    )
                {
                    base.execute_logical_plan(LogicalPlan::Statement(statement.clone()))
                        .await?;
                }
                let plan = LogicalPlan::Statement(statement);
                executed(self.context.execute_logical_plan(plan).await?).await?
            }
            (plan @ LogicalPlan::Ddl(_), _) => {
                let context = SessionContext::new_with_state(state);
                executed(context.execute_logical_plan(plan).await?).await?
            }
            (plan @ LogicalPlan::Explain(_), Some(schema)) => {
                let rows = self.explain(DataFrame::new(state, plan), false).await?;
                let batches = futures::stream::iter([texts(schema, rows)]);
                (Arc::clone(schema), batches.boxed())
            }
            (plan @ LogicalPlan::Analyze(_), Some(schema)) => {
                let batches = planned_stream(&state, &state.optimize(&plan)?).await?;
                analyzed = Some(DataFrame::new(state, plan));
                (Arc::clone(schema), batches.boxed())
            }
            (plan, schema) => {
                let batches = planned_stream(&state, &plan).await?;
                let schema = schema.clone().unwrap_or_else(|| batches.schema());
                (schema, batches.boxed())
            }
        };
        let sent = Streamed::Schema(Arc::clone(&shown), schema.is_some());
        let mut reads = out.send(sent).is_ok();
        while reads && let Some(batch) = batches.try_next().await? {
            let rows = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
            let columns = batch.columns().to_vec();
            let batch = RecordBatch::try_new_with_options(Arc::clone(&shown), columns, &rows)?;
            reads = out.send(Streamed::Batch(batch)).is_ok();
        }
        if reads && let Some(frame) = analyzed {
            let verbose = matches!(frame.logical_plan(), LogicalPlan::Analyze(run) if run.verbose);
            let regions = self.analyzed_regions(frame, verbose).await?;
            let _ = out.send(Streamed::Batch(texts(&shown, regions)?));
        }
        Ok(())
    }

    async fn frame(&self, bound: bool) -> Result<DataFrame> {
        let (state, mut plan) = match &self.asked {
            Asked::Sql(query, dialect) => {
                let (state, statement) = parsed(&self.context, query, dialect.as_deref())?;
                let plan = state.statement_to_plan(statement).await?;
                (state, plan)
            }
            Asked::Append(table, rows) => {
                let plan = appended(&self.context, table, rows).await?;
                (self.context.state(), plan)
            }
        };
        depth::check_plan(&plan)?;
        let wanted = match &plan {
            LogicalPlan::Statement(Statement::Prepare(_)) => 0,
            plan => num_parameters(plan.get_parameter_names()?.iter())?,
        };
        if (bound || !self.parameters.is_empty()) && wanted != self.parameters.len() {
            return plan_err!(
                "the statement takes {wanted} parameters, and {} are bound",
                self.parameters.len()
            );
        }
        if !self.parameters.is_empty() {
            plan = plan.with_param_values(self.parameters.clone())?;
            plan = plan.transform_up(inserted_as_the_table)?.data;
        }
        Ok(DataFrame::new(state, plan))
    }

    async fn resolved(
        &self,
        frame: DataFrame,
    ) -> Result<(SessionState, LogicalPlan, Option<SchemaRef>)> {
        let (state, plan) = frame.into_parts();
        let plan = match plan {
            LogicalPlan::Statement(Statement::Execute(_)) => {
                let frame = self.context.execute_logical_plan(plan).await?;
                frame.into_parts().1
            }
            plan => plan,
        };
        Ok(match plan {
            LogicalPlan::Ddl(DdlStatement::CreateMemoryTable(mut create)) => {
                create.input = Arc::new(state.optimize(&create.input)?);
                let plan = LogicalPlan::Ddl(DdlStatement::CreateMemoryTable(create));
                (state, plan, None)
            }
            LogicalPlan::Ddl(_) | LogicalPlan::Statement(_) => (state, plan, None),
            LogicalPlan::Dml(write) if matches!(write.op, WriteOp::Delete | WriteOp::Update) => {
                let plan = exact_write(&state, write)?;
                (state, plan, None)
            }
            LogicalPlan::Dml(_) | LogicalPlan::Copy(_) => {
                let plan = state.optimize(&plan)?;
                (state, plan, None)
            }
            LogicalPlan::Explain(_) | LogicalPlan::Analyze(_) => {
                check_explained(&plan)?;
                let schema = quail_schema(&plan);
                (state, plan, Some(schema))
            }
            plan => {
                let optimized = state.optimize(&plan)?;
                let fields: Vec<_> = (optimized.schema().fields().iter())
                    .zip(quail_column_names(&plan))
                    .map(|(field, name)| field.as_ref().clone().with_name(name))
                    .collect();
                (state, optimized, Some(Arc::new(Schema::new(fields))))
            }
        })
    }

    fn claimed(&self, frame: DataFrame) -> Result<LogicalPlan> {
        let optimized = frame.into_optimized_plan()?;
        quail_datafusion::claim_model_regions(optimized, &self.context.state())
    }

    async fn region_inputs(&self, regions: &[ModelRegion]) -> Result<Vec<Vec<RegionInput>>> {
        let mut found = Vec::new();
        for region in regions {
            let mut inputs = Vec::new();
            for (name, input) in region.input_names.iter().zip(&region.inputs) {
                let calls_model = input.exists(|node| {
                    Ok(matches!(node, LogicalPlan::Extension(extension)
                        if extension.node.as_any().downcast_ref::<ModelRegion>().is_some()))
                })?;
                if calls_model {
                    continue;
                }
                let frame = DataFrame::new(self.context.state(), input.clone());
                let schema = Arc::new(input.schema().as_arrow().clone());
                inputs.push((name.clone(), schema, frame.collect().await?));
            }
            found.push(inputs);
        }
        Ok(found)
    }

    async fn plans(&self, regions: &[ModelRegion]) -> Result<Vec<PlannedEntry>> {
        let computed = self.region_inputs(regions).await?;
        regions
            .iter()
            .zip(computed)
            .map(|(region, computed)| {
                let inputs: Vec<InputRows> = region
                    .input_names
                    .iter()
                    .zip(&region.inputs)
                    .map(|(name, input)| {
                        let batches = computed
                            .iter()
                            .find(|(found, _, _)| found == name)
                            .map(|(_, _, batches)| batches.clone())
                            .unwrap_or_else(|| {
                                vec![RecordBatch::new_empty(Arc::new(
                                    input.schema().as_arrow().clone(),
                                ))]
                            });
                        (name.clone(), batches)
                    })
                    .collect();
                self.runner.plan_only(region, &inputs)
            })
            .collect()
    }

    async fn explain_regions(&self, regions: &[ModelRegion], verbose: bool) -> Result<Vec<String>> {
        let read = |error: serde_json::Error| DataFusionError::External(Box::new(error));
        self.plans(regions)
            .await?
            .into_iter()
            .map(|(region, planned)| {
                let Some((planned, _)) = planned else {
                    return Ok(region);
                };
                let planned: serde_json::Value = serde_json::from_str(&planned).map_err(read)?;
                let request = self.runner.explain_request(&planned, verbose)?;
                let request = serde_json::from_value(request).map_err(read)?;
                quail_planner::plan::explain::explain_text(&request)
                    .map_err(DataFusionError::Execution)
            })
            .collect()
    }

    async fn explain(&self, frame: DataFrame, verbose: bool) -> Result<Vec<(String, String)>> {
        let (verbose, mut rows) = plan_rows(frame.clone(), verbose).await?;
        let regions = regions(&self.claimed(frame)?)?;
        let regions = self.explain_regions(&regions, verbose).await?;
        for (index, region) in regions.into_iter().enumerate() {
            rows.push((format!("model_region_{}", index + 1), region));
        }
        Ok(rows)
    }

    async fn analyzed_regions(
        &self,
        frame: DataFrame,
        verbose: bool,
    ) -> Result<Vec<(String, String)>> {
        let Some(mut measured) = self.runner.analyzed_regions(verbose)? else {
            return Ok(Vec::new());
        };
        let regions = regions(&self.claimed(frame)?)?;
        let ran = |region: &ModelRegion| {
            region
                .id
                .is_some_and(|id| measured.contains_key(&(id as u64)))
        };
        let estimates = match regions.iter().all(ran) {
            true => Vec::new(),
            false => self.explain_regions(&regions, verbose).await?,
        };
        let mut rows = Vec::new();
        for (index, region) in regions.iter().enumerate() {
            let text = match region.id.and_then(|id| measured.remove(&(id as u64))) {
                Some(text) => text,
                None => format!(
                    "not executed (estimated plan):\n{}",
                    estimates.get(index).cloned().unwrap_or_default()
                ),
            };
            rows.push((format!("model_region_{}", index + 1), text));
        }
        Ok(rows)
    }
}

async fn executed(frame: DataFrame) -> Result<(SchemaRef, Batches)> {
    let schema = quail_schema(frame.logical_plan());
    Ok((schema, frame.execute_stream().await?.boxed()))
}

async fn planned_stream(
    state: &SessionState,
    optimized: &LogicalPlan,
) -> Result<datafusion::execution::SendableRecordBatchStream> {
    let planner = state.query_planner();
    let physical = planner.create_physical_plan(optimized, state).await?;
    datafusion::physical_plan::execute_stream(physical, state.task_ctx())
}

fn texts(schema: &SchemaRef, rows: Vec<(String, String)>) -> Result<RecordBatch> {
    let (kinds, plans): (Vec<String>, Vec<String>) = rows.into_iter().unzip();
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(kinds)),
        Arc::new(StringArray::from(plans)),
    ];
    Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
}

fn stopped_query() -> DataFusionError {
    DataFusionError::Execution("the query was stopped".into())
}

fn check_explained(plan: &LogicalPlan) -> Result<()> {
    let applied = |node: &LogicalPlan| {
        Ok(matches!(node, LogicalPlan::Dml(write)
            if !matches!(write.op, WriteOp::Insert(_) | WriteOp::Ctas)))
    };
    match plan.exists(applied)? {
        true => plan_err!(
            "Quail explains no DELETE and no UPDATE: DataFusion changes the rows \
             when it plans the statement"
        ),
        false => Ok(()),
    }
}

fn exact_write(state: &SessionState, write: DmlStatement) -> Result<LogicalPlan> {
    let options = state.config_options();
    let analyzer = state.analyzer();
    let plan = analyzer.execute_and_check(LogicalPlan::Dml(write), options, |_, _| {})?;
    let simplify = Optimizer::with_rules(vec![Arc::new(SimplifyExpressions::new())]);
    let plan = simplify.optimize(plan, state, |_, _| {})?;
    let LogicalPlan::Dml(write) = &plan else {
        return datafusion::common::internal_err!("the analyzer changed a write into {plan}");
    };
    let mut scalar = true;
    let mut node = write.input.as_ref();
    let target = loop {
        node.apply_subqueries(|_| {
            scalar = false;
            Ok(TreeNodeRecursion::Stop)
        })?;
        node.apply_expressions(|expr| {
            scalar &= !expr.exists(|expr| Ok(quail_datafusion::is_ai_call(expr)))?;
            Ok(TreeNodeRecursion::Continue)
        })?;
        node = match node {
            LogicalPlan::Projection(set) if std::ptr::eq(node, write.input.as_ref()) => &set.input,
            LogicalPlan::Filter(filter) => &filter.input,
            LogicalPlan::SubqueryAlias(alias) => &alias.input,
            LogicalPlan::TableScan(scan) => break scan.table_name.resolved_eq(&write.table_name),
            _ => break false,
        };
    };
    match scalar && target {
        true => Ok(plan),
        false => plan_err!(
            "the WHERE of a DELETE or an UPDATE tests the columns of {} alone: \
             Quail runs none with a subquery, another table, or an AI function",
            write.table_name
        ),
    }
}

async fn plan_rows(frame: DataFrame, verbose: bool) -> Result<(bool, Vec<(String, String)>)> {
    check_explained(frame.logical_plan())?;
    let (verbose, frame) = match frame.logical_plan() {
        LogicalPlan::Explain(explain) => (explain.verbose, frame),
        _ => (verbose, frame.explain(verbose, false)?),
    };
    let mut rows = Vec::new();
    for batch in &frame.collect().await? {
        let texts = |column: usize| cast(batch.column(column), &DataType::Utf8);
        let (kinds, plans) = (texts(0)?, texts(1)?);
        for (kind, plan) in kinds
            .as_string::<i32>()
            .iter()
            .zip(plans.as_string::<i32>())
        {
            let (kind, plan) = (kind.unwrap_or_default(), plan.unwrap_or_default());
            rows.push((kind.to_string(), plan.trim_end().to_string()));
        }
    }
    Ok((verbose, rows))
}

async fn appended(
    context: &SessionContext,
    table: &TableReference,
    (schema, batches): &shared::Table,
) -> Result<LogicalPlan> {
    let target = context.table_provider(table.clone()).await?;
    if target.table_type() == TableType::View {
        return plan_err!("{table} is a view, and a view takes no rows");
    }
    let held = target.schema();
    let castable = schema.fields().len() == held.fields().len()
        && (schema.fields().iter().zip(held.fields())).all(|(sent, held)| {
            sent.name() == held.name() && can_cast_types(sent.data_type(), held.data_type())
        });
    if !castable {
        return plan_err!("the rows differ from the columns of the table {table}");
    }
    let rows = MemTable::try_new(Arc::clone(schema), vec![batches.clone()])?;
    let rows = LogicalPlanBuilder::scan("rows", provider_as_source(Arc::new(rows)), None)?;
    let target = provider_as_source(target);
    let insert =
        LogicalPlanBuilder::insert_into(rows.build()?, table.clone(), target, InsertOp::Append)?;
    Ok(inserted_as_the_table(insert.build()?)?.data)
}

fn parsed(
    context: &SessionContext,
    query: &str,
    dialect: Option<&str>,
) -> Result<(SessionState, datafusion::sql::parser::Statement)> {
    use datafusion::config::Dialect;

    let mut state = context.state();
    if let Some(name) = dialect {
        let dialect: Dialect = match name {
            "bq" => Dialect::BigQuery,
            name => name.parse()?,
        };
        let options = state.config_mut().options_mut();
        options.sql_parser.dialect = dialect;
        if matches!(dialect, Dialect::BigQuery) {
            options.sql_parser.default_null_ordering = "nulls_min".to_string();
        }
    }
    let dialect = state.config().options().sql_parser.dialect;
    if let Some(tokens) = datafusion::sql::sqlparser::dialect::dialect_from_str(dialect) {
        depth::check_subscripts(query, tokens.as_ref())?;
    }
    let parse = |dialect: &Dialect| state.sql_to_statement(query, dialect);
    let statement = depth::with_stack(query, || {
        let statement = match parse(&dialect) {
            Err(original) if matches!(dialect, Dialect::Snowflake) => {
                parse(&Dialect::Generic).map_err(|_| original)
            }
            parsed => parsed,
        };
        if let Ok(statement) = &statement {
            depth::check_statement(statement)?;
        }
        statement
    });
    let statement = statement.map_err(|error| match error {
        DataFusionError::NotImplemented(_) => {
            datafusion::common::plan_datafusion_err!("Quail runs one statement in a query")
        }
        error => error,
    })?;
    Ok((state, statement))
}

fn position(parameter: &str) -> Result<usize> {
    let position = parameter
        .strip_prefix('$')
        .and_then(|name| name.parse().ok());
    position.filter(|position| *position > 0).ok_or_else(|| {
        datafusion::common::plan_datafusion_err!(
            "the parameter {parameter} has a name; number a parameter, as in $1"
        )
    })
}

fn num_parameters<'a>(names: impl Iterator<Item = &'a String>) -> Result<usize> {
    let positions = names
        .map(|name| position(name))
        .collect::<Result<Vec<_>>>()?;
    Ok(positions.into_iter().max().unwrap_or(0))
}

fn inserted_as_the_table(plan: LogicalPlan) -> Result<Transformed<LogicalPlan>> {
    let LogicalPlan::Dml(mut insert) = plan else {
        return Ok(Transformed::no(plan));
    };
    let (rows, table) = (insert.input.schema(), insert.target.schema());
    let kinds = |fields: &datafusion::arrow::datatypes::Fields| -> Vec<DataType> {
        fields
            .iter()
            .map(|field| field.data_type().clone())
            .collect()
    };
    if kinds(rows.fields()) == kinds(table.fields()) || rows.fields().len() != table.fields().len()
    {
        return Ok(Transformed::no(LogicalPlan::Dml(insert)));
    }
    let columns: Vec<Expr> = (rows.iter().zip(table.fields()))
        .map(|((qualifier, field), wanted)| {
            let column = Expr::Column(datafusion::common::Column::from((qualifier, field)));
            datafusion::logical_expr::cast(column, wanted.data_type().clone()).alias(field.name())
        })
        .collect();
    let rows = Arc::unwrap_or_clone(insert.input);
    insert.input = Arc::new(LogicalPlanBuilder::from(rows).project(columns)?.build()?);
    Ok(Transformed::yes(LogicalPlan::Dml(insert)))
}
