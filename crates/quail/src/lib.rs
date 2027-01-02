#[cfg(test)]
use quail_dylib as _;

mod attach;
mod executor;
pub mod finished;
mod images;
mod media;
pub mod planning;
pub mod region_run;
pub mod report;
pub mod request;
pub mod results;
pub mod shared;
pub mod stages;
mod temporary;
pub mod workers;

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, AsArray, RecordBatch, StringArray};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::catalog::TableProvider;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{
    Constraint, Constraints, DataFusionError, ResolvedTableReference, Result, ScalarValue,
    TableReference,
};
use datafusion::execution::{SessionState, SessionStateBuilder};
use datafusion::logical_expr::{Expr, LogicalPlan, LogicalPlanBuilder, Statement, TableType};
use datafusion::prelude::SessionContext;
use futures::StreamExt;
use quail_datafusion::{
    IdentifiedTable, InputRows, ModelRegion, RegionRunner, SharedInput, quail_schema,
};
use tokio::runtime::Runtime;
use tokio::sync::mpsc::unbounded_channel;

use crate::attach::Attach;
use crate::executor::RegionCall;
use crate::temporary::TemporaryTables;

pub fn runtime() -> std::io::Result<Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(quail_datafusion::PLANNING_STACK_BYTES)
        .build()
}
pub use quail_datafusion as extension;
pub use quail_planner as planner;

pub use crate::attach::{Attached, OpenDatabase, Options, attach_database, open_databases_with};
pub use crate::images::{ImageSizing, image_size};
pub use crate::media::{AudioSizing, audio_tokens};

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
    runtime: Option<Arc<Runtime>>,
    runner: Arc<Executor>,
    replacing: Arc<tokio::sync::RwLock<()>>,
    temporary: Option<TemporaryTables>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session").finish_non_exhaustive()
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

fn check_name(name: &TableReference) -> Result<()> {
    let separator = quail_planner::operators::INPUT_SEPARATOR;
    if name.table().contains(separator) {
        return datafusion::common::plan_err!(
            "table name {:?} has {separator:?}, which Quail keeps for the \
             inputs of model regions",
            name.table()
        );
    }
    Ok(())
}

pub fn register_scanned_table(
    context: &SessionContext,
    name: impl Into<TableReference>,
    table: Arc<dyn TableProvider>,
    id_column: Option<&str>,
    identity: &str,
) -> Result<()> {
    let table = scanned_table(context, table, id_column, identity);
    register_table(context, name, table)
}

fn scanned_table(
    context: &SessionContext,
    table: Arc<dyn TableProvider>,
    id_column: Option<&str>,
    identity: &str,
) -> Arc<dyn TableProvider> {
    let schema = table.schema();
    let keys: Vec<usize> = id_column
        .and_then(|column| schema.index_of(column).ok())
        .into_iter()
        .collect();
    let constraints = if keys.is_empty() {
        Constraints::default()
    } else {
        Constraints::new_unverified(vec![Constraint::PrimaryKey(keys)])
    };
    let state = context.state();
    let state = SessionStateBuilder::new()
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
        Ok(Self {
            context,
            base: None,
            runtime: Some(Arc::new(runtime()?)),
            runner: executor,
            replacing: Arc::default(),
            temporary: None,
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
            runtime: Some(Arc::new(runtime()?)),
            runner: executor,
            replacing: Arc::default(),
            temporary: None,
        })
    }

    pub fn new_session(&self) -> Self {
        let temporary = TemporaryTables::default();
        let state = self.context.state();
        let catalogs = temporary.over(Arc::clone(state.catalog_list()));
        let state = SessionStateBuilder::new_from_existing(state)
            .with_catalog_list(catalogs)
            .build();
        Self {
            context: SessionContext::new_with_state(state),
            base: self.base.clone(),
            runtime: self.runtime.clone(),
            runner: Arc::clone(&self.runner),
            replacing: Arc::clone(&self.replacing),
            temporary: Some(temporary),
        }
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

    pub fn register_table(&self, name: &str, table: Arc<dyn TableProvider>) -> Result<()> {
        register_table(&self.context, name, table)
    }

    pub fn open_databases_with(&self, open: OpenDatabase) {
        open_databases_with(&self.context, open);
    }

    pub fn attaches(&self, query: &str) -> bool {
        matches!(Attach::parsed(query), Ok(Some(_)))
    }

    pub fn scanned_table(
        &self,
        table: Arc<dyn TableProvider>,
        id_column: &str,
        identity: &str,
    ) -> Arc<dyn TableProvider> {
        scanned_table(&self.context, table, Some(id_column), identity)
    }

    pub fn replace_table(
        &self,
        name: impl Into<TableReference>,
        table: Arc<dyn TableProvider>,
    ) -> Result<()> {
        let name = name.into();
        let _replacing = self.runtime().block_on(self.replacing.write());
        let previous = self.context.deregister_table(name.clone())?;
        let registered = register_table(&self.context, name.clone(), table);
        if let (Err(_), Some(previous)) = (&registered, previous) {
            self.context.register_table(name, previous)?;
        }
        registered
    }

    fn temporary_tables(&self) -> Result<&TemporaryTables> {
        (self.temporary.as_ref()).ok_or_else(|| {
            datafusion::common::plan_datafusion_err!(
                "the session that every client shares keeps no temporary table"
            )
        })
    }

    pub fn temporary_table(&self, name: &TableReference) -> Result<Option<Arc<dyn TableProvider>>> {
        let temporary = self.temporary_tables()?;
        let name = self.resolved(name);
        self.runtime().block_on(temporary.table(&name))
    }

    pub fn replace_temporary_table(
        &self,
        name: &TableReference,
        table: Arc<dyn TableProvider>,
    ) -> Result<()> {
        check_name(name)?;
        let temporary = self.temporary_tables()?;
        let _replacing = self.runtime().block_on(self.replacing.write());
        temporary.replace(&self.resolved(name), table)
    }

    fn resolved(&self, name: &TableReference) -> ResolvedTableReference {
        let state = self.context.state();
        let defaults = &state.config_options().catalog;
        (name.clone()).resolve(&defaults.default_catalog, &defaults.default_schema)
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
        match self.explained(query, dialect, parameters)? {
            Some(explained) => Ok(explained),
            None => self.collected(query, dialect, parameters),
        }
    }

    fn collected(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
    ) -> Result<(SchemaRef, Vec<RecordBatch>)> {
        let (sender, received) = std::sync::mpsc::channel();
        self.query_run(parameters).run(
            query.to_string(),
            dialect.map(str::to_string),
            Output::Collect(sender),
        )?;
        let mut schema = None;
        let mut batches = Vec::new();
        for streamed in received {
            match streamed {
                Streamed::Schema(found) => schema = Some(found),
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
        if let Some((schema, batches)) = self.explained(query, dialect, parameters)? {
            let (sender, received) = tokio::sync::mpsc::channel(batches.len() + 1);
            for batch in batches {
                let _ = sender.try_send(Streamed::Batch(batch));
            }
            let _ = sender.try_send(Streamed::Done);
            return Ok(RowStream {
                schema,
                received,
                ended: false,
            });
        }
        let (sender, mut received) = tokio::sync::mpsc::channel(1);
        let run = self.query_run(parameters);
        let (query, dialect) = (query.to_string(), dialect.map(str::to_string));
        std::thread::Builder::new()
            .name("quail-query".into())
            .stack_size(quail_datafusion::PLANNING_STACK_BYTES)
            .spawn(move || {
                if let Err(error) = run.run(query, dialect, Output::Stream(sender.clone())) {
                    let _ = sender.blocking_send(Streamed::Failed(error));
                }
            })?;
        match received.blocking_recv() {
            Some(Streamed::Schema(schema)) => Ok(RowStream {
                schema,
                received,
                ended: false,
            }),
            Some(Streamed::Failed(error)) => Err(error),
            _ => Err(DataFusionError::Execution(
                "the query ended before its schema".into(),
            )),
        }
    }

    fn query_run(&self, parameters: &[ScalarValue]) -> QueryRun {
        QueryRun {
            context: self.context.clone(),
            base: self.base.clone(),
            runtime: self.runtime().handle().clone(),
            runner: Arc::clone(&self.runner),
            replacing: Arc::clone(&self.replacing),
            temporary: self.temporary.clone(),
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
            let _replacing = self.replacing.read().await;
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
        let resolved = self.resolved(table);
        let schema = (self.context.catalog(&resolved.catalog))
            .and_then(|catalog| catalog.schema(&resolved.schema));
        let Some(schema) = schema else {
            return Ok(None);
        };
        self.runtime().block_on(async {
            let _replacing = self.replacing.read().await;
            schema.table(&resolved.table).await
        })
    }

    pub fn number_parameters(&self, query: &str, dialect: Option<&str>) -> Result<String> {
        use datafusion::sql::sqlparser::{dialect, tokenizer};

        if !query.contains('?') {
            return Ok(query.to_string());
        }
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

    pub fn describe(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
    ) -> Result<(Vec<Option<DataType>>, Option<SchemaRef>)> {
        self.runtime().block_on(async {
            let frame = self.frame(query, dialect, parameters).await?;
            let frame = match frame.logical_plan() {
                LogicalPlan::Statement(Statement::Execute(_)) => {
                    let plan = frame.into_parts().1;
                    self.context.execute_logical_plan(plan).await?
                }
                _ => frame,
            };
            let plan = frame.logical_plan();
            let types = match plan {
                LogicalPlan::Statement(Statement::Prepare(_)) => Default::default(),
                _ => plan.get_parameter_types()?,
            };
            let mut kinds = vec![None; num_parameters(types.keys())?];
            for (name, kind) in types {
                kinds[position(&name)? - 1] = kind;
            }
            let rows = match plan {
                LogicalPlan::Ddl(_)
                | LogicalPlan::Dml(_)
                | LogicalPlan::Copy(_)
                | LogicalPlan::Statement(_) => None,
                _ => Some(row_schema(&frame, query)?),
            };
            Ok((kinds, rows))
        })
    }

    pub fn explain(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
        verbose: bool,
    ) -> Result<Vec<(String, String)>> {
        let (verbose, mut rows) = self.plan_rows(query, dialect, parameters, verbose)?;
        let regions = self.explain_regions(query, dialect, parameters, verbose)?;
        for (index, region) in regions.into_iter().enumerate() {
            rows.push((format!("model_region_{}", index + 1), region));
        }
        Ok(rows)
    }

    pub fn explain_plan(
        &self,
        query: &str,
        dialect: Option<&str>,
        verbose: bool,
    ) -> Result<Vec<(String, String)>> {
        Ok(self.plan_rows(query, dialect, &[], verbose)?.1)
    }

    fn plan_rows(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
        verbose: bool,
    ) -> Result<(bool, Vec<(String, String)>)> {
        let (verbose, batches) = self.runtime().block_on(async {
            let frame = self.frame(query, dialect, parameters).await?;
            let (verbose, frame) = match frame.logical_plan() {
                LogicalPlan::Explain(explain) => (explain.verbose, frame),
                _ => (verbose, frame.explain(verbose, false)?),
            };
            Ok::<_, DataFusionError>((verbose, frame.collect().await?))
        })?;
        let mut rows = Vec::new();
        for batch in &batches {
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

    pub fn explain_statement(
        &self,
        query: &str,
        dialect: Option<&str>,
    ) -> Result<Option<(bool, bool)>> {
        explain_statement(self.context.state(), query, dialect)
    }

    fn explained(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
    ) -> Result<Option<(SchemaRef, Vec<RecordBatch>)>> {
        let Some((analyze, verbose)) = self.explain_statement(query, dialect)? else {
            return Ok(None);
        };
        let (schema, mut batches, rows) = if analyze {
            self.runner.discard_regions();
            let (schema, batches) = self.collected(query, dialect, parameters)?;
            let rows = self.analyzed_regions(query, dialect, parameters, verbose)?;
            (schema, batches, rows)
        } else {
            let schema = Arc::new(Schema::new(vec![
                Field::new("plan_type", DataType::Utf8, false),
                Field::new("plan", DataType::Utf8, false),
            ]));
            let rows = self.explain(query, dialect, parameters, false)?;
            (schema, Vec::new(), rows)
        };
        let (kinds, plans): (Vec<String>, Vec<String>) = rows.into_iter().unzip();
        let columns: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(kinds)),
            Arc::new(StringArray::from(plans)),
        ];
        batches.push(RecordBatch::try_new(Arc::clone(&schema), columns)?);
        Ok(Some((schema, batches)))
    }

    fn analyzed_regions(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
        verbose: bool,
    ) -> Result<Vec<(String, String)>> {
        let Some(mut measured) = self.runner.analyzed_regions(verbose)? else {
            return Ok(Vec::new());
        };
        let regions = self.regions(query, dialect, parameters)?;
        let ran = |region: &ModelRegion| {
            region
                .id
                .is_some_and(|id| measured.contains_key(&(id as u64)))
        };
        let estimates = match regions.iter().all(ran) {
            true => Vec::new(),
            false => self.explain_regions(query, dialect, parameters, verbose)?,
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

    pub fn optimized_plan(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
    ) -> Result<LogicalPlan> {
        let optimized = self.runtime().block_on(async {
            (self.frame(query, dialect, parameters).await?).into_optimized_plan()
        })?;
        quail_datafusion::claim_model_regions(optimized, &self.context.state())
    }

    pub fn regions(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
    ) -> Result<Vec<ModelRegion>> {
        Self::regions_in(&self.optimized_plan(query, dialect, parameters)?)
    }

    pub fn regions_in(plan: &LogicalPlan) -> Result<Vec<ModelRegion>> {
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
        self.inputs_for_regions(&self.regions(query, dialect, parameters)?)
    }

    fn inputs_for_regions(&self, regions: &[ModelRegion]) -> Result<Vec<Vec<RegionInput>>> {
        self.runtime().block_on(async {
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
                    let frame =
                        datafusion::dataframe::DataFrame::new(self.context.state(), input.clone());
                    let schema = Arc::new(input.schema().as_arrow().clone());
                    inputs.push((name.clone(), schema, frame.collect().await?));
                }
                found.push(inputs);
            }
            Ok(found)
        })
    }
}

impl Session {
    fn explain_regions(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
        verbose: bool,
    ) -> Result<Vec<String>> {
        let read = |error: serde_json::Error| DataFusionError::External(Box::new(error));
        self.plan_regions(query, dialect, parameters, planning::PlanMode::Explain)?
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
        self.plan_regions(query, dialect, parameters, planning::PlanMode::Execute)
    }

    fn plan_regions(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
        mode: planning::PlanMode,
    ) -> Result<Vec<PlannedEntry>> {
        let regions = self.regions(query, dialect, parameters)?;
        let computed = self.inputs_for_regions(&regions)?;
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
                self.runner.plan_only(region, &inputs, mode)
            })
            .collect()
    }
}

impl Session {
    fn runtime(&self) -> &Runtime {
        self.runtime
            .as_ref()
            .expect("a session's runtime until it drops")
    }

    async fn frame(
        &self,
        query: &str,
        dialect: Option<&str>,
        parameters: &[ScalarValue],
    ) -> Result<datafusion::dataframe::DataFrame> {
        frame(&self.context, &self.replacing, query, dialect, parameters).await
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take().and_then(Arc::into_inner) {
            runtime.shutdown_background();
        }
    }
}

enum Streamed {
    Schema(SchemaRef),
    Batch(RecordBatch),
    Failed(DataFusionError),
    Done,
}

#[derive(Clone)]
enum Output {
    Collect(std::sync::mpsc::Sender<Streamed>),
    Stream(tokio::sync::mpsc::Sender<Streamed>),
}

impl Output {
    async fn send(&self, message: Streamed) -> bool {
        match self {
            Self::Collect(sender) => sender.send(message).is_ok(),
            Self::Stream(sender) => sender.send(message).await.is_ok(),
        }
    }
}

pub struct RowStream {
    schema: SchemaRef,
    received: tokio::sync::mpsc::Receiver<Streamed>,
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
}

impl Iterator for RowStream {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.ended {
            return None;
        }
        let found = match self.received.blocking_recv() {
            Some(Streamed::Batch(batch)) => return Some(Ok(batch)),
            Some(Streamed::Failed(error)) => Some(Err(error)),
            Some(Streamed::Done) => None,
            Some(Streamed::Schema(_)) => Some(Err(DataFusionError::Internal(
                "a query sent its schema twice".into(),
            ))),
            None => Some(Err(DataFusionError::Execution(
                "the query stopped before its end".into(),
            ))),
        };
        self.ended = true;
        found
    }
}

struct QueryRun {
    context: SessionContext,
    base: Option<SessionContext>,
    runtime: tokio::runtime::Handle,
    runner: Arc<Executor>,
    replacing: Arc<tokio::sync::RwLock<()>>,
    temporary: Option<TemporaryTables>,
    parameters: Vec<ScalarValue>,
}

impl QueryRun {
    fn run(self, query: String, dialect: Option<String>, sent: Output) -> Result<()> {
        let Self {
            context,
            base,
            runtime,
            runner,
            replacing,
            temporary,
            parameters,
        } = self;
        if let Some(attach) = Attach::parsed(&query)? {
            let schema = attach.run(&context)?;
            runtime.block_on(sent.send(Streamed::Schema(schema)));
            runtime.block_on(sent.send(Streamed::Done));
            return Ok(());
        }
        let (sender, mut calls) = unbounded_channel::<RegionCall>();
        let _caller = runner.enter(sender)?;
        let mut stopped = runner.stopped();
        let mut failed = None;
        let out = sent.clone();
        runtime.block_on(async {
            let query = runtime.spawn(async move {
                let frame = frame(
                    &context,
                    &replacing,
                    &query,
                    dialect.as_deref(),
                    &parameters,
                )
                .await?;
                let (state, plan) = frame.into_parts();
                let frame = match plan {
                    LogicalPlan::Statement(statement) => {
                        if let Some(base) = &base
                            && matches!(
                                statement,
                                Statement::SetVariable(_) | Statement::ResetVariable(_)
                            )
                        {
                            base.execute_logical_plan(LogicalPlan::Statement(statement.clone()))
                                .await?;
                        }
                        context
                            .execute_logical_plan(LogicalPlan::Statement(statement))
                            .await?
                    }
                    LogicalPlan::Ddl(ddl) => {
                        temporary::execute(state, ddl, temporary, &replacing).await?
                    }
                    _ => datafusion::dataframe::DataFrame::new(state, plan),
                };
                let schema = row_schema(&frame, &query)?;
                let mut batches = frame.execute_stream().await?;
                if !out.send(Streamed::Schema(Arc::clone(&schema))).await {
                    return Ok(());
                }
                while let Some(batch) = batches.next().await {
                    let batch =
                        RecordBatch::try_new(Arc::clone(&schema), batch?.columns().to_vec())?;
                    if !out.send(Streamed::Batch(batch)).await {
                        return Ok(());
                    }
                }
                Ok::<_, DataFusionError>(())
            });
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
                        let _ = (&mut query).await;
                        break Err(DataFusionError::Execution("the query was stopped".into()));
                    }
                }
            }
        })?;
        runtime.block_on(sent.send(Streamed::Done));
        Ok(())
    }
}

fn row_schema(frame: &datafusion::dataframe::DataFrame, query: &str) -> Result<SchemaRef> {
    let (state, plan) = frame.clone().into_parts();
    let dialect = state.config().options().sql_parser.dialect;
    let named = quail_schema(&plan, query, dialect);
    if !plan.get_parameter_names()?.is_empty() {
        return Ok(named);
    }
    let options = state.config_options();
    let analyzed = state
        .analyzer()
        .execute_and_check(plan, options, |_, _| {})?;
    let fields = named.fields().iter().zip(analyzed.schema().fields());
    let fields = fields.map(|(field, analyzed)| {
        let kind = analyzed.data_type().clone();
        field.as_ref().clone().with_data_type(kind)
    });
    Ok(Arc::new(Schema::new(fields.collect::<Vec<_>>())))
}

pub fn explain_statement(
    state: SessionState,
    query: &str,
    dialect: Option<&str>,
) -> Result<Option<(bool, bool)>> {
    let (_, statement) = parsed(state, query, dialect)?;
    Ok(match statement {
        datafusion::sql::parser::Statement::Explain(explain) => {
            Some((explain.options.analyze, explain.options.verbose))
        }
        _ => None,
    })
}

fn parsed(
    mut state: SessionState,
    query: &str,
    dialect: Option<&str>,
) -> Result<(SessionState, datafusion::sql::parser::Statement)> {
    if let Some(name) = dialect {
        let dialect: datafusion::config::Dialect = match name {
            "bq" => datafusion::config::Dialect::BigQuery,
            name => name.parse()?,
        };
        let options = state.config_mut().options_mut();
        options.sql_parser.dialect = dialect;
        if matches!(dialect, datafusion::config::Dialect::BigQuery) {
            options.sql_parser.default_null_ordering = "nulls_min".to_string();
        }
    }
    let dialect = state.config().options().sql_parser.dialect;
    if let Some(attach) = Attach::parsed(query)? {
        let statement = state.sql_to_statement(&attach.planned_as(), &dialect)?;
        return Ok((state, statement));
    }
    let statement = match state.sql_to_statement(query, &dialect) {
        Err(original) if matches!(dialect, datafusion::config::Dialect::Snowflake) => state
            .sql_to_statement(query, &datafusion::config::Dialect::Generic)
            .map_err(|_| original),
        parsed => parsed,
    };
    let statement = statement.map_err(|error| match error {
        DataFusionError::NotImplemented(_) => {
            datafusion::common::plan_datafusion_err!("Quail runs one statement in a query")
        }
        DataFusionError::SQL(sql_error, _) if has_quoted_version_as_of(query) => {
            datafusion::common::plan_datafusion_err!(
                "VERSION AS OF accepts an integer snapshot id; named tags and branches are not \
                 supported yet ({sql_error})"
            )
        }
        error => error,
    })?;
    Ok((state, statement))
}

fn has_quoted_version_as_of(query: &str) -> bool {
    let words: Vec<&str> = query.split_whitespace().collect();
    words.windows(4).any(|window| {
        window[0].eq_ignore_ascii_case("version")
            && window[1].eq_ignore_ascii_case("as")
            && window[2].eq_ignore_ascii_case("of")
            && window[3].starts_with('\'')
    })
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
    let mut count = 0;
    let mut last = 0;
    for name in names {
        let index = position(name)?;
        if index > 65_535 || name != &format!("${index}") {
            return datafusion::common::plan_err!("number parameters from $1 through $65535");
        }
        count += 1;
        last = last.max(index);
    }
    if last != count {
        return datafusion::common::plan_err!("number parameters consecutively from $1");
    }
    Ok(count)
}

tokio::task_local! {
    static PLANNING_QUERY: ();
}

pub fn planning_query() -> bool {
    PLANNING_QUERY.try_with(|_| ()).is_ok()
}

async fn frame(
    context: &SessionContext,
    replacing: &tokio::sync::RwLock<()>,
    query: &str,
    dialect: Option<&str>,
    parameters: &[ScalarValue],
) -> Result<datafusion::dataframe::DataFrame> {
    let (state, statement) = parsed(context.state(), query, dialect)?;
    let mut plan = {
        let _replacing = replacing.read().await;
        let query = matches!(&statement, datafusion::sql::parser::Statement::Statement(sql)
            if matches!(sql.as_ref(), datafusion::sql::sqlparser::ast::Statement::Query(_)));
        let plan = state.statement_to_plan(statement);
        if query {
            PLANNING_QUERY.scope((), plan).await?
        } else {
            plan.await?
        }
    };
    if !parameters.is_empty() {
        let wanted = num_parameters(plan.get_parameter_names()?.iter())?;
        if wanted != parameters.len() {
            return datafusion::common::plan_err!(
                "the statement takes {wanted} parameters, and {} are bound",
                parameters.len()
            );
        }
        plan = plan.with_param_values(parameters.to_vec())?;
        plan = plan.transform_up(inserted_as_the_table)?.data;
    }
    Ok(datafusion::dataframe::DataFrame::new(state, plan))
}

fn inserted_as_the_table(plan: LogicalPlan) -> Result<Transformed<LogicalPlan>> {
    let LogicalPlan::Dml(mut insert) = plan else {
        return Ok(Transformed::no(plan));
    };
    if !matches!(insert.op, datafusion::logical_expr::WriteOp::Insert(_)) {
        return Ok(Transformed::no(LogicalPlan::Dml(insert)));
    }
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
