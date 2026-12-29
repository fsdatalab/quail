use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Int32Array, ListBuilder, RecordBatch, StringArray,
    StringBuilder, UInt32Array, new_null_array,
};
use datafusion::arrow::compute::{TakeOptions, cast, concat_batches, take};
use datafusion::arrow::datatypes::{DataType, Field, SchemaRef};
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::catalog::TableProvider;
use datafusion::common::{DataFusionError, Result};
use datafusion::datasource::source_as_provider;
use datafusion::logical_expr::{Expr, LogicalPlan};
use quail_datafusion::derive::expressions::PhysicalValue;
use quail_datafusion::{
    IdentifiedTable, InputStream, ModelRegion, RegionBatches, RegionHint, RegionRunner,
    SharedInput, collect_inputs, derive, quail_column_names,
};
use quail_planner::constants::NULL_DOCUMENT;
use quail_planner::error::CompileError;
use quail_planner::expressions::{
    argument_alias, asked_call, call_aliases, column_name, column_references,
};
use quail_planner::inputs::{Documents, PrefixIndex, TokenStore};
use quail_planner::operators::{Operators, ScanColumn, SemanticColumn};
use quail_planner::physical::{FilterPredicate, Prompt, ValueExpression};
use quail_planner::plan::results::{region_columns, region_structs, source_columns};
use quail_planner::pricing::sol::{
    AliasData, AllowedPairs, Assignment, EstimateInputs, JoinPairs, Oracles, RegionOutcome,
};
use quail_planner::prompts::Turn;
use serde::Deserialize;
use serde_json::Value;

use crate::executor::{ScannedTable, conform, in_source_order, planning_tables};
use crate::finished::packed_batch;
use crate::planning::{Planner, ScanInputs, TableRows};

#[derive(Debug, Clone, Deserialize)]
pub struct EstimateOptions {
    pub model: Value,
    pub device: Value,
    pub chunk_tokens: i64,
    pub credit_shared: bool,
    pub order: Option<String>,
}

pub type AnswerCallback =
    Arc<dyn Fn(&Prompt, &Assignment) -> std::result::Result<Value, CompileError> + Send + Sync>;
pub type LabelCallback =
    Arc<dyn Fn(&Prompt, &Assignment) -> std::result::Result<String, CompileError> + Send + Sync>;

#[derive(Clone)]
pub struct EstimateOracles {
    pub answer: AnswerCallback,
    pub label: Option<LabelCallback>,
}

#[derive(Debug)]
pub enum EstimateError {
    Compile(CompileError),
    DataFusion(DataFusionError),
}

impl From<DataFusionError> for EstimateError {
    fn from(error: DataFusionError) -> Self {
        Self::DataFusion(error)
    }
}

pub fn accepted_answers(
    condition: &ValueExpression,
    values: &[Value],
) -> std::result::Result<Vec<bool>, CompileError> {
    let built = PhysicalValue::new(condition)?;
    let [column] = built.columns()[..] else {
        return Err(CompileError::new("an answer test reads one column"));
    };
    let texts = values
        .iter()
        .map(|value| match value {
            Value::Null => Ok(None),
            Value::String(text) => Ok(Some(text.as_str())),
            other => Err(CompileError::new(format!(
                "an answer test reads text, not {other}"
            ))),
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let answers: ArrayRef = Arc::new(StringArray::from(texts));
    let batch = RecordBatch::try_from_iter([(column.name(false), answers)])
        .map_err(|error| CompileError::new(error.to_string()))?;
    let mask = built.evaluate(&batch, false)?;
    let mask = mask
        .as_boolean_opt()
        .ok_or_else(|| CompileError::new("an answer test gives a boolean per answer"))?;
    Ok((0..mask.len())
        .map(|index| mask.is_valid(index) && mask.value(index))
        .collect())
}

pub(crate) struct SolRunner {
    prompting: (Turn, String),
    planner: Arc<Planner>,
    options: EstimateOptions,
    oracles: EstimateOracles,
    run_lock: Mutex<()>,
    estimates: Mutex<Vec<(Option<usize>, usize, Value)>>,
    failure: Mutex<Option<CompileError>>,
}

impl SolRunner {
    pub(crate) fn new(
        prompting: (Turn, String),
        planner: Arc<Planner>,
        options: EstimateOptions,
        oracles: EstimateOracles,
    ) -> Self {
        Self {
            prompting,
            planner,
            options,
            oracles,
            run_lock: Mutex::new(()),
            estimates: Mutex::new(Vec::new()),
            failure: Mutex::new(None),
        }
    }

    pub(crate) fn finish(
        &self,
        ran: Result<Vec<RecordBatch>>,
    ) -> std::result::Result<Vec<Value>, EstimateError> {
        if let Some(error) = self.failure.lock().expect("the failure lock").take() {
            return Err(EstimateError::Compile(error));
        }
        ran?;
        let mut estimates =
            std::mem::take(&mut *self.estimates.lock().expect("the estimates lock"));
        estimates.sort_by_key(|(id, order, _)| (id.unwrap_or(usize::MAX), *order));
        Ok(estimates
            .into_iter()
            .map(|(_, _, estimate)| estimate)
            .collect())
    }
}

impl std::fmt::Debug for SolRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SolRunner").finish_non_exhaustive()
    }
}

impl SolRunner {
    fn fail(&self, error: CompileError) -> DataFusionError {
        let mut slot = self.failure.lock().expect("the failure lock");
        if slot.is_none() {
            *slot = Some(error.clone());
        }
        quail_datafusion::external(error)
    }

    fn run_region(
        &self,
        region: &ModelRegion,
        inputs: Vec<InputStream>,
        fetch: Option<usize>,
    ) -> Result<RecordBatch> {
        let (mut operators, _) =
            derive::derive_region(region, &self.prompting.0, &self.prompting.1)
                .map_err(quail_datafusion::external)?;
        if let Some(limit) = fetch {
            operators = operators.limited(limit as i64);
        }
        let collected = collect_inputs(inputs)?;
        let sorted: Vec<_> = collected
            .iter()
            .zip(&region.inputs)
            .map(|((name, batches), input)| Ok((name.clone(), in_source_order(input, batches)?)))
            .collect::<Result<Vec<_>>>()?;
        let source_rows = region_source_rows(region, &sorted, &operators)?;
        let tables = planning_tables(region, &sorted, &operators)?;
        let scans = self
            .planner
            .scan_inputs(&operators, &tables, &self.options.model);
        let (scans, estimate_inputs) = match scans {
            Ok(scans) => match build_estimate_inputs(&operators, &scans, &self.options) {
                Ok(inputs) => (scans, inputs),
                Err(_) => (Vec::new(), empty_inputs(&self.options)),
            },
            Err(_) => (Vec::new(), empty_inputs(&self.options)),
        };
        let stores: BTreeMap<String, Arc<TokenStore>> = scans
            .iter()
            .map(|scan| (scan.alias.clone(), Arc::clone(&scan.tokens)))
            .collect();
        let remap = |assignment: &Assignment| -> Vec<(String, i64)> {
            assignment
                .iter()
                .map(|(alias, row)| {
                    let mapped = source_rows
                        .get(alias)
                        .and_then(|rows| rows.get(*row as usize))
                        .copied()
                        .unwrap_or(*row);
                    (alias.clone(), mapped)
                })
                .collect()
        };
        let answer = |prompt: &Prompt, assignment: &Assignment| {
            (self.oracles.answer)(prompt, &remap(assignment))
        };
        let label = |prompt: &Prompt, assignment: &Assignment| {
            let label = self
                .oracles
                .label
                .as_ref()
                .expect("a label oracle when has_label is true");
            label(prompt, &remap(assignment))
        };
        let subset_shared = |alias: &str, rows: &[i64]| {
            let store = stores
                .get(alias)
                .ok_or_else(|| CompileError::new(format!("no token store for {alias}")))?;
            subset_shared_tokens(store, rows)
        };
        let oracles = Oracles {
            answer: &answer,
            label: self.oracles.label.as_ref().map(|_| &label as _),
            accepts: &accepted_answers,
            subset_shared: &subset_shared,
        };
        let (estimate, outcome) = self
            .planner
            .speed_of_light_region(
                &operators,
                estimate_inputs,
                &self.options.model,
                &self.options.device,
                &oracles,
            )
            .map_err(|error| self.fail(error))?;
        let mut estimates = self.estimates.lock().expect("the estimates lock");
        let order = estimates.len();
        estimates.push((region.id, order, estimate));
        drop(estimates);
        let built = materialize_region(
            &operators,
            &outcome,
            &scans,
            &tables,
            &oracles,
            region.plan.schema().inner(),
        )
        .map_err(|error| self.fail(error))?;
        let names = quail_column_names(&region.plan);
        conform(built, &names, region.plan.schema().inner())
    }
}

impl RegionRunner for SolRunner {
    fn run(
        &self,
        region: &ModelRegion,
        inputs: Vec<InputStream>,
        fetch: Option<usize>,
        _hint: &RegionHint,
    ) -> Result<RegionBatches> {
        let _guard = self.run_lock.lock().expect("the estimate run lock");
        if self.failure.lock().expect("the failure lock").is_some() {
            return Ok(Box::new(std::iter::empty()));
        }
        let batch = self.run_region(region, inputs, fetch)?;
        Ok(Box::new(std::iter::once(Ok(batch))))
    }
}

fn empty_inputs(options: &EstimateOptions) -> EstimateInputs {
    EstimateInputs {
        aliases: Vec::new(),
        stop_groups: BTreeMap::new(),
        allowed_pairs: BTreeMap::new(),
        order: options.order.clone(),
        credit_shared: options.credit_shared,
        chunk_tokens: options.chunk_tokens,
    }
}

fn scan_column_name(column: &ScanColumn) -> String {
    match column {
        ScanColumn::Unnamed(name) => name.clone(),
        ScanColumn::Expression(expression) => column_name(expression, false),
    }
}

fn concat_table(
    schema: &SchemaRef,
    batches: &[RecordBatch],
) -> std::result::Result<RecordBatch, CompileError> {
    concat_batches(schema, batches).map_err(|error| CompileError::new(error.to_string()))
}

fn subset_shared_tokens(
    store: &TokenStore,
    rows: &[i64],
) -> std::result::Result<Vec<i64>, CompileError> {
    let mut shared = vec![0; store.len()];
    if rows.is_empty() {
        return Ok(shared);
    }
    let (schema, batches) = store.to_table();
    let batch = concat_table(&schema, &batches)?;
    let indices: UInt32Array = rows.iter().map(|row| *row as u32).collect();
    let taken = take(batch.column(0).as_ref(), &indices, None)
        .map_err(|error| CompileError::new(error.to_string()))?;
    let list = taken.as_list::<i64>().clone();
    let tree = PrefixIndex::new(&Documents::new(&[list])).tree(1);
    for (row, tokens) in rows.iter().zip(tree.shared) {
        shared[*row as usize] = tokens;
    }
    Ok(shared)
}

fn build_estimate_inputs(
    operators: &Operators,
    scans: &[ScanInputs],
    options: &EstimateOptions,
) -> std::result::Result<EstimateInputs, CompileError> {
    let by_alias: BTreeMap<&str, &ScanInputs> = scans
        .iter()
        .map(|scan| (scan.alias.as_str(), scan))
        .collect();
    let mut aliases = Vec::new();
    for scan in &operators.scans {
        let input = by_alias
            .get(scan.alias.as_str())
            .ok_or_else(|| CompileError::new(format!("no scan {}", scan.alias)))?;
        let tokens = input.tokens.lengths().to_vec();
        let shared = if options.credit_shared {
            PrefixIndex::new(&input.tokens.documents()).tree(1).shared
        } else {
            vec![0; tokens.len()]
        };
        aliases.push(AliasData {
            alias: scan.alias.clone(),
            column: format!("{}.{}", scan.provider, scan_column_name(&scan.column)),
            tokens,
            shared,
        });
    }
    let mut stop_groups = BTreeMap::new();
    for (alias, key) in &operators.stop_keys {
        let input = by_alias
            .get(alias.as_str())
            .ok_or_else(|| CompileError::new(format!("no scan {alias}")))?;
        let batch = concat_table(&input.columns.0, &input.columns.1)?;
        let columns: Vec<ArrayRef> = key
            .iter()
            .map(|name| {
                batch
                    .column_by_name(name)
                    .cloned()
                    .ok_or_else(|| CompileError::new(format!("no stop key column {name}")))
            })
            .collect::<std::result::Result<_, _>>()?;
        let fields: Vec<SortField> = columns
            .iter()
            .map(|column| SortField::new(column.data_type().clone()))
            .collect();
        let converter =
            RowConverter::new(fields).map_err(|error| CompileError::new(error.to_string()))?;
        let rows = converter
            .convert_columns(&columns)
            .map_err(|error| CompileError::new(error.to_string()))?;
        let encoded = (0..batch.num_rows())
            .map(|row| {
                Value::Array(
                    rows.row(row)
                        .as_ref()
                        .iter()
                        .map(|b| Value::from(*b))
                        .collect(),
                )
            })
            .collect();
        stop_groups.insert(alias.clone(), encoded);
    }
    let mut allowed_pairs = BTreeMap::new();
    for (position, join) in operators.joins.iter().enumerate() {
        if join.on.is_empty() {
            continue;
        }
        let left_alias = argument_alias(&join.on[0].left);
        let right_alias = argument_alias(&join.on[0].right);
        let left_input = by_alias
            .get(left_alias.as_str())
            .ok_or_else(|| CompileError::new(format!("no scan {left_alias}")))?;
        let right_input = by_alias
            .get(right_alias.as_str())
            .ok_or_else(|| CompileError::new(format!("no scan {right_alias}")))?;
        let left_batch = concat_table(&left_input.columns.0, &left_input.columns.1)?;
        let right_batch = concat_table(&right_input.columns.0, &right_input.columns.1)?;
        let pairs = equality_pairs(&join.on, &left_alias, &left_batch, &right_batch)?;
        let mut by_left: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
        let mut by_right: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
        for (left, right) in pairs {
            by_left.entry(left).or_default().push(right);
            by_right.entry(right).or_default().push(left);
        }
        let mut sides: AllowedPairs = BTreeMap::new();
        sides.insert(left_alias, by_left.into_iter().collect());
        sides.insert(right_alias, by_right.into_iter().collect());
        allowed_pairs.insert(position, sides);
    }
    Ok(EstimateInputs {
        aliases,
        stop_groups,
        allowed_pairs,
        order: options.order.clone(),
        credit_shared: options.credit_shared,
        chunk_tokens: options.chunk_tokens,
    })
}

fn equality_pairs(
    conditions: &[quail_planner::physical::Equality],
    left_alias: &str,
    left_batch: &RecordBatch,
    right_batch: &RecordBatch,
) -> std::result::Result<Vec<(i64, i64)>, CompileError> {
    if left_batch.num_rows() == 0 || right_batch.num_rows() == 0 {
        return Ok(Vec::new());
    }
    let mut left_keys = Vec::new();
    let mut right_keys = Vec::new();
    for condition in conditions {
        let (left, right) = if argument_alias(&condition.left) == left_alias {
            (&condition.left, &condition.right)
        } else {
            (&condition.right, &condition.left)
        };
        left_keys.push(PhysicalValue::new(left)?.evaluate(left_batch, false)?);
        right_keys.push(PhysicalValue::new(right)?.evaluate(right_batch, false)?);
    }
    let types: Vec<DataType> = left_keys
        .iter()
        .map(|key| key.data_type().clone())
        .collect();
    let right_keys: Vec<ArrayRef> = right_keys
        .iter()
        .zip(&types)
        .map(|(key, kind)| cast(key, kind).map_err(|error| CompileError::new(error.to_string())))
        .collect::<std::result::Result<_, _>>()?;
    let converter = RowConverter::new(
        types
            .iter()
            .map(|kind| SortField::new(kind.clone()))
            .collect(),
    )
    .map_err(|error| CompileError::new(error.to_string()))?;
    let left_rows = converter
        .convert_columns(&left_keys)
        .map_err(|error| CompileError::new(error.to_string()))?;
    let right_rows = converter
        .convert_columns(&right_keys)
        .map_err(|error| CompileError::new(error.to_string()))?;
    let mut right_index: HashMap<Vec<u8>, Vec<i64>> = HashMap::new();
    for row in 0..right_batch.num_rows() {
        if right_keys.iter().any(|key| key.is_null(row)) {
            continue;
        }
        right_index
            .entry(right_rows.row(row).as_ref().to_vec())
            .or_default()
            .push(row as i64);
    }
    let mut pairs = Vec::new();
    for row in 0..left_batch.num_rows() {
        if left_keys.iter().any(|key| key.is_null(row)) {
            continue;
        }
        if let Some(matches) = right_index.get(left_rows.row(row).as_ref()) {
            for partner in matches {
                pairs.push((row as i64, *partner));
            }
        }
    }
    Ok(pairs)
}

fn region_source_rows(
    region: &ModelRegion,
    sorted: &[(String, Vec<RecordBatch>)],
    operators: &Operators,
) -> Result<BTreeMap<String, Vec<i64>>> {
    let mut by_provider = HashMap::new();
    for ((name, batches), input) in sorted.iter().zip(&region.inputs) {
        if let Some((provider, column)) = trace_source_column(input, &[])
            && let Some(identified) = provider.downcast_ref::<IdentifiedTable>()
            && let Some(scanned) = identified.inner().downcast_ref::<ScannedTable>()
            && let Some(positions) = scanned.row_positions(batches, &column)?
        {
            let rows: Option<Vec<i64>> = positions
                .iter()
                .map(|position| position.map(|value| value as i64))
                .collect();
            if let Some(rows) = rows {
                by_provider.insert(name.clone(), rows);
            }
        }
    }
    let mut by_alias = BTreeMap::new();
    for scan in &operators.scans {
        if let Some(rows) = by_provider.get(&scan.provider) {
            by_alias.insert(scan.alias.clone(), rows.clone());
        }
    }
    Ok(by_alias)
}

fn trace_source_column(
    plan: &LogicalPlan,
    region_inputs: &[(&str, &LogicalPlan)],
) -> Option<(Arc<dyn TableProvider>, String)> {
    match plan {
        LogicalPlan::TableScan(scan) => {
            if let Some((_, input)) = region_inputs
                .iter()
                .find(|(name, _)| *name == scan.table_name.table())
            {
                return trace_source_column(input, &[]);
            }
            let provider = source_as_provider(&scan.source).ok()?;
            let table = provider.downcast_ref::<IdentifiedTable>()?;
            let scanned = table.inner().downcast_ref::<ScannedTable>()?;
            let key = scanned.id_column()?.to_string();
            Some((provider, key))
        }
        LogicalPlan::Filter(filter) => trace_source_column(&filter.input, region_inputs),
        LogicalPlan::Sort(sort) => trace_source_column(&sort.input, region_inputs),
        LogicalPlan::Limit(limit) => trace_source_column(&limit.input, region_inputs),
        LogicalPlan::Distinct(_) => trace_source_column(plan.inputs().first()?, region_inputs),
        LogicalPlan::SubqueryAlias(alias) => trace_source_column(&alias.input, region_inputs),
        LogicalPlan::Projection(projection) => {
            let (provider, column) = trace_source_column(&projection.input, region_inputs)?;
            let output = projection
                .expr
                .iter()
                .find_map(|expr| projected_column(expr, &column))?;
            Some((provider, output))
        }
        LogicalPlan::Extension(extension) => {
            if let Some(region) = extension.node.as_any().downcast_ref::<ModelRegion>() {
                let inputs: Vec<(&str, &LogicalPlan)> = region
                    .input_names
                    .iter()
                    .map(String::as_str)
                    .zip(region.inputs.iter())
                    .collect();
                return trace_source_column(&region.plan, &inputs);
            }
            if extension
                .node
                .as_any()
                .downcast_ref::<SharedInput>()
                .is_some()
                || extension
                    .node
                    .as_any()
                    .downcast_ref::<quail_datafusion::ai::AiNode>()
                    .is_some()
            {
                return trace_source_column(plan.inputs().first()?, region_inputs);
            }
            None
        }
        _ => None,
    }
}

fn projected_column(expr: &Expr, target: &str) -> Option<String> {
    let mut current = expr;
    let mut output = None;
    while let Expr::Alias(alias) = current {
        output.get_or_insert_with(|| alias.name.clone());
        current = alias.expr.as_ref();
    }
    match current {
        Expr::Column(column) if column.name == target => {
            Some(output.unwrap_or_else(|| column.name.clone()))
        }
        _ => None,
    }
}

fn truthy(answer: &Value) -> bool {
    match answer {
        Value::Bool(found) => *found,
        Value::Null => false,
        Value::String(text) => !text.is_empty(),
        Value::Number(number) => number.as_f64().is_some_and(|value| value != 0.0),
        Value::Array(items) => !items.is_empty(),
        Value::Object(items) => !items.is_empty(),
    }
}

fn eval_bool_column(
    expression: &ValueExpression,
    batch: &RecordBatch,
) -> std::result::Result<BooleanArray, CompileError> {
    let mask = PhysicalValue::new(expression)?.evaluate(batch, false)?;
    let mask = mask
        .as_boolean_opt()
        .ok_or_else(|| CompileError::new("a condition must return boolean values"))?;
    Ok(mask.clone())
}

fn row_is_true(mask: Option<&BooleanArray>, row: i64) -> bool {
    mask.is_none_or(|mask| mask.is_valid(row as usize) && mask.value(row as usize))
}

fn row_is_null_document(nulls: Option<&BooleanArray>, row: i64) -> bool {
    nulls.is_some_and(|mask| mask.is_valid(row as usize) && mask.value(row as usize))
}

fn materialize_region(
    operators: &Operators,
    outcome: &RegionOutcome,
    scans: &[ScanInputs],
    tables: &HashMap<String, TableRows>,
    oracles: &Oracles,
    schema: &SchemaRef,
) -> std::result::Result<RecordBatch, CompileError> {
    let alias_list: Vec<String> = operators
        .scans
        .iter()
        .map(|scan| scan.alias.clone())
        .collect();
    let mut alias_batches: BTreeMap<String, RecordBatch> = BTreeMap::new();
    let mut null_docs: BTreeMap<String, BooleanArray> = BTreeMap::new();
    for scan in &operators.scans {
        let rows = tables
            .get(&scan.provider)
            .ok_or_else(|| CompileError::new(format!("no rows for table {}", scan.provider)))?;
        alias_batches.insert(
            scan.alias.clone(),
            concat_table(&rows.schema, &rows.batches)?,
        );
        if let Some(input) = scans.iter().find(|found| found.alias == scan.alias) {
            let values = concat_table(&input.columns.0, &input.columns.1)?;
            if let Some(column) = values.column_by_name(NULL_DOCUMENT)
                && let Some(mask) = column.as_boolean_opt()
            {
                null_docs.insert(scan.alias.clone(), mask.clone());
            }
        }
    }
    let mut survivors = outcome.survivors.clone();
    let mut filter_answers: BTreeMap<String, BTreeMap<i64, Option<bool>>> = BTreeMap::new();
    for (alias, predicates) in &operators.filters {
        let batch = &alias_batches[alias];
        let nulls = null_docs.get(alias);
        let needs_reeval = predicates.iter().any(|predicate| {
            predicate.answer.is_none() && (predicate.precondition.is_some() || nulls.is_some())
        });
        if needs_reeval {
            let mut rows: Vec<i64> = (0..batch.num_rows() as i64).collect();
            let mut decided: BTreeMap<String, BTreeSet<i64>> = BTreeMap::new();
            let filter_eval = FilterEval {
                alias,
                batch,
                nulls,
                oracles,
            };
            for (index, predicate) in predicates.iter().enumerate() {
                if predicate.answer.is_some() {
                    continue;
                }
                let closes = !predicates[index + 1..]
                    .iter()
                    .any(|later| later.disjunction == predicate.disjunction);
                rows = filter_eval.apply(predicate, closes, &rows, &mut decided)?;
            }
            let kept: BTreeSet<i64> = rows.into_iter().collect();
            survivors
                .entry(alias.clone())
                .or_default()
                .retain(|row| kept.contains(row));
        }
        let live = survivors.get(alias).cloned().unwrap_or_default();
        for predicate in predicates {
            let Some(name) = &predicate.answer else {
                continue;
            };
            let pre = predicate
                .precondition
                .as_ref()
                .map(|expr| eval_bool_column(expr, batch))
                .transpose()?;
            let prompt = &asked_call(&predicate.expression).prompt;
            let mut values = BTreeMap::new();
            for row in &live {
                if row_is_null_document(nulls, *row) || !row_is_true(pre.as_ref(), *row) {
                    values.insert(*row, None);
                } else {
                    let found = (oracles.answer)(prompt, &[(alias.clone(), *row)])?;
                    values.insert(*row, Some(truthy(&found)));
                }
            }
            filter_answers.insert(name.clone(), values);
        }
    }
    let tuples = surviving_tuples(
        &alias_list,
        &survivors,
        &outcome.joins,
        operators,
        &alias_batches,
    )?;
    let source_map: HashMap<String, ValueExpression> =
        source_columns(operators).into_iter().collect();
    let classifies: HashMap<String, &SemanticColumn> = operators
        .classifies
        .iter()
        .map(|column| (column.name.clone(), column))
        .collect();
    let extracts: HashMap<String, &SemanticColumn> = operators
        .extracts
        .iter()
        .map(|column| (column.name.clone(), column))
        .collect();
    let maps: HashMap<String, &SemanticColumn> = operators
        .maps
        .iter()
        .map(|column| (column.name.clone(), column))
        .collect();
    let structs = region_structs(operators);
    let alias_index = |alias: &str| {
        alias_list
            .iter()
            .position(|known| known == alias)
            .expect("an alias in scans")
    };
    let mut fields = Vec::new();
    let mut arrays = Vec::new();
    for name in region_columns(operators) {
        let array: ArrayRef = if let Some(expression) = source_map.get(&name) {
            let alias = &column_references(expression)[0].alias;
            let values = PhysicalValue::new(expression)?.evaluate(&alias_batches[alias], false)?;
            let position = alias_index(alias);
            let ids: Int32Array = tuples.iter().map(|tuple| tuple[position] as i32).collect();
            take(
                values.as_ref(),
                &ids,
                Some(TakeOptions { check_bounds: true }),
            )
            .map_err(|error| CompileError::new(error.to_string()))?
        } else if let Some(answers) = filter_answers.get(&name) {
            let alias = operators
                .filters
                .iter()
                .find_map(|(alias, predicates)| {
                    predicates
                        .iter()
                        .any(|predicate| predicate.answer.as_deref() == Some(name.as_str()))
                        .then_some(alias.as_str())
                })
                .expect("a filter answer owner");
            let position = alias_index(alias);
            let values: BooleanArray = tuples
                .iter()
                .map(|tuple| answers.get(&tuple[position]).copied().flatten())
                .collect();
            Arc::new(values)
        } else if let Some(column) = classifies.get(&name) {
            build_classify_column(
                column,
                &tuples,
                &alias_list,
                &alias_batches,
                &null_docs,
                outcome,
                oracles,
            )?
        } else if let Some(column) = extracts.get(&name) {
            let field_type = expected_field_type(schema, &structs, &name);
            build_extract_column(
                column,
                &tuples,
                &alias_list,
                &alias_batches,
                &null_docs,
                outcome,
                field_type.as_ref(),
            )?
        } else if let Some(column) = maps.get(&name) {
            build_map_column(
                column,
                &tuples,
                &alias_list,
                &alias_batches,
                &null_docs,
                outcome,
            )?
        } else {
            let data_type = expected_field_type(schema, &structs, &name).unwrap_or(DataType::Null);
            new_null_array(&data_type, tuples.len())
        };
        fields.push(Field::new(name, array.data_type().clone(), true));
        arrays.push(array);
    }
    packed_batch(fields, arrays, tuples.len(), &structs).map_err(CompileError::new)
}

struct FilterEval<'a> {
    alias: &'a str,
    batch: &'a RecordBatch,
    nulls: Option<&'a BooleanArray>,
    oracles: &'a Oracles<'a>,
}

impl FilterEval<'_> {
    fn apply(
        &self,
        predicate: &FilterPredicate,
        closes: bool,
        rows: &[i64],
        decided: &mut BTreeMap<String, BTreeSet<i64>>,
    ) -> std::result::Result<Vec<i64>, CompileError> {
        let prompt = &asked_call(&predicate.expression).prompt;
        let pre = predicate
            .precondition
            .as_ref()
            .map(|expr| eval_bool_column(expr, self.batch))
            .transpose()?;
        let alt = predicate
            .alternative
            .as_ref()
            .map(|expr| eval_bool_column(expr, self.batch))
            .transpose()?;
        let mut passed = Vec::new();
        match &predicate.disjunction {
            Some(name) => {
                let mut done = decided.remove(name).unwrap_or_default();
                for row in rows {
                    if !done.contains(row) {
                        let keep = if !row_is_true(pre.as_ref(), *row) {
                            alt.as_ref()
                                .is_some_and(|mask| row_is_true(Some(mask), *row))
                        } else if row_is_null_document(self.nulls, *row) {
                            false
                        } else {
                            let found =
                                (self.oracles.answer)(prompt, &[(self.alias.to_string(), *row)])?;
                            truthy(&found) != predicate.negated
                        };
                        if keep {
                            done.insert(*row);
                        }
                    }
                }
                passed.extend(
                    rows.iter()
                        .copied()
                        .filter(|row| !closes || done.contains(row)),
                );
                decided.insert(name.clone(), done);
            }
            None => {
                for row in rows {
                    let keep = if !row_is_true(pre.as_ref(), *row) {
                        alt.as_ref()
                            .is_some_and(|mask| row_is_true(Some(mask), *row))
                    } else if row_is_null_document(self.nulls, *row) {
                        false
                    } else {
                        let found =
                            (self.oracles.answer)(prompt, &[(self.alias.to_string(), *row)])?;
                        truthy(&found) != predicate.negated
                    };
                    if keep {
                        passed.push(*row);
                    }
                }
            }
        }
        Ok(passed)
    }
}

type IndexedPairs = BTreeSet<(i64, i64)>;

fn surviving_tuples(
    aliases: &[String],
    survivors: &BTreeMap<String, Vec<i64>>,
    joins: &[JoinPairs],
    operators: &Operators,
    alias_batches: &BTreeMap<String, RecordBatch>,
) -> std::result::Result<Vec<Vec<i64>>, CompileError> {
    if aliases.is_empty() {
        return Ok(Vec::new());
    }
    if aliases.len() == 1 {
        let rows = survivors.get(&aliases[0]).cloned().unwrap_or_default();
        return Ok(rows.into_iter().map(|row| vec![row]).collect());
    }
    let mut relations: Vec<(usize, usize, IndexedPairs)> = Vec::new();
    let index_of = |name: &str| {
        aliases
            .iter()
            .position(|known| known == name)
            .expect("a join alias")
    };
    for join in joins {
        let left_kept: BTreeSet<i64> = survivors
            .get(&join.left)
            .into_iter()
            .flatten()
            .copied()
            .collect();
        let right_kept: BTreeSet<i64> = survivors
            .get(&join.right)
            .into_iter()
            .flatten()
            .copied()
            .collect();
        let filtered: IndexedPairs = join
            .pairs
            .iter()
            .copied()
            .filter(|(l, r)| left_kept.contains(l) && right_kept.contains(r))
            .collect();
        relations.push((index_of(&join.left), index_of(&join.right), filtered));
    }
    for key_join in &operators.key_joins {
        if key_join.on.is_empty() {
            continue;
        }
        let pairs = equality_pairs(
            &key_join.on,
            &key_join.left,
            &alias_batches[&key_join.left],
            &alias_batches[&key_join.right],
        )?;
        relations.push((
            index_of(&key_join.left),
            index_of(&key_join.right),
            pairs.into_iter().collect(),
        ));
    }
    let mut pair_sets: BTreeMap<(usize, usize), BTreeSet<(i64, i64)>> = BTreeMap::new();
    for (left, right, pairs) in relations {
        let insert = |map: &mut BTreeMap<(usize, usize), BTreeSet<(i64, i64)>>,
                      key: (usize, usize),
                      values: BTreeSet<(i64, i64)>| {
            match map.get_mut(&key) {
                Some(existing) => existing.retain(|pair| values.contains(pair)),
                None => {
                    map.insert(key, values);
                }
            }
        };
        let reversed: BTreeSet<(i64, i64)> = pairs.iter().map(|(l, r)| (*r, *l)).collect();
        insert(&mut pair_sets, (left, right), pairs);
        insert(&mut pair_sets, (right, left), reversed);
    }
    let base: Vec<Vec<i64>> = aliases
        .iter()
        .map(|alias| survivors.get(alias).cloned().unwrap_or_default())
        .collect();
    let mut current = vec![0i64; aliases.len()];
    let mut out = Vec::new();
    fn visit(
        depth: usize,
        base: &[Vec<i64>],
        pair_sets: &BTreeMap<(usize, usize), BTreeSet<(i64, i64)>>,
        current: &mut [i64],
        out: &mut Vec<Vec<i64>>,
    ) {
        if depth == base.len() {
            out.push(current.to_vec());
            return;
        }
        for &row in &base[depth] {
            let fits = (0..depth).all(|earlier| {
                pair_sets
                    .get(&(earlier, depth))
                    .is_none_or(|pairs| pairs.contains(&(current[earlier], row)))
            });
            if fits {
                current[depth] = row;
                visit(depth + 1, base, pair_sets, current, out);
            }
        }
    }
    visit(0, &base, &pair_sets, &mut current, &mut out);
    Ok(out)
}

fn expected_field_type(
    schema: &SchemaRef,
    structs: &[(String, Vec<(String, String)>)],
    name: &str,
) -> Option<DataType> {
    if let Ok(field) = schema.field_with_name(name) {
        return Some(field.data_type().clone());
    }
    for (struct_name, members) in structs {
        if let Some((member_field, _)) = members.iter().find(|(_, member)| member == name)
            && let Ok(field) = schema.field_with_name(struct_name)
            && let DataType::Struct(fields) = field.data_type()
            && let Some(found) = fields.iter().find(|child| child.name() == member_field)
        {
            return Some(found.data_type().clone());
        }
    }
    None
}

fn build_classify_column(
    column: &SemanticColumn,
    tuples: &[Vec<i64>],
    aliases: &[String],
    alias_batches: &BTreeMap<String, RecordBatch>,
    null_docs: &BTreeMap<String, BooleanArray>,
    outcome: &RegionOutcome,
    oracles: &Oracles,
) -> std::result::Result<ArrayRef, CompileError> {
    let call_alias_list = call_aliases(&column.call);
    let label_oracle = oracles.label.expect("a label oracle");
    if call_alias_list.len() == 1 {
        let alias = &call_alias_list[0];
        let position = aliases
            .iter()
            .position(|known| known == alias)
            .expect("alias");
        let pre = column
            .precondition
            .as_ref()
            .map(|expr| eval_bool_column(expr, &alias_batches[alias]))
            .transpose()?;
        let nulls = null_docs.get(alias);
        let known = outcome.answers.get(&column.name);
        let mut cache: BTreeMap<i64, Option<String>> = BTreeMap::new();
        let mut values = Vec::with_capacity(tuples.len());
        for tuple in tuples {
            let row = tuple[position];
            let entry = match cache.get(&row) {
                Some(found) => found.clone(),
                None => {
                    let found =
                        if row_is_null_document(nulls, row) || !row_is_true(pre.as_ref(), row) {
                            None
                        } else if let Some(value) = known.and_then(|map| map.get(&row)) {
                            value.as_str().map(str::to_string)
                        } else {
                            Some(label_oracle(&column.call.prompt, &[(alias.clone(), row)])?)
                        };
                    cache.insert(row, found.clone());
                    found
                }
            };
            values.push(entry);
        }
        return Ok(Arc::new(StringArray::from(values)));
    }
    let left_pos = aliases
        .iter()
        .position(|known| known == &call_alias_list[0])
        .expect("left alias");
    let right_pos = aliases
        .iter()
        .position(|known| known == &call_alias_list[1])
        .expect("right alias");
    let mut cache: BTreeMap<(i64, i64), String> = BTreeMap::new();
    let mut values = Vec::with_capacity(tuples.len());
    for tuple in tuples {
        let pair = (tuple[left_pos], tuple[right_pos]);
        let found = match cache.get(&pair) {
            Some(known) => known.clone(),
            None => {
                let text = label_oracle(
                    &column.call.prompt,
                    &[
                        (call_alias_list[0].clone(), pair.0),
                        (call_alias_list[1].clone(), pair.1),
                    ],
                )?;
                cache.insert(pair, text.clone());
                text
            }
        };
        values.push(Some(found));
    }
    Ok(Arc::new(StringArray::from(values)))
}

fn build_extract_column(
    column: &SemanticColumn,
    tuples: &[Vec<i64>],
    aliases: &[String],
    alias_batches: &BTreeMap<String, RecordBatch>,
    null_docs: &BTreeMap<String, BooleanArray>,
    outcome: &RegionOutcome,
    field_type: Option<&DataType>,
) -> std::result::Result<ArrayRef, CompileError> {
    let alias = column.alias();
    let position = aliases
        .iter()
        .position(|known| known == &alias)
        .expect("alias");
    let pre = column
        .precondition
        .as_ref()
        .map(|expr| eval_bool_column(expr, &alias_batches[&alias]))
        .transpose()?;
    let nulls = null_docs.get(&alias);
    let known = outcome.answers.get(&column.name);
    if matches!(field_type, Some(DataType::List(_) | DataType::LargeList(_))) {
        let mut builder = ListBuilder::new(StringBuilder::new());
        for tuple in tuples {
            let row = tuple[position];
            if row_is_null_document(nulls, row) || !row_is_true(pre.as_ref(), row) {
                builder.append(false);
                continue;
            }
            match known.and_then(|map| map.get(&row)) {
                Some(Value::Array(items)) => {
                    for item in items {
                        builder.values().append_option(item.as_str());
                    }
                    builder.append(true);
                }
                Some(Value::String(text)) => {
                    builder.values().append_value(text);
                    builder.append(true);
                }
                _ => builder.append(false),
            }
        }
        return Ok(Arc::new(builder.finish()));
    }
    let mut values = Vec::with_capacity(tuples.len());
    for tuple in tuples {
        let row = tuple[position];
        if row_is_null_document(nulls, row) || !row_is_true(pre.as_ref(), row) {
            values.push(None);
            continue;
        }
        let text = match known.and_then(|map| map.get(&row)) {
            Some(Value::String(text)) => Some(text.clone()),
            _ => None,
        };
        values.push(text);
    }
    Ok(Arc::new(StringArray::from(values)))
}

fn build_map_column(
    column: &SemanticColumn,
    tuples: &[Vec<i64>],
    aliases: &[String],
    alias_batches: &BTreeMap<String, RecordBatch>,
    null_docs: &BTreeMap<String, BooleanArray>,
    outcome: &RegionOutcome,
) -> std::result::Result<ArrayRef, CompileError> {
    let alias = column.alias();
    let position = aliases
        .iter()
        .position(|known| known == &alias)
        .expect("alias");
    let pre = column
        .precondition
        .as_ref()
        .map(|expr| eval_bool_column(expr, &alias_batches[&alias]))
        .transpose()?;
    let nulls = null_docs.get(&alias);
    let known = outcome.answers.get(&column.name);
    let mut values = Vec::with_capacity(tuples.len());
    for tuple in tuples {
        let row = tuple[position];
        if row_is_null_document(nulls, row) || !row_is_true(pre.as_ref(), row) {
            values.push(None);
            continue;
        }
        let text = known
            .and_then(|map| map.get(&row))
            .and_then(Value::as_str)
            .map(str::to_string);
        values.push(text);
    }
    Ok(Arc::new(StringArray::from(values)))
}
