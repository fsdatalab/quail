use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{DataFusionError, Result, plan_datafusion_err, plan_err};
use datafusion::datasource::source_as_provider;
use datafusion::logical_expr::{Expr as PlanExpr, LogicalPlan};
use datafusion::sql::parser::{CopyToSource, Statement};
use datafusion::sql::sqlparser::ast::{
    Expr, GroupByExpr, GroupByWithModifier, ObjectNamePart, Query, Select, SetExpr, TableFactor,
    Visit, Visitor,
};
use datafusion::sql::sqlparser::dialect::Dialect;
use datafusion::sql::sqlparser::keywords::Keyword;
use datafusion::sql::sqlparser::tokenizer::{Token, Tokenizer};

const FREE_DEPTH: usize = 16;
const MAX_NESTING: usize = 5_000_000;
const MAX_SOURCES: usize = 1000;
const MAX_PLAN_DEPTH: usize = 2000;
const MAX_SUBSCRIPTS: usize = 64;
pub(crate) const MAX_TYPE_DEPTH: usize = 62;
const MAX_INLINED: u64 = 50_000;
const MAX_WIDTH: u64 = 6_000;
const MAX_GROUPING: u64 = 1024;
const MAX_PLAN_SIZE: u64 = 200_000;
const AGGREGATE_WIDTH: u64 = 5;
const WINDOW_WIDTH: u64 = 29;
const VALUES_WIDTH: u64 = 3;
const STACK_BYTES_PER_BYTE: usize = 256;

pub(crate) fn with_stack<T: Send>(
    query: &str,
    parse: impl FnOnce() -> Result<T> + Send,
) -> Result<T> {
    let stack = query.len().saturating_mul(STACK_BYTES_PER_BYTE);
    if stack <= quail_datafusion::PLANNING_STACK_BYTES / 4 {
        return parse();
    }
    std::thread::scope(|scope| {
        let parser = std::thread::Builder::new()
            .name("quail-parse".into())
            .stack_size(stack)
            .spawn_scoped(scope, parse)
            .map_err(|error| {
                plan_datafusion_err!(
                    "no thread parses a statement of {} bytes: {error}",
                    query.len()
                )
            })?;
        parser
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

enum Open {
    Paren(bool),
    Angle,
}

fn names_a_type(token: Option<&Token>) -> bool {
    matches!(token, Some(Token::Word(word)) if matches!(word.keyword,
        Keyword::ARRAY | Keyword::STRUCT | Keyword::MAP | Keyword::UNION | Keyword::NULLABLE
        | Keyword::LOWCARDINALITY | Keyword::NESTED | Keyword::TUPLE | Keyword::ROW
        | Keyword::OBJECT)
        || word.value.eq_ignore_ascii_case("list"))
}

pub(crate) fn check_tokens(query: &str, dialect: &dyn Dialect) -> Result<()> {
    let Ok(tokens) = Tokenizer::new(dialect, query).tokenize() else {
        return Ok(());
    };
    let (mut run, mut opened, mut types) = (0, Vec::new(), 0);
    let mut before = None;
    for token in tokens {
        if matches!(token, Token::Whitespace(_)) {
            continue;
        }
        match &token {
            Token::Number(_, _) | Token::RBracket => {}
            Token::LBracket => run += 1,
            _ => run = 0,
        }
        let typed = names_a_type(before.as_ref());
        match &token {
            Token::LParen => opened.push(Open::Paren(typed)),
            Token::Lt if typed => opened.push(Open::Angle),
            Token::RParen => {
                if let Some(Open::Paren(typed)) = opened.last() {
                    types -= usize::from(*typed);
                    opened.pop();
                }
            }
            Token::Gt | Token::ShiftRight => {
                for _ in 0..1 + usize::from(token == Token::ShiftRight) {
                    if let Some(Open::Angle) = opened.last() {
                        types -= 1;
                        opened.pop();
                    }
                }
            }
            _ => {}
        }
        types += usize::from(typed && matches!(token, Token::LParen | Token::Lt));
        if run > MAX_SUBSCRIPTS {
            return plan_err!("the statement nests more than {MAX_SUBSCRIPTS} subscripts in a row");
        }
        if types > MAX_TYPE_DEPTH {
            return plan_err!("the statement nests data types more than {MAX_TYPE_DEPTH} deep");
        }
        before = Some(token);
    }
    Ok(())
}

struct Block {
    items: u64,
    aggregates: u64,
    windows: HashSet<String>,
}

struct Scope {
    count: u64,
    ctes: Vec<(String, *const Query)>,
    sizes: Vec<(String, u64)>,
}

struct Nesting<'a> {
    depth: usize,
    nesting: usize,
    sources: usize,
    literal: u64,
    width: u64,
    blocks: Vec<Block>,
    scopes: Vec<Scope>,
    aggregate: &'a dyn Fn(&str) -> bool,
}

fn refused(error: DataFusionError) -> ControlFlow<DataFusionError> {
    ControlFlow::Break(error)
}

impl Nesting<'_> {
    fn source(&mut self) -> ControlFlow<DataFusionError> {
        self.sources += 1;
        match self.sources > MAX_SOURCES {
            true => refused(plan_datafusion_err!(
                "the statement reads more than {MAX_SOURCES} tables and queries; \
                 each part of a UNION is a query"
            )),
            false => ControlFlow::Continue(()),
        }
    }

    fn widen(&mut self, width: u64) -> ControlFlow<DataFusionError> {
        self.width = self.width.saturating_add(width.saturating_mul(width));
        match self.width > MAX_WIDTH * MAX_WIDTH {
            true => refused(plan_datafusion_err!(
                "the statement is too wide: the squares of its lists' widths sum past \
                 {MAX_WIDTH} squared; a list counts each item once, each value of a VALUES \
                 row {VALUES_WIDTH} times, and each aggregate {AGGREGATE_WIDTH} and each \
                 window {WINDOW_WIDTH} times more"
            )),
            false => ControlFlow::Continue(()),
        }
    }

    fn count(&mut self, nodes: u64) {
        self.literal += 1;
        if let Some(scope) = self.scopes.last_mut() {
            scope.count = scope.count.saturating_add(nodes);
        }
    }

    fn inline(&mut self, name: &str) {
        let size = (self.scopes.iter().rev())
            .find_map(|scope| scope.sizes.iter().find(|(held, _)| held == name))
            .map_or(1, |(_, size)| *size);
        self.count(size);
    }
}

fn grouping_sets(select: &Select) -> u64 {
    let GroupByExpr::Expressions(exprs, modifiers) = &select.group_by else {
        return 1;
    };
    let (mut sets, mut columns, plain) = (1u64, 0u64, Vec::new());
    for expr in exprs {
        let (made, read) = match expr {
            Expr::Cube(parts) => (
                1u64.checked_shl(parts.len() as u32).unwrap_or(u64::MAX),
                parts,
            ),
            Expr::Rollup(parts) => (parts.len() as u64 + 1, parts),
            Expr::GroupingSets(parts) => (parts.len() as u64, parts),
            _ => (1, &plain),
        };
        let read = read
            .iter()
            .map(|part| part.len() as u64)
            .sum::<u64>()
            .max(1);
        sets = sets.saturating_mul(made);
        columns = columns.saturating_add(read);
    }
    for modifier in modifiers {
        let made = match modifier {
            GroupByWithModifier::Cube => 1u64.checked_shl(exprs.len() as u32).unwrap_or(u64::MAX),
            GroupByWithModifier::Rollup => exprs.len() as u64 + 1,
            _ => 1,
        };
        sets = sets.saturating_mul(made);
    }
    sets.saturating_mul(columns.max(1))
}

fn levels(expr: &Expr) -> usize {
    match expr {
        Expr::CompoundFieldAccess { access_chain, .. } => 1 + access_chain.len(),
        _ => 1,
    }
}

impl Visitor for Nesting<'_> {
    type Break = DataFusionError;

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<DataFusionError> {
        let ctes = (query.with.iter()).flat_map(|with| &with.cte_tables);
        let ctes = ctes.map(|cte| (cte.alias.name.value.to_lowercase(), &*cte.query as *const _));
        self.literal += 1;
        self.scopes.push(Scope {
            count: 1,
            ctes: ctes.collect(),
            sizes: Vec::new(),
        });
        let mut parts = vec![query.body.as_ref()];
        while let Some(part) = parts.pop() {
            self.source()?;
            match part {
                SetExpr::SetOperation { left, right, .. } => {
                    parts.extend([left.as_ref(), right.as_ref()])
                }
                SetExpr::Values(values) => {
                    let widest = values.rows.iter().map(|row| row.len()).max().unwrap_or(0);
                    self.widen(widest as u64 * VALUES_WIDTH)?;
                }
                _ => {}
            }
        }
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, query: &Query) -> ControlFlow<DataFusionError> {
        let Some(done) = self.scopes.pop() else {
            return ControlFlow::Continue(());
        };
        let Some(scope) = self.scopes.last_mut() else {
            return match done.count.saturating_sub(self.literal) > MAX_INLINED {
                true => refused(plan_datafusion_err!(
                    "the statement reads its WITH queries more than {MAX_INLINED} parts over: \
                     DataFusion copies a WITH query into each place that reads it"
                )),
                false => ControlFlow::Continue(()),
            };
        };
        let cte = scope
            .ctes
            .iter()
            .find(|(_, held)| std::ptr::eq(*held, query));
        match cte {
            Some((name, _)) => scope.sizes.push((name.clone(), done.count)),
            None => scope.count = scope.count.saturating_add(done.count),
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_select(&mut self, select: &Select) -> ControlFlow<DataFusionError> {
        let groups = grouping_sets(select);
        if groups > MAX_GROUPING {
            return refused(plan_datafusion_err!(
                "the GROUP BY computes {groups} group columns for each row: its grouping sets \
                 times its expressions, and Quail computes at most {MAX_GROUPING}; a CUBE of n \
                 expressions makes 2^n grouping sets"
            ));
        }
        self.blocks.push(Block {
            items: select.projection.len() as u64,
            aggregates: 0,
            windows: HashSet::new(),
        });
        ControlFlow::Continue(())
    }

    fn post_visit_select(&mut self, _select: &Select) -> ControlFlow<DataFusionError> {
        let Some(block) = self.blocks.pop() else {
            return ControlFlow::Continue(());
        };
        let windows = block.windows.len() as u64 * WINDOW_WIDTH;
        self.widen(block.items + block.aggregates * AGGREGATE_WIDTH + windows)
    }

    fn pre_visit_table_factor(&mut self, table: &TableFactor) -> ControlFlow<DataFusionError> {
        match table {
            TableFactor::MatchRecognize { .. } => {
                refused(plan_datafusion_err!("Quail runs no MATCH_RECOGNIZE"))
            }
            TableFactor::Table { name, .. } => {
                self.source()?;
                match name.0.as_slice() {
                    [ObjectNamePart::Identifier(part)] => self.inline(&part.value.to_lowercase()),
                    _ => self.inline(""),
                }
                ControlFlow::Continue(())
            }
            _ => self.source(),
        }
    }

    fn pre_visit_expr(&mut self, expr: &Expr) -> ControlFlow<DataFusionError> {
        self.count(1);
        if let Expr::Function(call) = expr
            && let Some(block) = self.blocks.last_mut()
        {
            match &call.over {
                Some(window) => {
                    block.windows.insert(window.to_string());
                }
                None if (self.aggregate)(&call.name.to_string().to_lowercase()) => {
                    block.aggregates += 1;
                }
                None => {}
            }
        }
        for _ in 0..levels(expr) {
            self.depth += 1;
            self.nesting += self.depth.saturating_sub(FREE_DEPTH);
            if self.nesting > MAX_NESTING {
                return refused(plan_datafusion_err!(
                    "the statement nests its operators too deep: the levels past \
                     {FREE_DEPTH} of all operators and values sum to more than \
                     {MAX_NESTING}; shorten its longest chains, as with IN in place \
                     of many ORs"
                ));
            }
        }
        ControlFlow::Continue(())
    }

    fn post_visit_expr(&mut self, expr: &Expr) -> ControlFlow<DataFusionError> {
        self.depth -= levels(expr);
        ControlFlow::Continue(())
    }
}

fn count(mut statement: &Statement, nesting: &mut Nesting) -> ControlFlow<DataFusionError> {
    while let Statement::Explain(explain) = statement {
        nesting.source()?;
        statement = &explain.statement;
    }
    match statement {
        Statement::Statement(statement) => statement.visit(nesting),
        Statement::CopyTo(copy) => match &copy.source {
            CopyToSource::Query(query) => query.visit(nesting),
            CopyToSource::Relation(_) => ControlFlow::Continue(()),
        },
        Statement::CreateExternalTable(create) => {
            create.columns.visit(nesting)?;
            create.order_exprs.visit(nesting)?;
            create.constraints.visit(nesting)
        }
        Statement::Explain(_) | Statement::Reset(_) => ControlFlow::Continue(()),
    }
}

pub(crate) fn check_statement(
    statement: &Statement,
    aggregate: &dyn Fn(&str) -> bool,
) -> Result<()> {
    let mut nesting = Nesting {
        depth: 0,
        nesting: 0,
        sources: 0,
        literal: 0,
        width: 0,
        blocks: Vec::new(),
        scopes: Vec::new(),
        aggregate,
    };
    match count(statement, &mut nesting) {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(error) => Err(error),
    }
}

pub(crate) fn type_depth(kind: &DataType) -> usize {
    let mut level = vec![kind];
    for depth in 0..=MAX_TYPE_DEPTH {
        let below: Vec<&DataType> = level.iter().flat_map(|kind| inner_types(kind)).collect();
        if below.is_empty() {
            return depth;
        }
        level = below;
    }
    MAX_TYPE_DEPTH + 1
}

fn inner_types(kind: &DataType) -> Vec<&DataType> {
    match kind {
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => vec![field.data_type()],
        DataType::Struct(fields) => fields.iter().map(|field| field.data_type()).collect(),
        DataType::Union(fields, _) => fields.iter().map(|(_, field)| field.data_type()).collect(),
        DataType::Dictionary(_, values) => vec![values.as_ref()],
        DataType::RunEndEncoded(_, values) => vec![values.data_type()],
        _ => Vec::new(),
    }
}

fn check_type(kind: &DataType) -> Result<()> {
    match type_depth(kind) > MAX_TYPE_DEPTH {
        true => plan_err!("the statement nests data types more than {MAX_TYPE_DEPTH} deep"),
        false => Ok(()),
    }
}

#[derive(Default)]
struct PlanSize {
    depth: usize,
    sizes: HashMap<*const LogicalPlan, u64>,
    views: HashMap<*const (), u64>,
}

impl PlanSize {
    fn size(&mut self, plan: &LogicalPlan) -> Result<u64> {
        if let Some(size) = self.sizes.get(&(plan as *const _)) {
            return Ok(*size);
        }
        self.depth += 1;
        if self.depth > MAX_PLAN_DEPTH {
            return plan_err!(
                "the statement nests queries and views more than {MAX_PLAN_DEPTH} levels deep"
            );
        }
        let fields = plan.schema().fields();
        fields
            .iter()
            .try_for_each(|field| check_type(field.data_type()))?;
        let mut size = 1 + fields.len() as u64;
        plan.apply_expressions(|expr| {
            expr.apply(|expr| {
                if let PlanExpr::Cast(cast) = expr {
                    check_type(cast.field.data_type())?;
                }
                if let PlanExpr::TryCast(cast) = expr {
                    check_type(cast.field.data_type())?;
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })?;
        for input in plan.inputs() {
            size = size.saturating_add(self.size(input)?);
        }
        let mut found = Ok(());
        plan.apply_subqueries(|subquery| {
            match self.size(subquery) {
                Ok(inner) => size = size.saturating_add(inner),
                Err(error) => found = Err(error),
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        found?;
        if let LogicalPlan::TableScan(scan) = plan
            && let Ok(table) = source_as_provider(&scan.source)
            && let Some(view) = table.get_logical_plan()
        {
            let key = std::sync::Arc::as_ptr(&table) as *const ();
            let inner = match self.views.get(&key) {
                Some(inner) => *inner,
                None => {
                    let inner = self.size(&view)?;
                    self.views.insert(key, inner);
                    inner
                }
            };
            size = size.saturating_add(inner);
        }
        if size > MAX_PLAN_SIZE {
            return plan_err!(
                "the plan has more than {MAX_PLAN_SIZE} parts once each view and WITH query \
                 is copied into each place that reads it"
            );
        }
        self.depth -= 1;
        self.sizes.insert(plan, size);
        Ok(size)
    }
}

pub(crate) fn check_plan(plan: &LogicalPlan) -> Result<()> {
    PlanSize::default().size(plan).map(drop)
}
