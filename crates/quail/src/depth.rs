use std::ops::ControlFlow;

use datafusion::common::tree_node::{TreeNodeRecursion, TreeNodeVisitor};
use datafusion::common::{DataFusionError, Result, plan_datafusion_err, plan_err};
use datafusion::datasource::source_as_provider;
use datafusion::logical_expr::LogicalPlan;
use datafusion::sql::parser::{CopyToSource, Statement};
use datafusion::sql::sqlparser::ast::{Expr, Query, SetExpr, TableFactor, Visit, Visitor};
use datafusion::sql::sqlparser::dialect::Dialect;
use datafusion::sql::sqlparser::tokenizer::{Token, Tokenizer};

const FREE_DEPTH: usize = 16;
const MAX_NESTING: usize = 5_000_000;
const MAX_SOURCES: usize = 1000;
const MAX_PLAN_DEPTH: usize = 2000;
const MAX_SUBSCRIPTS: usize = 64;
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

pub(crate) fn check_subscripts(query: &str, dialect: &dyn Dialect) -> Result<()> {
    let Ok(tokens) = Tokenizer::new(dialect, query).tokenize() else {
        return Ok(());
    };
    let mut run = 0;
    for token in tokens {
        match token {
            Token::Whitespace(_) | Token::Number(_, _) | Token::RBracket => {}
            Token::LBracket => run += 1,
            _ => run = 0,
        }
        if run > MAX_SUBSCRIPTS {
            return plan_err!("the statement nests more than {MAX_SUBSCRIPTS} subscripts in a row");
        }
    }
    Ok(())
}

#[derive(Default)]
struct Nesting {
    depth: usize,
    nesting: usize,
    sources: usize,
}

impl Nesting {
    fn source(&mut self) -> ControlFlow<DataFusionError> {
        self.sources += 1;
        match self.sources > MAX_SOURCES {
            true => ControlFlow::Break(plan_datafusion_err!(
                "the statement reads more than {MAX_SOURCES} tables and queries; \
                 each part of a UNION is a query"
            )),
            false => ControlFlow::Continue(()),
        }
    }
}

fn levels(expr: &Expr) -> usize {
    match expr {
        Expr::CompoundFieldAccess { access_chain, .. } => 1 + access_chain.len(),
        _ => 1,
    }
}

impl Visitor for Nesting {
    type Break = DataFusionError;

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<DataFusionError> {
        let mut parts = vec![query.body.as_ref()];
        while let Some(part) = parts.pop() {
            self.source()?;
            if let SetExpr::SetOperation { left, right, .. } = part {
                parts.extend([left.as_ref(), right.as_ref()]);
            }
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_table_factor(&mut self, table: &TableFactor) -> ControlFlow<DataFusionError> {
        if matches!(table, TableFactor::MatchRecognize { .. }) {
            return ControlFlow::Break(plan_datafusion_err!("Quail runs no MATCH_RECOGNIZE"));
        }
        self.source()
    }

    fn pre_visit_expr(&mut self, expr: &Expr) -> ControlFlow<DataFusionError> {
        for _ in 0..levels(expr) {
            self.depth += 1;
            self.nesting += self.depth.saturating_sub(FREE_DEPTH);
            if self.nesting > MAX_NESTING {
                return ControlFlow::Break(plan_datafusion_err!(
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

pub(crate) fn check_statement(statement: &Statement) -> Result<()> {
    match count(statement, &mut Nesting::default()) {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(error) => Err(error),
    }
}

struct PlanDepth(usize);

impl<'n> TreeNodeVisitor<'n> for PlanDepth {
    type Node = LogicalPlan;

    fn f_down(&mut self, plan: &'n LogicalPlan) -> Result<TreeNodeRecursion> {
        self.0 += 1;
        if self.0 > MAX_PLAN_DEPTH {
            return plan_err!(
                "the statement nests queries and views more than {MAX_PLAN_DEPTH} levels deep"
            );
        }
        if let LogicalPlan::TableScan(scan) = plan
            && let Ok(table) = source_as_provider(&scan.source)
            && let Some(view) = table.get_logical_plan()
        {
            view.visit_with_subqueries(self)?;
        }
        Ok(TreeNodeRecursion::Continue)
    }

    fn f_up(&mut self, _plan: &'n LogicalPlan) -> Result<TreeNodeRecursion> {
        self.0 -= 1;
        Ok(TreeNodeRecursion::Continue)
    }
}

pub(crate) fn check_plan(plan: &LogicalPlan) -> Result<()> {
    plan.visit_with_subqueries(&mut PlanDepth(0)).map(drop)
}
