use std::ops::ControlFlow;

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion, TreeNodeVisitor};
use datafusion::common::{DataFusionError, Result, plan_datafusion_err, plan_err};
use datafusion::datasource::source_as_provider;
use datafusion::logical_expr::{Expr, LogicalPlan};
use datafusion::sql::parser::{CopyToSource, Statement};
use datafusion::sql::sqlparser::ast::{Query, TableFactor, Visit, Visitor};
use datafusion::sql::sqlparser::dialect::Dialect;
use datafusion::sql::sqlparser::keywords::Keyword;
use datafusion::sql::sqlparser::tokenizer::{Token, Tokenizer};

const MAX_DEPTH: usize = 2000;
const MAX_CHAINED_TOKENS: usize = 4 * MAX_DEPTH;
const MAX_SOURCES: usize = 1000;

fn too_deep() -> DataFusionError {
    plan_datafusion_err!(
        "the statement nests operators and queries more than {MAX_DEPTH} levels deep; \
         shorten its longest chain, as with IN in place of many ORs"
    )
}

pub(crate) fn check_tokens(query: &str, dialect: &dyn Dialect) -> Result<()> {
    let Ok(tokens) = Tokenizer::new(dialect, query).tokenize() else {
        return Ok(());
    };
    let mut open = vec![(false, 0)];
    let mut chained = 0;
    for token in tokens {
        let keyword = match &token {
            Token::Word(word) if word.quote_style.is_none() => word.keyword,
            _ => Keyword::NoKeyword,
        };
        let level = open.len() - 1;
        let (in_case, run) = open[level];
        let opens = matches!(token, Token::LParen | Token::LBracket | Token::LBrace);
        let separates = matches!(token, Token::Comma | Token::SemiColon)
            || in_case && matches!(keyword, Keyword::WHEN | Keyword::THEN | Keyword::ELSE);
        match token {
            Token::Whitespace(_) => {}
            Token::RParen | Token::RBracket | Token::RBrace => {
                while open.len() > 1 {
                    let (in_case, run) = open.pop().expect("an open level");
                    chained -= run;
                    if !in_case {
                        break;
                    }
                }
            }
            _ if in_case && keyword == Keyword::END => {
                chained -= run;
                open.pop();
            }
            _ if separates => {
                chained -= run;
                open[level].1 = 0;
            }
            _ => {
                chained += 1;
                open[level].1 += 1;
                if opens || keyword == Keyword::CASE {
                    open.push((!opens, 0));
                }
            }
        }
        if chained > MAX_CHAINED_TOKENS {
            return plan_err!(
                "the statement chains more than {MAX_CHAINED_TOKENS} tokens with no comma \
                 between them; Quail plans {MAX_DEPTH} nested operators at most"
            );
        }
    }
    Ok(())
}

struct Sources(usize);

impl Sources {
    fn count(&mut self) -> ControlFlow<()> {
        self.0 += 1;
        match self.0 > MAX_SOURCES {
            true => ControlFlow::Break(()),
            false => ControlFlow::Continue(()),
        }
    }
}

impl Visitor for Sources {
    type Break = ();

    fn pre_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
        self.count()
    }

    fn pre_visit_table_factor(&mut self, _table: &TableFactor) -> ControlFlow<()> {
        self.count()
    }
}

pub(crate) fn check_statement(statement: &Statement) -> Result<()> {
    let mut sources = Sources(0);
    let counted = match statement {
        Statement::Statement(statement) => statement.visit(&mut sources),
        Statement::Explain(explain) => return check_statement(&explain.statement),
        Statement::CopyTo(copy) => match &copy.source {
            CopyToSource::Query(query) => query.visit(&mut sources),
            CopyToSource::Relation(_) => ControlFlow::Continue(()),
        },
        Statement::CreateExternalTable(_) | Statement::Reset(_) => ControlFlow::Continue(()),
    };
    match counted {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(()) => Err(plan_datafusion_err!(
            "the statement reads more than {MAX_SOURCES} tables and queries"
        )),
    }
}

struct Depth(usize);

impl Depth {
    fn enter(&mut self) -> Result<TreeNodeRecursion> {
        self.0 += 1;
        match self.0 > MAX_DEPTH {
            true => Err(too_deep()),
            false => Ok(TreeNodeRecursion::Continue),
        }
    }

    fn leave(&mut self) -> Result<TreeNodeRecursion> {
        self.0 -= 1;
        Ok(TreeNodeRecursion::Continue)
    }
}

struct ExprDepth<'a>(&'a mut Depth);

impl<'n> TreeNodeVisitor<'n> for ExprDepth<'_> {
    type Node = Expr;

    fn f_down(&mut self, _expr: &'n Expr) -> Result<TreeNodeRecursion> {
        self.0.enter()
    }

    fn f_up(&mut self, _expr: &'n Expr) -> Result<TreeNodeRecursion> {
        self.0.leave()
    }
}

impl<'n> TreeNodeVisitor<'n> for Depth {
    type Node = LogicalPlan;

    fn f_down(&mut self, plan: &'n LogicalPlan) -> Result<TreeNodeRecursion> {
        self.enter()?;
        plan.apply_expressions(|expr| expr.visit(&mut ExprDepth(self)))?;
        if let LogicalPlan::TableScan(scan) = plan
            && let Ok(table) = source_as_provider(&scan.source)
            && let Some(view) = table.get_logical_plan()
        {
            view.visit_with_subqueries(self)?;
        }
        Ok(TreeNodeRecursion::Continue)
    }

    fn f_up(&mut self, _plan: &'n LogicalPlan) -> Result<TreeNodeRecursion> {
        self.leave()
    }
}

pub(crate) fn check_plan(plan: &LogicalPlan) -> Result<()> {
    plan.visit_with_subqueries(&mut Depth(0)).map(drop)
}
