use std::sync::Arc;

use datafusion::common::tree_node::Transformed;
use datafusion::common::{DFSchema, Result, ScalarValue};
use datafusion::config::{ConfigOptions, Dialect};
use datafusion::functions::regex::regexp_like;
use datafusion::logical_expr::expr::ScalarFunction;
use datafusion::logical_expr::expr_rewriter::FunctionRewrite;
use datafusion::logical_expr::{BinaryExpr, Expr, Operator, ScalarUDF, lit};

const ANCHOR_START: &str = "\\A(?:";
const ANCHOR_END: &str = ")\\z";

pub(crate) fn regexp_functions() -> Arc<ScalarUDF> {
    Arc::new(
        regexp_like()
            .as_ref()
            .clone()
            .with_aliases(["rlike", "regexp_contains"]),
    )
}

#[derive(Debug, Default)]
pub struct SnowflakeRegexpLike;

impl FunctionRewrite for SnowflakeRegexpLike {
    fn name(&self) -> &str {
        "snowflake_regexp_like"
    }

    fn rewrite(
        &self,
        expr: Expr,
        _schema: &DFSchema,
        config: &ConfigOptions,
    ) -> Result<Transformed<Expr>> {
        if !matches!(config.sql_parser.dialect, Dialect::Snowflake) {
            return Ok(Transformed::no(expr));
        }
        let Expr::ScalarFunction(ScalarFunction { func, mut args }) = expr else {
            return Ok(Transformed::no(expr));
        };
        if func.name() != "regexp_like" || args.len() < 2 || is_anchored(&args[1]) {
            return Ok(Transformed::no(Expr::ScalarFunction(ScalarFunction {
                func,
                args,
            })));
        }
        args[1] = anchored(args[1].clone());
        Ok(Transformed::yes(Expr::ScalarFunction(ScalarFunction {
            func,
            args,
        })))
    }
}

fn anchored(pattern: Expr) -> Expr {
    if let Expr::Literal(ScalarValue::Utf8(Some(text)), _) = &pattern {
        return lit(format!("{ANCHOR_START}{text}{ANCHOR_END}"));
    }
    let concat = |left: Expr, right: Expr| {
        Expr::BinaryExpr(BinaryExpr::new(
            Box::new(left),
            Operator::StringConcat,
            Box::new(right),
        ))
    };
    concat(concat(lit(ANCHOR_START), pattern), lit(ANCHOR_END))
}

fn is_anchored(pattern: &Expr) -> bool {
    match pattern {
        Expr::Literal(ScalarValue::Utf8(Some(text)), _) => {
            text.starts_with(ANCHOR_START) && text.ends_with(ANCHOR_END)
        }
        Expr::BinaryExpr(concat) => *concat.right == lit(ANCHOR_END),
        _ => false,
    }
}
