use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{Column, NullEquality, Result};
use datafusion::logical_expr::{
    Expr, JoinType, LogicalPlan, LogicalPlanBuilder, UserDefinedLogicalNodeCore,
};
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};

use crate::ai::AiNode;
use crate::plan::{as_node, with_inputs};

const KEYS: &str = "__quail_keys";

#[derive(Debug, Default)]
pub struct SemiJoinReduction;

impl OptimizerRule for SemiJoinReduction {
    fn name(&self) -> &str {
        "semi_join_reduction"
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        reduce_below(plan, false)
    }
}

fn reduce_below(plan: LogicalPlan, shares_region: bool) -> Result<Transformed<LogicalPlan>> {
    let reduced = match shares_region {
        true => Transformed::no(plan),
        false => reduce(plan)?,
    };
    reduced.transform_children(|plan| {
        let shares_region = match &plan {
            LogicalPlan::Extension(_) => as_node::<AiNode>(&plan)
                .is_some_and(|operator| shares_region || operator.is_cross_table()),
            LogicalPlan::Projection(_) | LogicalPlan::Filter(_) => shares_region,
            LogicalPlan::Join(join) => shares_region && join.join_type == JoinType::Inner,
            _ => false,
        };
        plan.map_children(|input| reduce_below(input, shares_region))
    })
}

pub(crate) fn is_reduction(plan: &LogicalPlan) -> bool {
    reduction_keys(plan).is_some()
}

fn reduction_keys(plan: &LogicalPlan) -> Option<Vec<&Expr>> {
    match plan {
        LogicalPlan::Join(join) if join.join_type == JoinType::LeftSemi => {
            match join.right.as_ref() {
                LogicalPlan::SubqueryAlias(alias) if alias.alias.table() == KEYS => {
                    Some(join.on.iter().map(|(reduced, _)| reduced).collect())
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn reduce(plan: LogicalPlan) -> Result<Transformed<LogicalPlan>> {
    let LogicalPlan::Join(join) = &plan else {
        return Ok(Transformed::no(plan));
    };
    let (reduces_left, reduces_right) = match join.join_type {
        JoinType::Inner | JoinType::LeftSemi | JoinType::RightSemi => (true, true),
        JoinType::Left => (false, true),
        JoinType::Right => (true, false),
        _ => (false, false),
    };
    let mut keys = (Vec::new(), Vec::new());
    for pair in &join.on {
        let (Expr::Column(left), Expr::Column(right)) = pair else {
            return Ok(Transformed::no(plan));
        };
        keys.0.push(left.clone());
        keys.1.push(right.clone());
    }
    if keys.0.is_empty() || join.null_equality != NullEquality::NullEqualsNothing {
        return Ok(Transformed::no(plan));
    }
    let (left, right) = (join.left.as_ref(), join.right.as_ref());
    let reduced_left = match reduces_left {
        true => reduced(left, &keys.0, right, &keys.1)?,
        false => None,
    };
    let reduced_right = match reduces_right {
        true => reduced(right, &keys.1, left, &keys.0)?,
        false => None,
    };
    if reduced_left.is_none() && reduced_right.is_none() {
        return Ok(Transformed::no(plan));
    }
    let inputs = vec![
        reduced_left.unwrap_or_else(|| left.clone()),
        reduced_right.unwrap_or_else(|| right.clone()),
    ];
    Ok(Transformed::yes(with_inputs(&plan, inputs)?))
}

fn reduced(
    input: &LogicalPlan,
    keys: &[Column],
    other: &LogicalPlan,
    other_keys: &[Column],
) -> Result<Option<LogicalPlan>> {
    let rows = rows_below_operators(input, keys);
    let holds =
        |plan: &LogicalPlan, keys: &[Column]| keys.iter().all(|key| plan.schema().has_column(key));
    let reduced_by_keys = |node: &LogicalPlan| {
        Ok(reduction_keys(node).is_some_and(|found| {
            found.len() == keys.len()
                && found
                    .iter()
                    .zip(keys)
                    .all(|(found, key)| matches!(found, Expr::Column(column) if column == key))
        }))
    };
    if std::ptr::eq(rows, input) || !holds(rows, keys) || rows.exists(reduced_by_keys)? {
        return Ok(None);
    }
    let other_rows = rows_below_operators(other, other_keys)
        .clone()
        .transform_down(|node| match is_reduction(&node) {
            true => Ok(Transformed::yes(node.inputs()[0].clone())),
            false => Ok(Transformed::no(node)),
        })?
        .data;
    if !is_plain(&other_rows)? || !holds(&other_rows, other_keys) {
        return Ok(None);
    }
    let names: Vec<String> = (0..keys.len())
        .map(|index| format!("key_{index}"))
        .collect();
    let other_keys = other_keys
        .iter()
        .zip(&names)
        .map(|(key, name)| Expr::Column(key.clone()).alias(name));
    let other_keys = LogicalPlanBuilder::from(other_rows)
        .project(other_keys)?
        .alias(KEYS)?
        .build()?;
    let on = (
        keys.to_vec(),
        names
            .iter()
            .map(|name| Column::new(Some(KEYS), name))
            .collect::<Vec<_>>(),
    );
    let reduction = LogicalPlanBuilder::from(rows.clone())
        .join(other_keys, JoinType::LeftSemi, on, None)?
        .build()?;
    Ok(Some(with_rows(input, rows, reduction)?))
}

fn rows_below_operators<'a>(plan: &'a LogicalPlan, keys: &[Column]) -> &'a LogicalPlan {
    let mut rows = plan;
    let mut node = plan;
    loop {
        node = match node {
            LogicalPlan::Extension(_) => match as_node::<AiNode>(node) {
                Some(operator) if !operator.is_cross_table() => {
                    rows = operator.inputs()[0];
                    rows
                }
                _ => return rows,
            },
            LogicalPlan::Filter(filter) => filter.input.as_ref(),
            LogicalPlan::Projection(projection)
                if keys.iter().all(|key| {
                    (projection.expr.iter())
                        .any(|expr| matches!(expr, Expr::Column(column) if column == key))
                }) =>
            {
                projection.input.as_ref()
            }
            _ => return rows,
        };
    }
}

fn with_rows(
    plan: &LogicalPlan,
    rows: &LogicalPlan,
    reduction: LogicalPlan,
) -> Result<LogicalPlan> {
    if std::ptr::eq(plan, rows) {
        return Ok(reduction);
    }
    let below = with_rows(plan.inputs()[0], rows, reduction)?;
    with_inputs(plan, vec![below])
}

fn is_plain(plan: &LogicalPlan) -> Result<bool> {
    let read_twice = |expr: &Expr| {
        Ok(expr.is_volatile()
            || matches!(
                expr,
                Expr::ScalarSubquery(_) | Expr::InSubquery(_) | Expr::Exists(_)
            ))
    };
    let unsafe_node = plan.exists(|node| {
        let plain = match node {
            LogicalPlan::TableScan(scan) => scan.fetch.is_none(),
            LogicalPlan::Filter(_) | LogicalPlan::Projection(_) | LogicalPlan::SubqueryAlias(_) => {
                true
            }
            _ => false,
        };
        if !plain {
            return Ok(true);
        }
        for expr in node.expressions() {
            if expr.exists(read_twice)? {
                return Ok(true);
            }
        }
        Ok(false)
    })?;
    Ok(!unsafe_node)
}
