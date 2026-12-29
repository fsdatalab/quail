use std::collections::BTreeSet;
use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, Result, TableReference};
use datafusion::datasource::source_as_provider;
use datafusion::logical_expr::utils::{conjunction, disjunction};
use datafusion::logical_expr::{
    Expr, LogicalPlan, LogicalPlanBuilder, TableScan, TableScanBuilder,
};

use crate::ai::{AiNode, Semantics};
use crate::plan::{as_node, extension_node};
use crate::shared::SharedInput;

pub(super) fn share_scans(plan: LogicalPlan) -> Result<LogicalPlan> {
    plan.transform_down(|node| {
        if !matches!(node, LogicalPlan::Join(_)) {
            return Ok(Transformed::no(node));
        }
        let mut groups: Vec<Vec<Branch>> = Vec::new();
        node.apply(|input| {
            if let Some(branch) = Branch::from_plan(input) {
                match groups.iter_mut().find(|group| group[0].shares(&branch)) {
                    Some(group) => group.push(branch),
                    None => groups.push(vec![branch]),
                }
                return Ok(TreeNodeRecursion::Jump);
            }
            match input {
                LogicalPlan::Join(_) | LogicalPlan::Projection(_) | LogicalPlan::Filter(_) => {
                    Ok(TreeNodeRecursion::Continue)
                }
                _ if as_node::<AiNode>(input).is_some() => Ok(TreeNodeRecursion::Continue),
                _ => Ok(TreeNodeRecursion::Jump),
            }
        })?;
        let mut replacements = Vec::new();
        for group in groups.into_iter().filter(|group| group.len() > 1) {
            replacements.extend(Branch::share(group)?);
        }
        if replacements.is_empty() {
            return Ok(Transformed::no(node));
        }
        node.transform_down(|input| {
            if let Some(ai) = as_node::<AiNode>(&input)
                && let Some((_, output)) = replacements.iter().find(|(original, _)| original == ai)
            {
                return Ok(Transformed::new(
                    output.clone(),
                    true,
                    TreeNodeRecursion::Jump,
                ));
            }
            Ok(Transformed::no(input))
        })
    })
    .map(|done| done.data)
}

struct Branch {
    node: AiNode,
    alias: TableReference,
    document: String,
    test: Expr,
    scan: TableScan,
    predicate: Option<Expr>,
}

impl Branch {
    fn from_plan(plan: &LogicalPlan) -> Option<Self> {
        let node = as_node::<AiNode>(plan)?;
        let test = node.inline_predicate.as_ref()?;
        if node.function() != "ai_filter"
            || node.semantics != Semantics::Rows
            || node.row_limit.is_some()
            || node.precondition.is_some()
            || node.answer_term(test).is_none()
            || !node.returned_fields().is_empty()
        {
            return None;
        }
        let Expr::ScalarFunction(call) = &node.call else {
            return None;
        };
        let [Expr::ScalarFunction(prompt)] = call.args.as_slice() else {
            return None;
        };
        let [Expr::Literal(..), Expr::Column(document)] = prompt.args.as_slice() else {
            return None;
        };
        let mut input = node.input.as_ref();
        let mut predicates = Vec::new();
        let scan = loop {
            input = match input {
                LogicalPlan::SubqueryAlias(alias) => &alias.input,
                LogicalPlan::Projection(projection)
                    if projection
                        .expr
                        .iter()
                        .all(|expr| matches!(expr, Expr::Column(_))) =>
                {
                    &projection.input
                }
                LogicalPlan::Filter(filter) if local(&filter.predicate) => {
                    predicates.push(filter.predicate.clone());
                    &filter.input
                }
                LogicalPlan::TableScan(scan)
                    if scan.filters.is_empty() && scan.fetch.is_none() && scan.skip.is_none() =>
                {
                    break scan;
                }
                _ => return None,
            };
        };
        Some(Self {
            node: node.clone(),
            alias: document.relation.clone()?,
            document: document.name.clone(),
            test: test.clone(),
            scan: scan.clone(),
            predicate: conjunction(predicates),
        })
    }

    fn shares(&self, other: &Self) -> bool {
        let left = source_as_provider(&self.scan.source);
        let right = source_as_provider(&other.scan.source);
        self.scan.table_name == other.scan.table_name
            && self.document == other.document
            && self.alias != other.alias
            && matches!((left, right), (Ok(left), Ok(right)) if Arc::ptr_eq(&left, &right))
    }

    fn output(&self, shared: LogicalPlan) -> Result<LogicalPlan> {
        let columns = self
            .node
            .schema
            .fields()
            .iter()
            .map(|field| Expr::Column(Column::from_name(field.name())));
        LogicalPlanBuilder::from(shared)
            .filter(self.test.clone())?
            .project(columns)?
            .alias(self.alias.clone())?
            .build()
    }
}

fn local(expr: &Expr) -> bool {
    !expr
        .exists(|inner| {
            Ok(inner.is_volatile_node()
                || matches!(
                    inner,
                    Expr::OuterReferenceColumn(..)
                        | Expr::InSubquery(_)
                        | Expr::ScalarSubquery(_)
                        | Expr::Exists(_)
                ))
        })
        .unwrap_or(true)
}

fn qualify(expr: Expr, alias: &TableReference) -> Result<Expr> {
    expr.transform(|expr| match expr {
        Expr::Column(column) => Ok(Transformed::yes(Expr::Column(Column::new(
            Some(alias.clone()),
            column.name,
        )))),
        _ => Ok(Transformed::no(expr)),
    })
    .map(|done| done.data)
}

impl Branch {
    fn scan(group: &[Self]) -> Result<LogicalPlanBuilder> {
        let first = &group[0];
        let mut columns = BTreeSet::new();
        let projection = group
            .iter()
            .try_for_each(|branch| {
                columns.extend(branch.scan.projection.as_ref()?.iter().copied());
                Some(())
            })
            .map(|()| columns.into_iter().collect());
        let scan = TableScanBuilder::from(first.scan.clone())
            .with_projection(projection)
            .build()?;
        LogicalPlanBuilder::from(LogicalPlan::TableScan(scan)).alias(first.alias.clone())
    }

    fn share(group: Vec<Self>) -> Result<Vec<(AiNode, LogicalPlan)>> {
        let alias = &group[0].alias;
        let mut input = Self::scan(&group)?;
        let predicates = group
            .iter()
            .map(|branch| {
                branch
                    .predicate
                    .clone()
                    .map(|expr| qualify(expr, alias))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let same = predicates
            .iter()
            .all(|predicate| predicate == &predicates[0]);
        let common = if same {
            predicates[0].clone()
        } else if predicates.iter().all(Option::is_some) {
            disjunction(predicates.iter().flatten().cloned())
        } else {
            None
        };
        if let Some(predicate) = common {
            input = input.filter(predicate)?;
        }
        let mut input = input.build()?;
        for (branch, predicate) in group.iter().zip(predicates) {
            let mut node = branch.node.clone();
            node.call = qualify(node.call, alias)?;
            node.inline_predicate = None;
            node.pruned_fields = None;
            if !same {
                node.precondition = predicate;
            }
            input = extension_node(node.with_input(input)?);
        }
        let names: BTreeSet<_> = group
            .iter()
            .flat_map(|branch| branch.node.schema.fields().iter().map(|field| field.name()))
            .collect();
        let columns = input
            .schema()
            .columns()
            .into_iter()
            .filter(|column| column.relation.is_none() || names.contains(&column.name))
            .map(Expr::Column);
        let selected = LogicalPlanBuilder::from(input).project(columns)?.build()?;
        let shared = extension_node(SharedInput::try_new(selected, false)?);
        group
            .into_iter()
            .map(|branch| {
                let output = branch.output(shared.clone())?;
                Ok((branch.node, output))
            })
            .collect()
    }
}
