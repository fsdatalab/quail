use std::sync::Arc;

use datafusion::common::Result;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::physical_expr::PhysicalExprRef;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::joins::HashJoinExec;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};

use super::exec::ModelRegionExec;

pub(crate) const AFTER_RULE: &str = "join_selection";

const MAX_BUILD_ROWS: usize = 1_000_000;

const MAX_BUILD_BYTES: usize = 1 << 30;

#[derive(Debug, Default)]
pub struct ProbeModelRegions;

impl PhysicalOptimizerRule for ProbeModelRegions {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !config.optimizer.enable_join_dynamic_filter_pushdown {
            return Ok(plan);
        }
        Ok(plan.transform_up(probe_region)?.data)
    }

    fn name(&self) -> &str {
        "probe_model_regions"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

fn probe_region(plan: Arc<dyn ExecutionPlan>) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    let Some(join) = plan.downcast_ref::<HashJoinExec>() else {
        return Ok(Transformed::no(plan));
    };
    let (_, filters_probe) = join.join_type().swap().on_lr_is_preserved();
    if join.null_aware || !filters_probe || !reads_region(join.left()) {
        return Ok(Transformed::no(plan));
    }
    let (build_keys, probe_keys): (Vec<_>, Vec<_>) = join.on().iter().cloned().unzip();
    let swaps = if reads_region(join.right()) {
        !has_unique_key(join.left(), &build_keys) && has_unique_key(join.right(), &probe_keys)
    } else {
        fits_in_memory(join.right())
    };
    if !swaps {
        return Ok(Transformed::no(plan));
    }
    Ok(Transformed::yes(join.swap_inputs(*join.partition_mode())?))
}

fn reads_region(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.exists(|node| Ok(node.downcast_ref::<ModelRegionExec>().is_some()))
        .unwrap_or(false)
}

fn has_unique_key(plan: &Arc<dyn ExecutionPlan>, keys: &[PhysicalExprRef]) -> bool {
    plan.downcast_ref::<ModelRegionExec>()
        .is_some_and(|region| region.has_unique_key(keys))
}

fn fits_in_memory(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let Ok(statistics) = StatisticsContext::new().compute(plan.as_ref(), &StatisticsArgs::new())
    else {
        return false;
    };
    let rows = statistics.num_rows.get_value();
    let bytes = statistics.total_byte_size.get_value();
    (rows.is_some() || bytes.is_some())
        && rows.is_none_or(|rows| *rows <= MAX_BUILD_ROWS)
        && bytes.is_none_or(|bytes| *bytes <= MAX_BUILD_BYTES)
}
