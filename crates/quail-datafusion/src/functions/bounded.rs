use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use datafusion::arrow::array::{Array, ArrayRef, AsArray};
use datafusion::arrow::compute::{cast, concat};
use datafusion::arrow::datatypes::{DataType, FieldRef, Int64Type, IntervalUnit, TimeUnit};
use datafusion::common::{Result, exec_err, resources_err};
use datafusion::config::ConfigOptions;
use datafusion::execution::SessionState;
use datafusion::execution::registry::FunctionRegistry;
use datafusion::logical_expr::expr::ScalarFunction;
use datafusion::logical_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion::logical_expr::sort_properties::{ExprProperties, SortProperties};
use datafusion::logical_expr::{
    ColumnarValue, Documentation, Expr, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature,
};

pub const MAX_NEW_BYTES: usize = 64 << 20;
pub const MAX_ROW_WORK: u64 = 1 << 30;
const MAX_STEP_WORK: u64 = 1 << 26;
const NANOS_PER_DAY: i128 = 86_400_000_000_000;

const SIZED: [&str; 17] = [
    "repeat",
    "lpad",
    "rpad",
    "replace",
    "regexp_replace",
    "concat",
    "concat_ws",
    "make_array",
    "array_concat",
    "array_repeat",
    "array_resize",
    "array_replace",
    "array_replace_n",
    "array_replace_all",
    "array_to_string",
    "range",
    "generate_series",
];
const TIMED: [&str; 3] = ["levenshtein", "array_has_all", "array_has_any"];

thread_local! {
    static STOP: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

pub fn watch_stop(stop: Arc<AtomicBool>) {
    STOP.with(|held| *held.borrow_mut() = Some(stop));
}

fn stopped() -> bool {
    STOP.with(|held| (held.borrow().as_ref()).is_some_and(|stop| stop.load(Ordering::Relaxed)))
}

pub(crate) fn bound_functions(state: &mut SessionState) -> Result<()> {
    for name in SIZED.iter().chain(&TIMED) {
        let Ok(found) = state.udf(name) else {
            continue;
        };
        if found.inner().downcast_ref::<Bounded>().is_none() {
            state.register_udf(bounded(found))?;
        }
    }
    Ok(())
}

fn bounded(inner: Arc<ScalarUDF>) -> Arc<ScalarUDF> {
    let timed = TIMED.contains(&inner.name());
    Arc::new(ScalarUDF::new_from_impl(Bounded { inner, timed }))
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct Bounded {
    inner: Arc<ScalarUDF>,
    timed: bool,
}

struct Arg(ArrayRef, bool);

impl Arg {
    fn new(value: &ColumnarValue) -> Result<Self> {
        Ok(match value {
            ColumnarValue::Array(array) => Self(Arc::clone(array), false),
            ColumnarValue::Scalar(scalar) => Self(scalar.to_array_of_size(1)?, true),
        })
    }

    fn index(&self, row: usize) -> usize {
        if self.1 { 0 } else { row }
    }

    fn bytes(&self, row: usize) -> u64 {
        let value = self.0.slice(self.index(row), 1).to_data();
        value.get_slice_memory_size().unwrap_or(usize::MAX) as u64
    }

    fn len(&self, row: usize) -> u64 {
        let index = self.index(row);
        let array = &self.0;
        let found = match array.data_type() {
            DataType::Utf8 => array.as_string::<i32>().value(index).len(),
            DataType::LargeUtf8 => array.as_string::<i64>().value(index).len(),
            DataType::Utf8View => array.as_string_view().value(index).len(),
            DataType::List(_) => array.as_list::<i32>().value_length(index) as usize,
            DataType::LargeList(_) => array.as_list::<i64>().value_length(index) as usize,
            DataType::FixedSizeList(_, size) => *size as usize,
            _ => return self.bytes(row),
        };
        found as u64
    }

    fn whole(&self, row: usize) -> Option<i128> {
        let value = self.0.slice(self.index(row), 1);
        if value.is_null(0) {
            return None;
        }
        let nanos = |value: &ArrayRef, scale: i128| -> Option<i128> {
            let raw = cast(value, &DataType::Int64).ok()?;
            Some(i128::from(raw.as_primitive::<Int64Type>().value(0)) * scale)
        };
        match value.data_type() {
            DataType::Date32 => nanos(&value, NANOS_PER_DAY),
            DataType::Date64 => nanos(&value, 1_000_000),
            DataType::Timestamp(unit, _) => nanos(&value, unit_nanos(*unit)),
            DataType::Interval(IntervalUnit::MonthDayNano) => {
                let step =
                    value.as_primitive::<datafusion::arrow::datatypes::IntervalMonthDayNanoType>();
                let step = step.value(0);
                let days = i128::from(step.months) * 28 + i128::from(step.days);
                Some(days * NANOS_PER_DAY + i128::from(step.nanoseconds))
            }
            DataType::Interval(IntervalUnit::YearMonth) => nanos(&value, 28 * NANOS_PER_DAY),
            DataType::Interval(IntervalUnit::DayTime) => {
                let step =
                    value.as_primitive::<datafusion::arrow::datatypes::IntervalDayTimeType>();
                let step = step.value(0);
                Some(
                    i128::from(step.days) * NANOS_PER_DAY
                        + i128::from(step.milliseconds) * 1_000_000,
                )
            }
            _ => nanos(&value, 1),
        }
    }
}

fn unit_nanos(unit: TimeUnit) -> i128 {
    match unit {
        TimeUnit::Second => 1_000_000_000,
        TimeUnit::Millisecond => 1_000_000,
        TimeUnit::Microsecond => 1_000,
        TimeUnit::Nanosecond => 1,
    }
}

fn steps(args: &[Arg], row: usize) -> u64 {
    let wholes: Vec<Option<i128>> = args.iter().map(|arg| arg.whole(row)).collect();
    let (start, stop, step) = match wholes.as_slice() {
        [stop] => (Some(0), *stop, Some(1)),
        [start, stop] => (*start, *stop, Some(1)),
        [start, stop, step, ..] => (*start, *stop, *step),
        [] => return 0,
    };
    let (Some(start), Some(stop), Some(step)) = (start, stop, step) else {
        return 0;
    };
    let count = (stop - start).unsigned_abs() / step.unsigned_abs().max(1) + 1;
    u64::try_from(count).unwrap_or(u64::MAX)
}

fn count(arg: &Arg, row: usize) -> u64 {
    arg.whole(row)
        .map_or(0, |count| count.clamp(0, u64::MAX as i128) as u64)
}

impl Bounded {
    fn cost(&self, args: &[Arg], row: usize) -> u64 {
        let at = |index: usize| args.get(index);
        let len = |index: usize| at(index).map_or(0, |arg| arg.len(row));
        let bytes = |index: usize| at(index).map_or(0, |arg| arg.bytes(row));
        let times = |index: usize| at(index).map_or(0, |arg| count(arg, row));
        match self.inner.name() {
            "levenshtein" | "array_has_all" | "array_has_any" => len(0).saturating_mul(len(1)),
            "repeat" => len(0).saturating_mul(times(1)),
            "lpad" | "rpad" => times(1).saturating_mul(4).saturating_add(len(0)),
            "replace" if len(2) > len(1) => {
                let matches = len(0) / len(1).max(1) + 1;
                matches.saturating_mul(len(2)).saturating_add(len(0))
            }
            "regexp_replace" => {
                let matches = len(0) + 1;
                matches.saturating_mul(len(2)).saturating_add(len(0))
            }
            "array_repeat" => times(1).saturating_mul(bytes(0).saturating_add(8)),
            "array_resize" => {
                let width = bytes(2).max(bytes(0) / len(0).max(1)).max(8);
                times(1).saturating_mul(width).saturating_add(bytes(0))
            }
            "array_replace" | "array_replace_n" | "array_replace_all" => {
                len(0).saturating_mul(bytes(2)).saturating_add(bytes(0))
            }
            "array_to_string" => {
                let joined = len(1).saturating_add(len(2));
                len(0).saturating_mul(joined).saturating_add(bytes(0))
            }
            "range" | "generate_series" => steps(args, row).saturating_mul(8),
            _ => (0..args.len()).map(bytes).fold(0, u64::saturating_add),
        }
    }

    fn check(&self, args: &[Arg], row: usize, cost: u64) -> Result<()> {
        let name = self.inner.name();
        if self.timed && cost > MAX_ROW_WORK {
            return resources_err!(
                "{name} would compare {cost} pairs in one row, and Quail compares at most \
                 {MAX_ROW_WORK}"
            );
        }
        let given = args
            .iter()
            .map(|arg| arg.bytes(row))
            .fold(0, u64::saturating_add);
        let most = given.saturating_mul(4).saturating_add(MAX_NEW_BYTES as u64);
        match !self.timed && cost > most {
            true => resources_err!(
                "{name} would return up to {cost} bytes in one row; a function returns at \
                 most four times its arguments and {MAX_NEW_BYTES} bytes"
            ),
            false => Ok(()),
        }
    }
}

fn input_bytes(args: &[ColumnarValue]) -> u64 {
    let mut seen: Vec<*const u8> = Vec::new();
    let mut total = 0u64;
    for arg in args {
        if let ColumnarValue::Array(array) = arg {
            let data = array.to_data();
            let key = data
                .buffers()
                .first()
                .map_or(std::ptr::null(), |buffer| buffer.as_ptr());
            if key.is_null() || !seen.contains(&key) {
                seen.push(key);
                total += data.get_slice_memory_size().unwrap_or(0) as u64;
            }
        }
    }
    total
}

impl ScalarUDFImpl for Bounded {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn aliases(&self) -> &[String] {
        self.inner.aliases()
    }

    fn signature(&self) -> &Signature {
        self.inner.signature()
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        self.inner.inner().return_type(arg_types)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        self.inner.return_field_from_args(args)
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let inner = self.inner.inner().with_updated_config(config)?;
        let timed = self.timed;
        Some(ScalarUDF::new_from_impl(Bounded {
            inner: Arc::new(inner),
            timed,
        }))
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.inner.coerce_types(arg_types)
    }

    fn simplify(&self, args: Vec<Expr>, info: &SimplifyContext) -> Result<ExprSimplifyResult> {
        Ok(match self.inner.simplify(args, info)? {
            ExprSimplifyResult::Simplified(Expr::ScalarFunction(call))
                if SIZED.contains(&call.name()) || TIMED.contains(&call.name()) =>
            {
                let func = match call.func.inner().downcast_ref::<Bounded>().is_some() {
                    true => call.func,
                    false => bounded(call.func),
                };
                ExprSimplifyResult::Simplified(Expr::ScalarFunction(ScalarFunction {
                    func,
                    args: call.args,
                }))
            }
            simplified => simplified,
        })
    }

    fn short_circuits(&self) -> bool {
        self.inner.short_circuits()
    }

    fn output_ordering(&self, inputs: &[ExprProperties]) -> Result<SortProperties> {
        self.inner.output_ordering(inputs)
    }

    fn preserves_lex_ordering(&self, inputs: &[ExprProperties]) -> Result<bool> {
        self.inner.preserves_lex_ordering(inputs)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.inner.documentation()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let held: Vec<Arg> = args.args.iter().map(Arg::new).collect::<Result<_>>()?;
        let arrays = args
            .args
            .iter()
            .any(|arg| matches!(arg, ColumnarValue::Array(_)));
        let num_rows = if arrays { args.number_rows } else { 1 };
        let costs: Vec<u64> = (0..num_rows).map(|row| self.cost(&held, row)).collect();
        for (row, cost) in costs.iter().enumerate() {
            self.check(&held, row, *cost)?;
        }
        let step = if self.timed {
            MAX_STEP_WORK
        } else {
            MAX_NEW_BYTES as u64
        };
        if !arrays
            || costs
                .iter()
                .fold(0, |sum: u64, cost| sum.saturating_add(*cost))
                <= step
        {
            if stopped() {
                return exec_err!("the query was stopped");
            }
            return self.inner.invoke_with_args(args);
        }
        let most = input_bytes(&args.args).saturating_mul(4) + MAX_NEW_BYTES as u64;
        let (mut parts, mut made, mut start) = (Vec::new(), 0u64, 0);
        while start < num_rows {
            let mut end = start + 1;
            let mut cost = costs[start];
            while end < num_rows && cost.saturating_add(costs[end]) <= step {
                cost += costs[end];
                end += 1;
            }
            if stopped() {
                return exec_err!("the query was stopped");
            }
            let sliced = (args.args.iter())
                .map(|arg| match arg {
                    ColumnarValue::Array(array) => {
                        ColumnarValue::Array(array.slice(start, end - start))
                    }
                    scalar => scalar.clone(),
                })
                .collect();
            let part = self.inner.invoke_with_args(ScalarFunctionArgs {
                args: sliced,
                arg_fields: args.arg_fields.clone(),
                number_rows: end - start,
                return_field: Arc::clone(&args.return_field),
                config_options: Arc::clone(&args.config_options),
            })?;
            let part = part.into_array(end - start)?;
            made += part.to_data().get_slice_memory_size().unwrap_or(0) as u64;
            if !self.timed && made > most {
                return resources_err!(
                    "{} returned more than {most} bytes for one batch; a function returns at \
                     most four times its arguments and {MAX_NEW_BYTES} bytes",
                    self.inner.name()
                );
            }
            parts.push(part);
            start = end;
        }
        let parts: Vec<&dyn Array> = parts.iter().map(|part| part.as_ref()).collect();
        Ok(ColumnarValue::Array(concat(&parts)?))
    }
}
