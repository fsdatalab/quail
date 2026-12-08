//! Quail returns the rows plain SQL computes, for every generated query.

use ephyra::TestResult;
use quail_properties::property::check;
use quail_properties::queries::Case;

#[ephyra::test(tests = 300, failures = 10)]
fn quail_returns_the_rows_plain_sql_computes(case: Case) -> TestResult {
    check(case.seed, &case.sql())
}
