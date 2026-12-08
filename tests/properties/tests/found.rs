//! Queries a search found, shrunk, each failing until Quail is fixed.

use ephyra::TestResult;
use quail_properties::property::check;

fn assert_passes(seed: u8, sql: &str) {
    if let TestResult::Fail(message) = check(seed, sql) {
        panic!("{message}");
    }
}

#[test]
fn a_join_on_an_answer_filters_on_either_of_two_mapped_answers() {
    assert_passes(
        0,
        "SELECT t.id, v.id FROM t JOIN v ON v.name = EX1(t.body) \
         WHERE (MP1(t.body) = 'acme' OR length(MP2(t.body)) > 4)",
    );
}
