//! Queries a search found, shrunk, each failing until Quail is fixed.

use ephyra::TestResult;
use quail_properties::property::check;

fn assert_passes(seed: u8, sql: &str) {
    if let TestResult::Fail(message) = check(seed, sql) {
        panic!("{message}");
    }
}

#[test]
fn a_filter_ands_a_test_with_either_of_two_mapped_answers() {
    assert_passes(
        0,
        "SELECT r.id FROM r WHERE (IF1(r.body) \
         AND (MP1(r.body) = 'acme' OR length(MP2(r.body)) > 4))",
    );
}

#[test]
fn a_join_term_negates_the_test_the_filter_asks() {
    assert_passes(
        0,
        "SELECT r.id, v.id FROM r JOIN v ON v.name = CL1(r.body) \
         AND NOT (MP1(r.body) = 'acme' OR IF1(r.body)) WHERE IF1(r.body)",
    );
}

#[test]
fn a_left_pair_join_filters_on_an_absent_extract_or_a_column() {
    assert_passes(
        0,
        "SELECT r.id, t.id FROM r LEFT JOIN t ON JN1(r.body, t.body) \
         WHERE (((EX1(r.body) IS NULL AND IF1(r.body)) OR r.stars <= 1) AND NOT IF2(r.body))",
    );
}
