//! The property: Quail returns the rows plain SQL computes.

use ephyra::{TestResult, signature};

use crate::server::{Outcome, ask};

fn kind(error: &str) -> String {
    let line = error
        .lines()
        .rfind(|line| !line.trim().is_empty())
        .unwrap_or_default();
    let mut quoted = false;
    let mut kind = String::new();
    for character in line.chars() {
        if character == '\'' || character == '"' {
            quoted = !quoted;
        } else if !quoted && !character.is_ascii_digit() {
            kind.push(character);
        }
    }
    kind.chars().take(100).collect()
}

fn differs(run: &str, expected: &[String], outcome: &Outcome) -> Option<String> {
    match (&outcome.rows, &outcome.error) {
        (Some(rows), _) if rows == expected => None,
        (Some(rows), _) => {
            signature(format!("{run} Quail returns other rows than plain SQL"));
            Some(format!("{run} Quail returned {rows:?}"))
        }
        (None, error) => {
            let error = error.as_deref().unwrap_or_default();
            signature(format!("{run} Quail fails: {}", kind(error)));
            Some(format!("{run} Quail failed: {error}"))
        }
    }
}

/// Runs the query over `tables(seed)` and compares Quail's rows with plain SQL's.
///
/// A failure names its kind as the Ephyra signature, so one search
/// collects each kind once.
pub fn check(seed: u8, sql: &str) -> TestResult {
    let answer = match ask(seed, sql) {
        Ok(answer) => answer,
        Err(error) => {
            signature("the query server stops");
            return TestResult::Fail(format!("{error}\n  query: {sql}"));
        }
    };
    let Some(expected) = &answer.plain.rows else {
        return TestResult::discard(answer.plain.error.unwrap_or_default());
    };
    let difference = differs("unoptimized", expected, &answer.unoptimized)
        .or_else(|| differs("optimized", expected, &answer.optimized));
    match difference {
        None => TestResult::Pass,
        Some(difference) => TestResult::Fail(format!(
            "{difference}\n  plain SQL returned {expected:?}\n  tables: tables({seed})\n  query: {}",
            answer.ai_sql
        )),
    }
}
