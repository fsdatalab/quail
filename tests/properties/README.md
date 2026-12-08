# Property tests

The crate tests Quail with [Ephyra](https://github.com/datadog-labs/ephyra),
a property-based testing library. One property holds for every generated
query: Quail returns the rows plain SQL computes.

    cd tests/properties && cargo test -- --show-output

- `src/queries.rs` generates a `Case`: a query with each AI call as a
  macro, such as `IF2(r.body)`, and the seed of the tables the query
  reads. Each type derives `ephyra::Arbitrary`, so a failing query
  shrinks to its simplest form.
- `tests/helpers/query_server.py` runs a case three times: on plain
  DataFusion with each macro as SQL over the document's text, and on
  Quail with its rewrites off and on. `tests/helpers/generated.py`
  defines the macros and answers the model from the same text.
- `src/property.rs` fails a case when a Quail run raises or returns
  other rows than plain SQL, and `tests/generated_queries.rs` searches
  with the property.
- `tests/found.rs` holds each query a search found, shrunk by Ephyra
  and then by hand. A test there fails until Quail is fixed.

Build Quail with `tools/build.sh` first: the server runs under
`uv run --no-sync`. The crate is its own workspace, so the checks of the
root workspace leave the crate out.

A failure prints the shrunk query, the rows of both runs, and a
`reproduce:` line. Ephyra saves the case in `.ephyra/regressions/` and
runs the case first next time; commit the file with the fix.

    EPHYRA_REPLAY=<seed>:<iteration> cargo test
    EPHYRA_SEED=11 EPHYRA_TESTS=4000 EPHYRA_BUDGET_MS=900000 cargo test

`EPHYRA_REPLAY` runs one case again, and the second line runs a longer
search. A run takes about 0.2 seconds per case.

## Found

Each query returns the right rows with Quail's rewrites off and raises
with them on. `tests/found.rs` reproduces each one.

| Test in `tests/found.rs` | Error | Passes with the rule off |
|---|---|---|
| `a_filter_ands_a_test_with_either_of_two_mapped_answers` | `KeyError: 'filter:r:1' reads '__quail_column_2', which no operator computes and the scan does not hold` | `derive` |
| `a_join_term_negates_the_test_the_filter_asks` | `ValueError: stage 0 question has no tokens beyond the shared preamble (96 tokens)` | `derive` or `place_ai_nodes` |
| `a_left_pair_join_filters_on_an_absent_extract_or_a_column` | `AttributeError: "AiExtract" object has no attribute "disjunction"` | `derive` or `should_deduplicate` |

Seeds 11, 22, 33, and 44 found the failures, each in a search of 12 to
15 minutes and 1,800 to 2,700 cases.
