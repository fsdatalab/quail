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

Build Quail with `tools/build.sh` first: the server runs under
`uv run --no-sync`. The crate is its own workspace, so the checks of the
root workspace leave the crate out.

A failure prints the shrunk query, the rows of both runs, and a
`reproduce:` line. Ephyra saves the case in `.ephyra/regressions/` and
runs the case first next time. Fix a failure with a transcript test of
the shrunk query in `tests/`, which CI runs; CI leaves the search out.

The workflow `properties.yml` runs the search every night for 15 minutes
with a new seed, on the runner's CPU. The model is the planted one of
`tests/helpers/oracle.py`, so a search uses no GPU and no Modal app.

    EPHYRA_REPLAY=<seed>:<iteration> cargo test
    EPHYRA_SEED=11 EPHYRA_TESTS=4000 EPHYRA_BUDGET_MS=900000 cargo test

`EPHYRA_REPLAY` runs one case again, and the second line runs a longer
search. A run takes about 0.2 seconds per case.
