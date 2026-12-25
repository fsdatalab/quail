<p align="center">
  <img src="docs/assets/quail-logo.svg" alt="Quail logo" width="112">
</p>

<h1 align="center">Quail</h1>

<p align="center">
  <a href="https://pypi.org/project/quail-engine/"><img src="https://img.shields.io/pypi/v/quail-engine" alt="PyPI"></a>
  <a href="https://crates.io/crates/quail-engine"><img src="https://img.shields.io/crates/v/quail-engine" alt="crates.io"></a>
  <a href="https://fsdatalab.github.io/quail/docs"><img src="https://img.shields.io/badge/docs-fsdatalab.github.io%2Fquail-blue" alt="Docs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
</p>

Quail is a high-performance inference engine for AI functions in SQL.
It provides Python and Rust APIs and supports a range of AI functions
for filtering, joining, classifying, and extracting information from text.
You can use AI functions on any text column, from customer reviews to
entire documents and agent traces.

## Example Query with AI functions in SQL

What do coding agents edit first after a test fails? The following query
counts traces by the type of file the agent edits next.

```sql
SELECT AI.CLASSIFY(
           PROMPT('After the first test failure, what did the agent edit next? {0}', trace),
           ['implementation', 'tests', 'other files', 'no further edits']
       ) AS next_edit,
       COUNT(*) AS num_traces
FROM traces
WHERE AI.IF(PROMPT('Did any tests fail? {0}', trace))
GROUP BY next_edit
ORDER BY num_traces DESC;
```

Quail can evaluate `AI.IF` first, skip classification for traces without
test failures, and reuse the KV cache for the remaining traces.

## Getting started

Install Quail with [uv](https://docs.astral.sh/uv/).

```sh
uv pip install quail-engine
```

## Documentation

- [Start here](https://fsdatalab.github.io/quail/docs/user-guide/quickstart) to run your first query in Python or Rust.
- [Building and contributing](https://fsdatalab.github.io/quail/docs/contributing)

### How it works

Quail builds on [Apache DataFusion](https://datafusion.apache.org/) and
[jointly optimizes query execution and model inference](https://fsdatalab.github.io/quail/docs/contributing/query-planning).
It is designed to minimize [KV cache regret](https://fsdatalab.github.io/blog/introducing-quail/),
maximize model FLOP/s utilization (MFU), and reduce host overhead.
To this end, Quail implements custom KV cache management, scheduling
and batching algorithms, and specialized GPU kernels for
[shared-prefix attention](https://fsdatalab.github.io/blog/ai-map/).

Quail also draws on techniques from adaptive query processing to learn
efficient inference strategies during query execution. Examples include
[adaptive draft lengths for speculative decoding](https://fsdatalab.github.io/blog/ai-extract/)
and [adaptive KV memory allocation](https://fsdatalab.github.io/blog/ai-map/).

---

Quail is a project of the [Full Stack Data Lab](https://fsdatalab.github.io/)
at Carnegie Mellon University and is available under the [MIT license](LICENSE).
