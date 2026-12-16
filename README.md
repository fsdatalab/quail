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

Quail extends [Apache DataFusion](https://datafusion.apache.org/) with
_AI functions_ for calling language models row by row in SQL. You can
run queries from Python or Rust.

DataFusion plans and runs the relational operators. Quail
[plans the AI functions](https://fsdatalab.github.io/quail/docs/contributing/query-planning)
to maximize KV cache hits and batches calls across rows to minimize host
overhead. Quail is especially useful when several AI functions read the
same document.

Here is an example Quail query. Suppose you want to find bugs customers
still report after a fix. Your support tickets list the software version
but omit the bug ID. You can join `tickets` to `fixes` on the version and
ask the model whether each pair describes the same bug.

```sql
SELECT f.bug_id,
       COUNT(DISTINCT t.customer_id) AS customers,
       FIRST_VALUE(
           AI.EXTRACT(t.body, {'steps': 'How can I reproduce the bug?'})['steps']
           ORDER BY AI.SCORE(PROMPT('Are the steps clear? {0}', t.body)) DESC
       ) AS steps
FROM tickets t
JOIN fixes f
  ON t.version = f.version
 AND AI.IF(PROMPT('Does the ticket report the same bug? Ticket: {0} Fix: {1}',
                  t.body, f.description))
WHERE AI.IF(PROMPT('Does the ticket give steps to reproduce a bug? {0}', t.body))
GROUP BY f.bug_id
ORDER BY customers DESC, f.bug_id
LIMIT 10;
```

Quail will use `AI.IF` in `WHERE` to skip tickets without steps to
reproduce the bug. `AI.EXTRACT` and `AI.SCORE` can reuse the KV cache
from `AI.IF` to copy the steps and score their clarity. The query ranks
bugs by the number of customers who supplied steps. It returns the
highest scoring steps for each of the top ten bugs.

## Online documentation

The [user guide](https://fsdatalab.github.io/quail/docs) covers
[registering tables](https://fsdatalab.github.io/quail/docs/user-guide/sessions)
and [writing SQL with AI functions](https://fsdatalab.github.io/quail/docs/user-guide/sql/ai-functions).

## Building Quail

Quail requires Python 3.12 and a
[supported GPU](https://fsdatalab.github.io/quail/docs/user-guide/models)
to run a model locally. You can install the
[Python package](https://pypi.org/project/quail-engine/) with
[uv](https://docs.astral.sh/uv/).

```sh
uv pip install quail-engine
```

Run the following commands from the repository root to build Quail
from source and activate the Python environment.

```sh
tools/build.sh
source .venv/bin/activate
```

The script uses a prebuilt Rust module when available. See the
[build instructions](https://fsdatalab.github.io/quail/docs/contributing)
for the Rust toolchain requirements.

## Running Quail from Rust

The [Rust example](crates/quail/examples/quickstart.rs) uses `AI.IF`
to find movie reviews asking for a refund. Run it from the repository
root with the Python environment active.

```sh
cargo run --locked --example quickstart
```

## Interactive Python shell

Save the support ticket query as `bugs.sql` and start Python in the
same directory.

```python
from pathlib import Path

import pyarrow as pa
import quail

tickets = pa.table({
    "version": ["2.1", "2.1"],
    "customer_id": [1, 2],
    "body": ["Click File, then Export. The app crashes.", "How do I print?"],
})
fixes = pa.table({
    "version": ["2.1"],
    "bug_id": [42],
    "description": ["Fixed a crash when exporting a file."],
})

config = quail.EngineConfig(model="qwen3-4b-fp8", device="h100-sxm")
with quail.Session(config=config) as session:
    session.register("tickets", tickets)
    session.register("fixes", fixes)
    table = session.sql(Path("bugs.sql").read_text()).collect()

print(table.to_pylist())
```

Only the first ticket describes bug 42. The query should return one
customer and the steps `Click File, then Export.`

## Example programs

The [examples directory](crates/quail/examples) includes Python and
Rust programs for filtering 100,000 IMDb reviews. The
[quickstart](https://fsdatalab.github.io/quail/docs/user-guide/quickstart)
shows how to download the reviews and run both programs.

## Running tests

[Build Quail from source](#building-quail) before running the Python
and Rust tests.

```sh
uv run --no-sync pytest -q
cargo test --locked
```

The Python tests use PyTorch. Add `--with torch` after `--no-sync`
if your environment lacks PyTorch. See
[quail-b](https://github.com/fsdatalab/quail-bench) for benchmarks.

## Running queries on a remote GPU

Start [Quail Server](https://fsdatalab.github.io/quail/docs/user-guide/server)
on the GPU machine. The support ticket example uses Qwen3 4B on an H100.

```sh
quail-server --model qwen3-4b-fp8 --device h100-sxm
```

Forward port 50051 from your computer to the GPU machine over SSH.
Replace `gpu-host` with the machine's hostname.

```sh
ssh -N -L 50051:127.0.0.1:50051 gpu-host
```

Keep the SSH connection open and add `endpoint="grpc://127.0.0.1:50051"`
to `quail.Session` in the Python example. Quail Server keeps running
submitted queries if the client disconnects.

## Contributing

Read the [developer guide](https://fsdatalab.github.io/quail/docs/contributing)
before submitting a change. Report bugs on
[GitHub](https://github.com/fsdatalab/quail/issues).

Quail is a project of the [Full Stack Data Lab](https://fsdatalab.github.io/)
at Carnegie Mellon University. Quail uses the [MIT license](LICENSE).
