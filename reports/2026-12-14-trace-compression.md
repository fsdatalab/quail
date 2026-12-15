# Lossless compression of agent traces: what beats zstd

Date: 2026-12-14. Code: `reports/trace_compression/`. Results:
`quail-results:/trace-compression/2026-12-14` (Modal volume).

## Answer

The test split is 10,000 ATIF trajectories (6.15 GB) from the Harness
Leaderboard. Every method below rebuilt all 10,000 traces byte-exactly.

| unit | method | ratio | decode MB/s |
|---|---|---|---|
| dataset | zstd 19 long, traces in sample order | 7.54 | 1,286 |
| dataset | zstd 19 long, traces sorted by task | 9.40 | 1,021 |
| dataset | zstd 19 long, one frame per task | 9.24 | 743 |
| dataset | typed columns + line dedupe + zstd 19 long, one frame per task | 9.62 | 70 |
| dataset | line dedupe + PPMd, one frame per task (`tracecodec-corpus`) | 11.19 | 9.5 |
| trace | zstd 19 | 6.50 | 1,199 |
| trace | PPMd on the raw bytes | 7.67 | 9.2 |
| trace | `tracecodec`: line dedupe against 20 MB of train lines + PPMd | 8.76 | 10.5 |
| trace | `tracecodec`: line dedupe against 184 MB of train lines + PPMd | 9.58 | 11.2 |
| table | Parquet, zstd 19, sample order | 6.37 | 85 |
| table | Iceberg, zstd 19, partitioned and sorted | 7.06 | 85 |
| table | Vortex, default encodings | 2.44 | 72 |

- **For a dataset, sort the traces by task and run zstd 19 with the long
  window.** The sort alone moves zstd from 7.54x to 9.40x, keeps decoding at
  1 GB/s, and needs no codec.
- **PPMd is the only thing that beat sorted zstd by a wide margin**: 11.19x
  (19% better), at 9.5 MB/s decoding, about 100 times slower than zstd.
- **Schema-aware coding adds 1–5%.** Role as 2 bits, typed columns, delta
  timestamps, and dictionary codes act on bytes that are already almost free.
  Text columns are 98% of the bytes of the Iceberg table.
- **Table formats are zstd with extra steps.** Parquet at zstd 19 (6.37x) is
  below plain per-trace zstd 19 (6.50x). Iceberg's sort helps (7.06x), and a
  sorted zstd stream helps more (9.40x).
- **Braintrust's 200x+ is history.** Rebuilding per-call spans inflates the
  traces 73.6x; zstd 19 long then reaches 416x. ATIF stores each step once, and
  the best ratio measured on ATIF is 11.7x.

## Setup

- **Data.** The Space reads the public Hugging Face bucket
  `harness-hub/harness-leaderboard`. The bucket held 145,630 trajectories
  (90.7 GB) that are not reused copies. `fetch.py` sampled 99,999, stratified
  by harness (21 harnesses, 6 models, 222 tasks).
- **Split.** Within each harness, the 10% of traces with the lowest SHA-1 of
  the trace ID are test: 10,000 test traces (6.15 GB, median 384 KB, largest
  66.6 MB) and 89,999 train traces (56.1 GB). Assets (shared lines, zstd
  dictionaries) come from train only. The codec design used train traces only.
- **Tasks overlap.** All 213 test tasks also occur in train, with a median of
  443 train traces per task. Methods with train assets depend on the overlap;
  the rows without assets show the result for content never seen before.
- **Units.** Per-trace: each trace is compressed independently and decodes
  alone. Dataset (corpus): the test split is one artifact. Table: one row per
  step.
- **Exactness.** Every method decodes each trace and compares the bytes with
  the input. All rows passed for 10,000 of 10,000 traces.
- **Speed.** Speeds are raw MB per second of one thread on a Modal container
  with one reserved core. Table speeds are per CPU-second and include the
  Python code that builds and rebuilds rows.

## Results

Ratio is total raw bytes over total stored bytes; asset bytes are not in the
ratio. LOC counts code lines without blanks, comments, and docstrings; a stock
library call counts as 1.

| method | mode | ratio | compressed bytes | asset bytes | compress MB/s | decompress MB/s | byte-exact | LOC |
|---|---|---|---|---|---|---|---|---|
| vortex-unsorted-default | table | 2.44 | 2,519,020,460 | 0 | 37.2 | 72.3 | yes | 121 |
| vortex-unsorted-compact | table | 5.07 | 1,213,350,100 | 0 | 40.4 | 65.3 | yes | 121 |
| parquet-unsorted-3 | table | 5.14 | 1,195,928,724 | 0 | 303.1 | 100.2 | yes | 121 |
| zstd-3 | per-trace | 5.20 | 1,182,265,520 | 0 | 280.1 | 1220.6 | yes | 1 |
| concat-zstd-3 | corpus | 5.21 | 1,179,862,739 | 0 | 233.6 | 1192.0 | yes | 1 |
| vortex-sorted-compact | table | 5.27 | 1,166,471,808 | 0 | 45.6 | 71.0 | yes | 121 |
| parquet-unsorted-19 | table | 6.37 | 964,522,878 | 0 | 4.0 | 85.1 | yes | 121 |
| zstd-19-dict-112k | per-trace | 6.39 | 962,677,638 | 114,688 | 3.8 | 1126.7 | yes | 1 |
| zstd-19 | per-trace | 6.50 | 945,278,289 | 0 | 2.9 | 1198.7 | yes | 1 |
| zstd-19-long | per-trace | 6.54 | 940,610,292 | 0 | 2.7 | 1187.6 | yes | 1 |
| sorted-zstd-3-long | corpus | 6.70 | 918,178,365 | 0 | 202.8 | 1326.6 | yes | 1 |
| xz-9e | per-trace | 6.73 | 913,739,792 | 0 | 3.2 | 102.1 | yes | 1 |
| shred-zstd | per-trace | 6.76 | 909,839,053 | 0 | 3.8 | 84.3 | yes | 190 |
| brotli-11 | per-trace | 6.88 | 893,652,106 | 0 | 0.7 | 472.5 | yes | 1 |
| zstd-19-dict-1m | per-trace | 6.91 | 890,240,366 | 1,048,576 | 2.9 | 1075.2 | yes | 1 |
| iceberg-sorted-19 | table | 7.06 | 870,625,975 | 0 | 3.6 | 85.3 | yes | 194 |
| zstd-19-dict-4m | per-trace | 7.15 | 860,188,507 | 4,194,304 | 2.4 | 725.4 | yes | 1 |
| concat-zstd-19-long | corpus | 7.54 | 815,831,277 | 0 | 2.3 | 1285.7 | yes | 1 |
| ppmd-raw | per-trace | 7.67 | 801,704,327 | 0 | 13.4 | 9.2 | yes | 1 |
| concat-xz-9e | corpus | 7.73 | 794,804,800 | 0 | 1.7 | 125.0 | yes | 1 |
| shred-ppmd | per-trace | 7.74 | 793,923,028 | 0 | 11.9 | 9.2 | yes | 190 |
| tracecodec-ppmd-no-assets | per-trace | 7.76 | 792,459,556 | 0 | 11.9 | 9.3 | yes | 213 |
| tracecodec-zstd | per-trace | 7.99 | 768,930,295 | 184,122,044 | 4.6 | 85.1 | yes | 213 |
| tracecodec-ppmd-small-assets | per-trace | 8.76 | 701,668,480 | 20,186,849 | 10.4 | 10.5 | yes | 213 |
| tracecodec-corpus-zstd | corpus | 9.14 | 672,357,623 | 0 | 3.4 | 100.6 | yes | 271 |
| frames-zstd-19-long | corpus | 9.24 | 665,494,360 | 0 | 1.9 | 743.4 | yes | 46 |
| sorted-zstd-19-long | corpus | 9.40 | 653,651,834 | 0 | 2.2 | 1021.3 | yes | 1 |
| sorted-zstd-19-w31 | corpus | 9.45 | 650,304,770 | 0 | 2.3 | 978.1 | yes | 1 |
| tracecodec-ppmd | per-trace | 9.58 | 641,624,201 | 184,122,044 | 10.0 | 11.2 | yes | 213 |
| shred-corpus-zstd | corpus | 9.62 | 639,084,910 | 0 | 4.3 | 70.2 | yes | 343 |
| tracecodec-corpus | corpus | 11.19 | 549,529,544 | 0 | 10.8 | 9.5 | yes | 271 |
| tracecodec-corpus-assets | corpus | 11.73 | 524,002,803 | 184,122,044 | 10.2 | 9.2 | yes | 271 |

## What beat zstd

1. **Sorting the dataset by task: +25%.** One zstd 19 stream with the long
   window (128 MB) gives 7.54x in sample order and 9.40x sorted by benchmark,
   task, harness, and trace ID. Traces of one task read the same files, and
   the sort puts the copies inside the window. One frame per task keeps
   9.24x and lets a reader decode one task alone. At level 3 the sorted
   stream gives 6.70x and compresses at 203 MB/s.
2. **PPMd in place of zstd: +18% per trace, +19% per dataset.** PPMd
   (Shkarin's Prediction by Partial Matching, order 16) predicts each byte
   from the preceding bytes and arithmetic-codes it. PPMd on the raw bytes
   gives 7.67x against 6.50x for zstd 19, in one library call. PPMd also
   compresses faster than zstd 19 (13.4 against 2.9 MB/s). The cost is
   decoding: 9.2 MB/s against 1,199 MB/s.
3. **Line dedupe across traces: +23% per trace, with assets.** `tracecodec`
   replaces each run of lines that already occurred, in the trace or in the
   shared lines of the task, with a reference. With 184 MB of shared lines
   from train, PPMd goes from 7.76x to 9.58x and zstd from 6.54x to 7.99x.
   With a 20 MB asset (lines in 5% or more of a task's traces), PPMd reaches
   8.76x.

The asset must pay for itself. On the test split alone the 184 MB asset saves
151 MB, so the asset costs more than it saves until the stored dataset is
larger. The 20 MB asset saves 91 MB on the test split. In dataset mode the
frame learns the shared lines from the dataset itself, and the train asset
adds only 5% (11.19x to 11.73x).

## What did not help

- **Typed columns (role as 2 bits and the like).** `shredcodec` parses the
  JSON and gives each path a column: dictionary-style references for repeated
  strings such as `source` and `model_name`, delta-coded integers, one tag per
  value. Per trace the columns add 0.9% with PPMd (7.74x against 7.67x) and
  3.4% with zstd (6.76x against 6.54x). In dataset mode, columns plus line
  dedupe plus zstd give 9.62x, 2.3% above the plain sorted zstd stream.
- **The reason.** In the Iceberg table the `source` column costs 0.4 bits per
  row with no extra work, and `step_id`, `step_idx`, `trace_id`, `tool_name`,
  `keys`, `task`, `model_name`, and `timestamp` together are 0.6% of the
  bytes. `observation_json`, `reasoning_content`, and `tool_calls_json` are
  92%.
- **Line dedupe inside one trace.** `tracecodec` without assets gives 7.76x
  against 7.67x for PPMd on the raw bytes.
- **Line dedupe before zstd, in dataset mode.** Per-task frames give 9.14x
  with line dedupe plus zstd and 9.24x with zstd alone. The long-distance
  matcher of zstd already finds the repeated files.
- **A larger window on the sorted stream.** A 2 GB window gives 9.45x against
  9.40x for the 128 MB window.
- **xz over the dataset.** xz -9e in sample order gives 7.73x at 1.7 MB/s,
  above unsorted zstd 19 long (7.54x) and below the sorted stream.
- **Small zstd dictionaries.** The 112 KB dictionary makes zstd 19 worse
  (6.39x against 6.50x). The 1 MB and 4 MB dictionaries give 6.91x and 7.15x.
- **The long window per trace.** zstd 19 long gives 6.54x against 6.50x; few
  traces exceed the default 8 MB window.
- **xz and brotli.** xz -9e gives 6.73x and brotli 11 gives 6.88x. Brotli
  compresses at 0.7 MB/s.
- **BtrBlocks-style encodings.** Vortex with default encodings (FSST,
  FastLanes, ALP, dictionary, run-end) gives 2.44x. FSST does not compress
  long text as well as zstd, and long text is nearly all the bytes. Vortex's
  compact mode gives 5.07x, and 5.27x sorted.
- **Train-side checks** (300 train traces, not the test split): one zstd
  frame per column matched one frame for all columns (6.65x both), delta
  coding of integers added 0.7%, and the order of traces inside a cluster
  changed the ratio by 0.3%.

## By harness

Ratios per harness for five per-trace methods:

| harness | traces | raw MB | zstd-19 | ppmd-raw | shred-ppmd | tracecodec-zstd | tracecodec-ppmd |
|---|---|---|---|---|---|---|---|
| claude-code | 443 | 869 | 10.62 | 10.53 | 9.64 | 13.57 | 14.57 |
| codex | 438 | 208 | 9.83 | 11.44 | 11.47 | 14.20 | 16.64 |
| mistral-vibe | 470 | 267 | 8.92 | 10.41 | 10.66 | 11.03 | 13.65 |
| mini-swe-agent | 365 | 121 | 7.72 | 9.06 | 9.26 | 8.98 | 10.62 |
| hermes | 586 | 200 | 7.42 | 8.73 | 8.78 | 11.88 | 13.97 |
| antigravity | 543 | 401 | 6.88 | 8.75 | 8.82 | 7.96 | 10.15 |
| opencode | 635 | 281 | 6.33 | 7.74 | 7.86 | 8.77 | 10.75 |
| oh-my-pi | 360 | 217 | 6.31 | 7.73 | 7.94 | 7.30 | 8.98 |
| pi | 610 | 321 | 6.28 | 7.73 | 7.92 | 7.67 | 9.52 |
| openhands-sdk | 709 | 492 | 6.22 | 7.72 | 7.81 | 7.47 | 9.44 |
| qwen-code | 463 | 249 | 6.16 | 7.64 | 7.73 | 7.53 | 9.42 |
| openclaw | 640 | 397 | 6.00 | 7.61 | 7.74 | 6.80 | 8.70 |
| reasonix | 454 | 262 | 5.92 | 7.37 | 7.48 | 7.14 | 8.94 |
| deepseek-harness | 368 | 152 | 5.91 | 7.28 | 7.37 | 7.71 | 9.51 |
| zcode | 319 | 155 | 5.85 | 7.22 | 7.34 | 7.44 | 9.24 |
| openclaw-reasoning | 396 | 183 | 5.69 | 7.02 | 7.11 | 7.02 | 8.70 |
| kimi-code | 556 | 298 | 5.68 | 6.98 | 7.07 | 7.51 | 9.29 |
| fx | 370 | 138 | 5.56 | 6.79 | 6.84 | 6.92 | 8.50 |
| grok-build | 372 | 150 | 5.48 | 6.72 | 6.75 | 6.98 | 8.62 |
| copilot-cli | 548 | 575 | 4.91 | 5.26 | 5.62 | 5.74 | 6.22 |
| cline | 355 | 211 | 4.64 | 5.26 | 5.31 | 5.29 | 6.00 |

- claude-code compresses best under zstd (10.6x): the harness stores each
  tool result three times (`content`, `stdout`, and `raw_tool_result`). PPMd
  alone is below zstd there, and line dedupe recovers the gap (14.6x).
- cline and copilot-cli compress worst (4.6x and 4.9x with zstd 19, 6.0x and
  6.2x with `tracecodec`).

## By field

`fields.py` attributes bytes on every tenth test trace. "Unmatched" is the
share of a field's bytes that `tracecodec` could not reference. The last
column compresses each field's unmatched lines separately, so the column is an
attribution, not the codec's output.

| field | share of raw bytes | unmatched after line dedupe | share of compressed bytes |
|---|---|---|---|
| reasoning_content | 27.6% | 90.2% | 50.8% |
| content | 42.3% | 28.9% | 25.6% |
| reasoningText | 2.5% | 94.0% | 4.6% |
| command | 4.3% | 58.9% | 3.8% |
| tool_call_id | 1.0% | 96.7% | 2.5% |
| source_call_id | 1.1% | 96.5% | 2.4% |
| message | 2.0% | 48.0% | 2.0% |
| (structure, numbers, booleans) | 8.4% | 36.9% | 1.6% |
| data | 0.1% | 74.7% | 0.5% |
| base64 | 0.1% | 74.7% | 0.5% |
| timestamp | 0.6% | 98.4% | 0.5% |
| new_string | 0.9% | 27.4% | 0.5% |

Model reasoning is 28% of the raw bytes and 51% of the compressed bytes, and
90% of the reasoning bytes match nothing. Tool output (`content`) is 42% of
the raw bytes; line dedupe removes 71% of it. Tool call IDs are random and
take 5%. Structure, numbers, and booleans take 1.6%.

## Tables: Parquet, Iceberg, Vortex

`bench_tables.py` stores one row per step and one header row per trace. Typed
columns hold `trace_id`, `harness`, `model`, `task`, `step_idx`, `source`,
`step_id`, `timestamp`, `model_name`, `message`, `reasoning_content`,
`tool_name`, and `content_type`. Nested objects are compact JSON strings in
`tool_calls_json`, `observation_json`, `metrics_json`, `extra_json`, and
`other_json`. A `keys` column holds the key order, a `style` column the JSON
style, and a `raw` column the whole trace when no style reproduces the bytes.
All 10,000 traces rebuilt byte-exactly; none needed `raw`.

- **Iceberg does not replace Parquet.** An Iceberg table stores its rows in
  Parquet files and adds manifests and a catalog. The Iceberg run holds
  870,508,202 bytes of Parquet and 117,773 bytes of metadata, so the report
  has one sorted table design, not two.
- **Parquet is zstd per page.** Parquet compresses each column in pages of
  about 1 MB. A page cannot reference the copy of a file in the previous
  trace, so Parquet at zstd 19 (6.37x) is below per-trace zstd 19 (6.50x).
- **Sorting helps a table by 11%.** Partitioning by harness and sorting by
  model, task, trace ID, and step gives 7.06x. The same sort on a plain zstd
  stream gives 9.40x.
- **Role as a column works with no extra code and does not matter.** See
  the column sizes below.

| column | compressed bytes | share | bits per row |
|---|---|---|---|
| observation_json | 357,241,643 | 41.05% | 2847.6 |
| reasoning_content | 350,909,194 | 40.32% | 2797.1 |
| tool_calls_json | 93,000,956 | 10.69% | 741.3 |
| extra_json | 37,948,266 | 4.36% | 302.5 |
| message | 15,658,940 | 1.80% | 124.8 |
| metrics_json | 6,345,599 | 0.73% | 50.6 |
| timestamp | 4,056,546 | 0.47% | 32.3 |
| header_json | 3,609,442 | 0.41% | 28.8 |
| step_id | 301,415 | 0.03% | 2.4 |
| step_idx | 266,740 | 0.03% | 2.1 |
| trace_id | 232,727 | 0.03% | 1.9 |
| tool_name | 227,020 | 0.03% | 1.8 |
| keys | 171,207 | 0.02% | 1.4 |
| task | 85,469 | 0.01% | 0.7 |
| source | 51,863 | 0.01% | 0.4 |
| model_name | 40,420 | 0.00% | 0.3 |
| style | 24,660 | 0.00% | 0.2 |
| content_type | 23,606 | 0.00% | 0.2 |
| other_json | 12,225 | 0.00% | 0.1 |
| model | 10,156 | 0.00% | 0.1 |
| harness | 5,031 | 0.00% | 0.0 |
| raw | 3,128 | 0.00% | 0.0 |

A table is the right choice for scanning role, tool name, timestamps, and
token counts without reading text. A table is not the right choice for size.

## History and Braintrust's 200x

ATIF stores each step once. A production tracer stores one span per model
call, and each span repeats the conversation so far. `history.py` rebuilds
the per-call form from every twentieth test trace: one JSON line per agent
step, with all earlier messages as input. The rebuilt spans leave out the
system prompt and the tool schemas, which ATIF does not store, so real spans
repeat more.

| method on per-call spans | compressed bytes | ratio | compress MB/s |
|---|---|---|---|
| zstd-3 | 537,959,014 | 39 | 1552 |
| zstd-19-long | 50,495,932 | 416 | 97 |
| tracecodec-zstd | 36,179,504 | 580 | 44 |
| tracecodec-ppmd | 31,490,501 | 666 | 50 |
| atif zstd-19-long (history removed first) | 45,193,802 | 464 | |
| atif tracecodec-ppmd (history removed first) | 29,320,637 | 716 | |

- History inflates the traces 73.6x (285 MB to 21.0 GB for 490 traces; 10
  traces whose rebuilt form exceeds 512 MB are skipped).
- zstd 19 with the long window reaches 416x on the rebuilt spans, and
  `tracecodec` reaches 666x. Braintrust reports 222x (3 GB to 13.5 MB).
- zstd 3 with the default 8 MB window reaches only 39x: one call's history
  can exceed the window.
- Storing history as references first and then compressing gives 464x with
  zstd 19 long and 716x with `tracecodec`. ATIF is the reference form.
- On ATIF, where history is already gone, the best measured ratios are 9.58x
  per trace and 11.73x per dataset. Braintrust's 19x on older application
  traces is the comparable number, and the dataset here does not reach it.

## The codec

`tracecodec.py` is one file (213 code lines) with `compress(bytes)`,
`decompress(bytes)`, and `build_assets(train_traces, directory)`. It needs
`pyppmd` and `zstandard`.

1. Split the bytes into lines at real newlines and at escaped newlines (the
   two bytes backslash, n) inside JSON strings. The codec never parses JSON,
   so the round trip is exact by construction.
2. Pick the cluster of shared lines by matching line hashes against a router
   (148,432 entries for 222 clusters). A trace needs no label.
3. Replace each run of lines that occurred earlier, in the trace or in the
   cluster, with a reference: literal count, start delta, run length.
4. Compress the references and the remaining lines with PPMd (order 16,
   128 MB), or with zstd 19 long when `backend="zstd"`.

`build_assets` keeps, for each cluster, the lines that occur in two or more
of its train traces. A cluster here is a task.

Speed, said up front: with PPMd the codec decodes at 11 MB/s, about 100 times
slower than zstd (median 34 ms per trace, 99th percentile 347 ms). With the
zstd backend it decodes at 85 MB/s, 14 times slower than zstd, because the
line reassembly is Python. A cold cluster loads in 5–75 ms.

Random access:

- Per trace: decode one trace (median 384 KB).
- One frame per task: decode the frame of the task (mean 28.9 MB, largest
  144 MB). The mean frame takes about 3 seconds with PPMd
  (`tracecodec-corpus`) and about 40 ms with zstd (`frames-zstd-19-long`).
- One zstd stream: decode from the start, on average half of 6.15 GB, about
  3 seconds at 1 GB/s. xz and PPMd streams take minutes.

## Reproduce

    cd reports/trace_compression
    pip install zstandard pyppmd brotli pyarrow "pyiceberg[sql-sqlite]" \
        vortex-data huggingface_hub modal
    export TRACE_DATA=<folder with 80 GB free>
    python fetch.py
    python make_assets.py lines && python make_assets.py lines 0.05
    python make_assets.py zstd
    modal run modal_bench.py::upload
    modal run --detach modal_bench.py::run --run-id <id>
    modal volume get quail-results /trace-compression/<id> <folder>
    TRACE_RESULTS=<folder>/<id> python report.py

`run_all.sh` runs the same benchmarks on one machine in 4–5 hours.

## Known gaps

- Train and test share tasks. A dataset of traces from new repositories gets
  the no-asset ratios until the assets are rebuilt.
- The history spans are rebuilt, not logged.
- I did not run BtrBlocks; Vortex stands in for the design. I did not build
  FSST, ALP, or FastLanes cascades by hand.
- The codecs are Python. A native line reassembly would raise the decode
  speed of the zstd backend; the PPMd speed would not change.
- The 4 MB zstd dictionary uses fixed training parameters, because the
  parameter search returned a 50 KB dictionary.
- The runs created the Modal volume `trace-compression-data` (test shards and
  assets, about 1.3 GB).
