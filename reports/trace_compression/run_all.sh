#!/bin/bash
# Reproduce every number: fetch, build assets from train, then run each benchmark on test.
# Per-trace methods use three worker processes; the fourth core runs the corpus jobs.
# Needs: pip install zstandard pyppmd brotli pyarrow "pyiceberg[sql-sqlite]" vortex-data huggingface_hub
set -euo pipefail
export TRACE_DATA=${TRACE_DATA:-data}
mkdir -p "$TRACE_DATA/results" "$TRACE_DATA/logs"
python fetch.py
python make_assets.py lines
python make_assets.py lines 0.05
python make_assets.py zstd
(
  for method in concat-zstd-3 sorted-zstd-3-long tracecodec-corpus tracecodec-corpus-assets tracecodec-corpus-zstd \
      shred-corpus-zstd frames-zstd-19-long sorted-zstd-19-long sorted-zstd-19-w31 concat-zstd-19-long concat-xz-9e; do
    python bench_corpus.py "$method" >> "$TRACE_DATA/logs/corpus.log" 2>&1
  done
) &
export TRACE_WORKERS=3
for method in tracecodec-ppmd zstd-19 zstd-3 zstd-19-long ppmd-raw tracecodec-zstd tracecodec-ppmd-no-assets \
    tracecodec-ppmd-small-assets shred-ppmd shred-zstd \
    zstd-19-dict-112k zstd-19-dict-1m zstd-19-dict-4m xz-9e brotli-11; do
  python bench.py "$method" >> "$TRACE_DATA/logs/bench.log" 2>&1
done
wait
python history.py 20 >> "$TRACE_DATA/logs/history.log" 2>&1
python fields.py >> "$TRACE_DATA/logs/fields.log" 2>&1
for method in parquet-unsorted-3 parquet-unsorted-19 iceberg-sorted-19 vortex-unsorted-default \
    vortex-unsorted-compact vortex-sorted-compact; do
  python bench_tables.py "$method" >> "$TRACE_DATA/logs/tables.log" 2>&1
done
python report.py
