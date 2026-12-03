---
name: quail-trajectory-audit
description: Audit RL and agent trajectories with Quail, Apache Iceberg, SlateDB caching, 27 SQL audit queries, and 14 hardcoded React/Canvas dashboard components.
---

# RL Trajectory Audit with Quail

Follow the closed-loop workflow from Jiaqi Wang's RL trajectory auditing notes: **Monitor -> Triage -> Stage & Loop Audit -> Root Cause -> Open-Ended Discovery -> Calibrate -> Render Dashboard**. Every rule builds on `skills/quail-trace-queries/SKILL.md` so pure SQL prunes 95%–99% of rows before any GPU call.

## 1. Point at Traces Once

Call `open_traces` (MCP) or `quail-audit open <uri>`. The ingester inspects file layout and first-batch schema, auto-detects the format and grouping columns, shreds only un-watermarked files into partitioned ZSTD Apache Iceberg tables (`runs`, `trajectories`, `steps`, `tool_calls`, `tool_results`), and populates the embedded SlateDB (or WAL SQLite fallback) O(1) trajectory index.

Supported formats:
- **Canonical Iceberg:** queries directly with zero copy.
- **Harbor rollouts (ATIF `agent/trajectory.json` + `result.json`):** groups by `job_id`, `task_name`, `trial_name`, `step_id`.
- **OpenTelemetry / GenAI flat spans:** groups by `trace_id`, orders steps by `start_time_unix_nano`.
- **OpenHands / SWE-Zero & SWE-rebench:** groups by `trajectory_id` and `instance_id`.
- **veRL / GRPO rollouts:** preserves `checkpoint_step`, `group_id`, `mean_entropy`, and `kl_divergence`.
- **Custom Parquet / JSONL:** pass a 10-line `mapping.yaml`; missing optional columns default to `NULL`.

## 2. Run Tier 0 Pure SQL First (0 GPU Tokens)

Run Tier 0 queries through DataFusion before calling any AI function. Snapshot-keyed aggregate caching in SlateDB makes repeat dashboard reads instant.

- **Level-1 Monitoring (`01_monitoring.sql`):**
  - `M1`: reward, `pass@1`, format reward, token quantiles (`p50`/`p90`/`p95`/`p99`/`max`), think ratio, entropy, KL, error rate, loop rate.
  - `M2`: stop-reason and error breakdown by checkpoint.
  - `M3`: plateau and token-bloat detector (`delta_reward <= 0.01` with `>= 15%` token expansion).
  - `M4`: GRPO within-group reward `STDDEV`, zero-advantage share (`all-0` vs `all-1`), and effective policy-gradient batch fraction.
- **Level-2 Priority Triage (`02_triage.sql`):**
  - `T1`: error trajectories.
  - `T2`: length outliers above checkpoint `p95`.
  - `T3`: inefficient winners (`>= 2x` task-median winning search count).
  - `T4`: matched-task `0->1` gain and `1->0` regression checkpoint pairs.
  - `T5`: stratified plateau slices.
- **Zero-GPU Stage, Loop, Infra, and Scoreboard Queries:**
  - `S1`: four-stage token and step allocation (`search_localization`, `planning`, `execution`, `verification`).
  - `L2`: exact, fuzzy, and 2-to-4-step cyclic tool loops using `command_signature_hash`.
  - `L4`: loop trends, wasted token share, and timeout overlap.
  - `R1`: 5-minute wall-clock infrastructure burst correlation across hosts and distinct tasks.
  - `C1`: matched-task before/after intervention scoreboard with early-stop guardrail.

## 3. Gate Every GPU Query with EXPLAIN and SlateDB Cache

Scope Tier 1 and Tier 2 queries to flagged checkpoints or triage slices, inspect `explain_query` first (blocking accidental `Cross Join` or runaway cost), place `LIMIT` inside a `WITH candidates AS (...)` CTE before fused `AI.CLASSIFY` + `CASE WHEN ... THEN AI.EXTRACT_SPAN / AI.MAP END` so Quail derives a `precondition` and skips non-matching rows, and execute through `AuditRunner` so SlateDB strips already-judged `window_sha256` rows before Quail runs.

- **Four-Stage Audits (`03_stages.sql`):** `S2` unbounded search (`AI.IF`), `S3` incomplete planning + locked-in assumption span (`AI.CLASSIFY` + gated `AI.EXTRACT_SPAN`), `S4` whitespace edit thrashing (`AI.CLASSIFY`), `S5` happy-path tests, claimed-without-testing, and verifier shortcuts (`AI.CLASSIFY` + gated `AI.EXTRACT_SPAN`).
- **Loop Audits (`04_loops.sql`):** `L1` token-level loops paired with `mean_entropy` (`AI.IF`), `L3` semantic zero-information-gain tool loops (`AI.IF`).
- **Root-Cause Attribution (`05_root_cause.sql`):** `R2` reasoning-action disconnect (`AI.IF`), `R3` four-bucket classifier (`training_capability`, `data_env_verifier`, `policy_prompt_tool`, `infrastructure`) + verbatim `AI.EXTRACT_SPAN`, `R4` verifier shortcut scoring on winning rollouts (`AI.SCORE`).
- **Cross-Checkpoint Diff (`06_checkpoint_diff.sql`):** `C2` bounded `AI.MAP(..., 80)` behavioral diff on `0->1` and `1->0` pairs.

## 4. Counter Confirmation Bias and Calibrate Judges

- Run `D1` (`'other_new_issue'` -> gated `AI.MAP(..., 24)`) or `D2` (prior-free checkpoint pair contrast) on every major audit to surface unanticipated anomalies outside the predefined taxonomy.
- Read 15–20 positive and negative traces via `fetch_trajectory`, record human verdicts with `record_human_label`, and check `J1` (`TPR >= 0.85`, `TNR >= 0.85`, `F1 >= 0.85`, Cohen's `kappa >= 0.70`) before scaling a judge across full training runs.

## 5. Emit Clean Dashboards Using Hardcoded Components

Export compact summaries (`< 500 KB` gzipped) via `export_dashboard` or `quail-audit open --serve`. Never rewrite trace viewers in ad-hoc HTML. Customize only the `layout` manifest (tab order, title, default filters) or import hardcoded primitives from `plugins/quail-trajectory-audit/ui/src/components`:

- Level 1: `SyncedMetricStrip`, `PlateauAlertBanner`, `InterventionDeltaCard`.
- Level 2: `TriageQueueTable`, `EfficiencyScatterPlot`.
- Core Viewers: `TrajectoryViewer`, `StageTimelineRibbon`, `CheckpointDiffViewer`.
- Diagnostics & HITL: `StageBudgetChart`, `LoopDiagnosticsPanel`, `RootCauseMatrix`, `InfraBurstTimeline`, `OpenDiscoveryClusterView`, `JudgeCalibrationWidget`, `QueryCostBar`.

Follow clean UI rules: show numbers and stage ribbons instead of prose walls, keep `<think>` and tool outputs collapsed until clicked or targeted by an `AI.EXTRACT_SPAN` jump, and link every chart mark to `TrajectoryViewer`.
