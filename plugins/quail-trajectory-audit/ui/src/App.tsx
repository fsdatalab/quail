import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CheckpointDiffViewer,
  EfficiencyScatterPlot,
  InfraBurstTimeline,
  InterventionDeltaCard,
  JudgeCalibrationWidget,
  LoopDiagnosticsPanel,
  OpenDiscoveryClusterView,
  PlateauAlertBanner,
  QueryCostBar,
  RootCauseMatrix,
  StageBudgetChart,
  SyncedMetricStrip,
  TrajectoryViewer,
  TriageQueueTable,
} from "./components";
import type {
  CalibrationSummary,
  DashboardBundle,
  FindingItem,
  RolloutIndexRow,
  TrajectoryRecord,
} from "./types";

type StaticDatasetId = "tbench" | "swerebench";
type AuditTab = "overview" | "triage" | "diagnostics" | "diff" | "calibration";

const DATASETS: Record<
  StaticDatasetId,
  { label: string; bundleUrl: string; tracePrefix: string; storageKey: string }
> = {
  tbench: {
    label: "Terminal-Bench 2.1",
    bundleUrl: "/tbench-bundle.json",
    tracePrefix: "/tbench-traces",
    storageKey: "quail_audit_labels_tbench_v1",
  },
  swerebench: {
    label: "SWE-rebench",
    bundleUrl: "/sample-bundle.json",
    tracePrefix: "/traces",
    storageKey: "quail_audit_explorer_labels_v2",
  },
};

const LABEL_COPY: Record<string, { title: string; bucket: string }> = {
  partial_verifier_pass: { title: "Partial verifier pass", bucket: "data_env_verifier" },
  verifier_failed: { title: "Failed verifier tests", bucket: "data_env_verifier" },
  passed_own_tests_failed_eval: { title: "Passed own tests, failed eval", bucket: "data_env_verifier" },
  stuck_in_loop: { title: "Command / wait loop", bucket: "policy_prompt_tool" },
  max_iterations_exhausted: { title: "Hit turn limit", bucket: "training_capability" },
  infra_invalid: { title: "Infra / harness invalid", bucket: "infrastructure" },
  infra_timeout: { title: "API / infra timeout", bucket: "infrastructure" },
  wrong_patch: { title: "Wrong patch", bucket: "training_capability" },
};

function labelTitle(label: string): string {
  return LABEL_COPY[label]?.title ?? label.replace(/_/g, " ");
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function computeLocalCalibration(
  findings: FindingItem[],
  labels: CalibrationSummary["labels"]
): CalibrationSummary {
  const pred = new Map<string, number>();
  for (const finding of findings) {
    if (finding.label && finding.label !== "resolved") pred.set(finding.trajectory_id, 0.9);
  }
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (const rec of labels) {
    const humanPos = ["true", "1", "yes", "positive"].includes(rec.human_label.toLowerCase());
    const judgePos = pred.has(rec.trajectory_id) || rec.query_id !== "";
    if (humanPos && judgePos) tp += 1;
    else if (!humanPos && judgePos) fp += 1;
    else if (!humanPos && !judgePos) tn += 1;
    else fn += 1;
  }
  const total = tp + fp + tn + fn;
  const tpr = tp + fn > 0 ? tp / (tp + fn) : 0;
  const tnr = tn + fp > 0 ? tn / (tn + fp) : 0;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const f1 = precision + tpr > 0 ? (2 * precision * tpr) / (precision + tpr) : 0;
  const observed = total > 0 ? (tp + tn) / total : 0;
  const pYes = total > 0 ? ((tp + fp) / total) * ((tp + fn) / total) : 0;
  const pNo = total > 0 ? ((tn + fn) / total) * ((tn + fp) / total) : 0;
  const expected = pYes + pNo;
  const kappa = 1 - expected > 1e-12 ? (observed - expected) / (1 - expected) : 0;
  return {
    num_labeled: labels.length,
    tp,
    fp,
    tn,
    fn,
    tpr,
    tnr,
    precision,
    f1,
    cohen_kappa: kappa,
    ece: 0,
    labels: labels.slice(-200),
  };
}

function buildRollouts(bundle: DashboardBundle): RolloutIndexRow[] {
  if (bundle.rollouts && bundle.rollouts.length > 0) return bundle.rollouts;
  const sp = bundle.triage.scatter_points;
  const findingByTid = new Map<string, FindingItem>();
  for (const finding of bundle.root_cause.findings) {
    if (!findingByTid.has(finding.trajectory_id)) findingByTid.set(finding.trajectory_id, finding);
  }
  const n = sp.trajectory_id?.length ?? 0;
  const rows: RolloutIndexRow[] = [];
  for (let i = 0; i < n; i++) {
    const tid = sp.trajectory_id[i];
    const reward = sp.reward[i] ?? 0;
    const finding = findingByTid.get(tid);
    rows.push({
      trajectory_id: tid,
      task_id: sp.task_id?.[i] ?? tid,
      repo: sp.repo?.[i] ?? "",
      reward,
      stop_reason: sp.error_type[i] ? String(sp.error_type[i]) : "submit",
      error_type: sp.error_type[i] ?? null,
      pred_passes_gen_tests: null,
      num_steps: 0,
      total_tokens: sp.total_tokens[i] ?? 0,
      num_search_calls: sp.num_search_calls[i] ?? 0,
      has_tool_loop: Boolean(sp.has_tool_loop[i]),
      top_repeated_sig: "",
      top_repeated_count: 0,
      has_patch: false,
      patch_lines: 0,
      finding_label: finding?.label ?? (reward >= 0.5 ? "resolved" : "wrong_patch"),
      finding_query_id: finding?.query_id ?? "",
      finding_step: finding?.step_number ?? null,
      finding_quote: finding?.span_text ?? "",
      sibling_trajectory_id: null,
      sibling_reward: null,
    });
  }
  return rows;
}

function withDerivedAudit(bundle: DashboardBundle): DashboardBundle {
  const rollouts = buildRollouts(bundle);
  const findings = bundle.root_cause.findings;
  let matrix = bundle.root_cause.matrix;
  if (matrix.length === 0) {
    const groups = new Map<string, { count: number; quote: string; tid: string }>();
    const quoteByTid = new Map(findings.map((finding) => [finding.trajectory_id, finding.span_text]));
    const source = rollouts
      .filter((row) => row.reward < 0.5 && row.finding_label && row.finding_label !== "resolved")
      .map((row) => ({
        label: row.finding_label,
        quote: row.finding_quote || quoteByTid.get(row.trajectory_id) || "",
        tid: row.trajectory_id,
      }));
    for (const item of source) {
      const existing = groups.get(item.label) ?? { count: 0, quote: item.quote, tid: item.tid };
      existing.count += 1;
      if (!existing.quote && item.quote) {
        existing.quote = item.quote;
        existing.tid = item.tid;
      }
      groups.set(item.label, existing);
    }
    matrix = Array.from(groups.entries())
      .map(([label, group]) => ({
        behavior: labelTitle(label),
        bucket: LABEL_COPY[label]?.bucket ?? "training_capability",
        count: group.count,
        sample_quote: group.quote,
        sample_trajectory_id: group.tid,
      }))
      .sort((a, b) => b.count - a.count);
  }

  let clusters = bundle.discovery.clusters;
  if (clusters.length === 0) {
    const byLabel = new Map<string, string[]>();
    for (const row of rollouts) {
      if (row.reward >= 0.5 || row.finding_label === "resolved") continue;
      const list = byLabel.get(row.finding_label) ?? [];
      list.push(row.trajectory_id);
      byLabel.set(row.finding_label, list);
    }
    clusters = Array.from(byLabel.entries())
      .map(([label, ids]) => ({ label: labelTitle(label), count: ids.length, trajectory_ids: ids.slice(0, 8) }))
      .sort((a, b) => b.count - a.count);
  }

  let toolLoops = bundle.loops.tool_loops;
  if (toolLoops.length === 0) {
    toolLoops = rollouts
      .filter((row) => row.top_repeated_count >= 3 && row.top_repeated_sig)
      .map((row) => ({
        trajectory_id: row.trajectory_id,
        task_id: row.task_id,
        command_signature: row.top_repeated_sig,
        repeat_count: row.top_repeated_count,
        loop_kind: "repeated_command",
      }));
  }

  return {
    ...bundle,
    rollouts,
    root_cause: { ...bundle.root_cause, matrix },
    discovery: { clusters },
    loops: { ...bundle.loops, tool_loops: toolLoops },
  };
}

export const App: React.FC = () => {
  const [bundle, setBundle] = useState<DashboardBundle | null>(null);
  const [sampleMode, setSampleMode] = useState(false);
  const [datasetId, setDatasetId] = useState<StaticDatasetId>("tbench");
  const [error, setError] = useState("");
  const [activeTab, setActiveTab] = useState<AuditTab>("overview");
  const [stepRange, setStepRange] = useState<[number, number] | null>(null);
  const [openTrace, setOpenTrace] = useState<TrajectoryRecord | null>(null);
  const [traceLoading, setTraceLoading] = useState(false);
  const [selectedPair, setSelectedPair] = useState<[string, string] | null>(null);
  const [showQueries, setShowQueries] = useState(false);
  const traceCacheRef = useRef<Map<string, TrajectoryRecord>>(new Map());
  const liveCheckedRef = useRef(false);

  const loadStaticDataset = useCallback(async (id: StaticDatasetId) => {
    const cfg = DATASETS[id];
    const res = await fetch(cfg.bundleUrl);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = (await res.json()) as DashboardBundle;
    try {
      const saved = window.localStorage.getItem(cfg.storageKey);
      if (saved) {
        const parsed = JSON.parse(saved) as CalibrationSummary["labels"];
        data.calibration = computeLocalCalibration(data.root_cause.findings, parsed);
      }
    } catch {
      // Ignore storage read errors
    }
    return data;
  }, []);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      if (!liveCheckedRef.current) {
        liveCheckedRef.current = true;
        try {
          const res = await fetch("/api/bundle");
          const ct = res.headers.get("content-type") ?? "";
          if (res.ok && ct.includes("application/json")) {
            const data = (await res.json()) as DashboardBundle;
            if (!cancelled) {
              setBundle(data);
              setSampleMode(false);
            }
            return;
          }
        } catch {
          // Static hosting falls back to bundled datasets
        }
      }
      try {
        const data = await loadStaticDataset(datasetId);
        if (!cancelled) {
          setBundle(data);
          setSampleMode(true);
          setOpenTrace(null);
          setSelectedPair(null);
          setActiveTab("overview");
        }
      } catch (err) {
        if (!cancelled) setError(String(err));
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, [datasetId, loadStaticDataset]);

  const audit = useMemo(() => (bundle ? withDerivedAudit(bundle) : null), [bundle]);

  const fetchTrajectory = useCallback(
    async (trajectoryId: string): Promise<TrajectoryRecord | null> => {
      const cacheKey = `${sampleMode ? datasetId : "live"}:${trajectoryId}`;
      const cached = traceCacheRef.current.get(cacheKey);
      if (cached) return cached;
      if (!sampleMode) {
        try {
          const res = await fetch(`/api/trajectory/${encodeURIComponent(trajectoryId)}`);
          const ct = res.headers.get("content-type") ?? "";
          if (res.ok && ct.includes("application/json")) {
            const rec = (await res.json()) as TrajectoryRecord;
            traceCacheRef.current.set(cacheKey, rec);
            return rec;
          }
        } catch {
          // Fall back to static trace JSON
        }
      }
      try {
        const prefix = DATASETS[datasetId].tracePrefix;
        const res = await fetch(`${prefix}/${encodeURIComponent(trajectoryId)}.json`);
        if (!res.ok) return null;
        const rec = (await res.json()) as TrajectoryRecord;
        traceCacheRef.current.set(cacheKey, rec);
        return rec;
      } catch {
        return null;
      }
    },
    [sampleMode, datasetId]
  );

  const openTrajectory = useCallback(
    async (trajectoryId: string) => {
      setTraceLoading(true);
      setOpenTrace(null);
      const rec = await fetchTrajectory(trajectoryId);
      setOpenTrace(rec);
      setTraceLoading(false);
    },
    [fetchTrajectory]
  );

  const handleSubmitLabel = useCallback(
    async (queryId: string, trajectoryId: string, humanLabel: "positive" | "negative") => {
      if (!sampleMode) {
        const res = await fetch("/api/labels", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query_id: queryId,
            item_id: `${queryId}:${trajectoryId}`,
            trajectory_id: trajectoryId,
            human_label: humanLabel,
          }),
        });
        if (res.ok) {
          const updated = (await res.json()) as CalibrationSummary;
          setBundle((prev) => (prev ? { ...prev, calibration: updated } : prev));
        }
        return;
      }
      const storageKey = DATASETS[datasetId].storageKey;
      setBundle((prev) => {
        if (!prev) return prev;
        const existing = prev.calibration.labels.filter((label) => label.trajectory_id !== trajectoryId);
        const nextLabels = [
          ...existing,
          {
            item_id: `${queryId}:${trajectoryId}`,
            query_id: queryId,
            trajectory_id: trajectoryId,
            human_label: humanLabel,
            notes: "",
            labeled_at: new Date().toISOString(),
          },
        ];
        try {
          window.localStorage.setItem(storageKey, JSON.stringify(nextLabels));
        } catch {
          // Ignore storage write errors
        }
        return {
          ...prev,
          calibration: computeLocalCalibration(prev.root_cause.findings, nextLabels),
        };
      });
    },
    [sampleMode, datasetId]
  );

  if (error) return <div className="app-shell">Failed to load audit bundle: {error}</div>;
  if (!audit) return <div className="app-shell">Loading audit…</div>;

  const rollouts = audit.rollouts ?? [];
  const passed = rollouts.filter((row) => row.reward >= 0.5);
  const failed = rollouts.filter((row) => row.reward < 0.5);
  const passRate = rollouts.length > 0 ? (passed.length / rollouts.length) * 100 : 0;
  const loopCount = rollouts.filter((row) => row.has_tool_loop || row.finding_label === "stuck_in_loop").length;
  const passTokens = median(passed.map((row) => row.total_tokens).filter((n) => n > 0));
  const failTokens = median(failed.map((row) => row.total_tokens).filter((n) => n > 0));
  const hasTrainingCurve = audit.monitoring.timeseries.length > 0;
  const hasPairs = audit.checkpoint_diff.pairs.length > 0;
  const modes = new Map<string, { count: number; quote: string; tid: string }>();
  for (const row of failed) {
    const key = row.finding_label || "wrong_patch";
    const existing = modes.get(key) ?? { count: 0, quote: row.finding_quote, tid: row.trajectory_id };
    existing.count += 1;
    if (!existing.quote && row.finding_quote) {
      existing.quote = row.finding_quote;
      existing.tid = row.trajectory_id;
    }
    modes.set(key, existing);
  }
  const modeRows = Array.from(modes.entries()).sort((a, b) => b[1].count - a[1].count);
  const tabs: Array<{ id: AuditTab; label: string }> = [
    { id: "overview", label: "Overview" },
    { id: "triage", label: "Triage" },
    { id: "diagnostics", label: "Causes" },
    ...(hasPairs ? [{ id: "diff" as const, label: "Compare" }] : []),
    { id: "calibration", label: "Calibrate" },
  ];

  return (
    <div className="app-shell" data-testid="audit-shell">
      <header className="top-bar">
        <div className="title-row">
          <div className="title-main">
            <h1>Quail Audit</h1>
            {sampleMode && (
              <div className="dataset-switch" data-testid="dataset-switch">
                {(Object.keys(DATASETS) as StaticDatasetId[]).map((id) => (
                  <button
                    key={id}
                    className={`dataset-btn ${datasetId === id ? "active" : ""}`}
                    onClick={() => setDatasetId(id)}
                  >
                    {DATASETS[id].label}
                  </button>
                ))}
              </div>
            )}
            <span className="meta-pill accent">{audit.meta.run_id}</span>
          </div>
          <div className="subtitle-row">
            <span>
              {audit.meta.num_trajectories.toLocaleString()} rollouts · {audit.meta.num_steps.toLocaleString()} turns
              {passRate > 0 ? ` · ${passRate.toFixed(0)}% passed` : ""}
            </span>
          </div>
        </div>
        <nav className="tab-strip" data-testid="audit-tabs">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              className={`tab-btn ${activeTab === tab.id ? "active" : ""}`}
              onClick={() => setActiveTab(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </nav>
      </header>

      {activeTab === "overview" && (
        <>
          <div className="card" data-testid="failure-modes">
            <div className="card-header">
              <div className="card-title-block">
                <h2 className="card-title">What failed</h2>
                <p className="card-subtitle">
                  Pass rate and the failure modes in the cohort. Open a trace from the mode that should be fixed first.
                </p>
              </div>
            </div>
            <div className="kpi-strip" style={{ marginBottom: 14 }}>
              <div className="kpi-box">
                <div className="kpi-label">Pass rate</div>
                <div className="kpi-val" style={{ color: "#15803d" }}>
                  {passRate.toFixed(0)}%
                </div>
                <div className="kpi-sub">
                  {passed.length} of {rollouts.length} passed
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-label">Failures</div>
                <div className="kpi-val" style={{ color: "#dc2626" }}>
                  {failed.length}
                </div>
                <div className="kpi-sub">{modeRows.length} distinct modes</div>
              </div>
              <div className="kpi-box">
                <div className="kpi-label">Repeated commands</div>
                <div className="kpi-val" style={{ color: "#d97706" }}>
                  {loopCount}
                </div>
                <div className="kpi-sub">Rollouts with a repeated tool call</div>
              </div>
              <div className="kpi-box">
                <div className="kpi-label">Median tokens</div>
                <div className="kpi-val">{failTokens > 0 ? `${(failTokens / 1000).toFixed(1)}k` : "—"}</div>
                <div className="kpi-sub">
                  Failures
                  {passTokens > 0 ? ` · passes ${(passTokens / 1000).toFixed(1)}k` : ""}
                </div>
              </div>
            </div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Failure mode</th>
                  <th>Count</th>
                  <th>Evidence</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {modeRows.map(([label, group]) => (
                  <tr key={label} className="clickable" onClick={() => void openTrajectory(group.tid)}>
                    <td style={{ fontWeight: 600 }}>{labelTitle(label)}</td>
                    <td>{group.count}</td>
                    <td style={{ fontFamily: "var(--mono)", fontSize: 12 }}>{group.quote.slice(0, 110)}</td>
                    <td style={{ textAlign: "right" }}>
                      <button
                        className="btn-sm"
                        data-testid="open-sample-trace"
                        onClick={(event) => {
                          event.stopPropagation();
                          void openTrajectory(group.tid);
                        }}
                      >
                        Open trace
                      </button>
                    </td>
                  </tr>
                ))}
                {modeRows.length === 0 && (
                  <tr>
                    <td colSpan={4} style={{ color: "var(--muted)" }}>
                      No failed rollouts in the cohort.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          {hasTrainingCurve && (
            <>
              <PlateauAlertBanner
                bundle={audit}
                plateaus={audit.monitoring.plateaus}
                grpo={audit.monitoring.grpo}
                onJumpRange={setStepRange}
                onNavigateTab={(tab) => setActiveTab(tab as AuditTab)}
                onSelectTrajectory={(id) => void openTrajectory(id)}
              />
              <SyncedMetricStrip
                timeseries={audit.monitoring.timeseries}
                grpo={audit.monitoring.grpo}
                stepRange={stepRange}
                onSelectRange={setStepRange}
              />
            </>
          )}

          {audit.checkpoint_diff.scoreboard.length > 0 && (
            <InterventionDeltaCard scoreboard={audit.checkpoint_diff.scoreboard} />
          )}

          <EfficiencyScatterPlot
            points={audit.triage.scatter_points}
            stepRange={stepRange}
            onSelectTrajectory={(id) => void openTrajectory(id)}
          />

          {(audit.sql_presets?.length ?? 0) > 0 && (
            <div className="card">
              <div className="card-header">
                <div className="card-title-block">
                  <h2 className="card-title">Queries behind the counts</h2>
                  <p className="card-subtitle">
                    Tier 0 SQL selects the cohort. AI functions run only on the rows a query keeps.
                  </p>
                </div>
                <button className="btn-sm" onClick={() => setShowQueries((value) => !value)}>
                  {showQueries ? "Hide SQL" : "Show SQL"}
                </button>
              </div>
              {showQueries &&
                audit.sql_presets?.map((preset) => (
                  <div key={preset.id} style={{ marginBottom: 12 }}>
                    <strong>{preset.label}</strong>
                    <div style={{ color: "var(--muted)", fontSize: 12.5 }}>{preset.description}</div>
                    <pre className="sql-block">{preset.sql}</pre>
                  </div>
                ))}
            </div>
          )}
        </>
      )}

      {activeTab === "triage" && (
        <TriageQueueTable
          errors={audit.triage.errors}
          longOutliers={audit.triage.long_outliers}
          inefficientWinners={audit.triage.inefficient_winners}
          flips={audit.triage.flips}
          novelClusters={audit.discovery.clusters}
          stepRange={stepRange}
          onSelectTrajectory={(id) => void openTrajectory(id)}
          onSelectPair={(a, b) => {
            setSelectedPair([a, b]);
            setActiveTab("diff");
          }}
        />
      )}

      {activeTab === "diagnostics" && (
        <>
          <RootCauseMatrix
            matrix={audit.root_cause.matrix}
            onSelectTrajectory={(id) => void openTrajectory(id)}
          />
          {audit.stages.budget.length > 0 && <StageBudgetChart budget={audit.stages.budget} />}
          <LoopDiagnosticsPanel
            toolLoops={audit.loops.tool_loops}
            trends={audit.loops.trends}
            onSelectTrajectory={(id) => void openTrajectory(id)}
          />
          {audit.root_cause.infra_bursts.length > 0 && (
            <InfraBurstTimeline bursts={audit.root_cause.infra_bursts} />
          )}
          <OpenDiscoveryClusterView
            clusters={audit.discovery.clusters}
            onSelectTrajectory={(id) => void openTrajectory(id)}
          />
        </>
      )}

      {activeTab === "diff" && hasPairs && (
        <>
          {audit.checkpoint_diff.scoreboard.length > 0 && (
            <InterventionDeltaCard scoreboard={audit.checkpoint_diff.scoreboard} />
          )}
          <CheckpointDiffViewer
            pairs={audit.checkpoint_diff.pairs}
            selectedPair={selectedPair}
            onSelectPair={setSelectedPair}
            fetchTrajectory={fetchTrajectory}
          />
        </>
      )}

      {activeTab === "calibration" && (
        <JudgeCalibrationWidget
          calibration={audit.calibration}
          candidates={audit.root_cause.findings}
          onSubmitLabel={handleSubmitLabel}
          onSelectTrajectory={(id) => void openTrajectory(id)}
          fetchTrajectory={fetchTrajectory}
        />
      )}

      {audit.query_costs.length > 0 && (
        <QueryCostBar
          costs={audit.query_costs}
          kvBackend={audit.kv_backend}
          source={audit.meta.dataset_source}
        />
      )}

      <TrajectoryViewer
        trajectory={openTrace}
        findings={audit.root_cause.findings}
        loading={traceLoading}
        onClose={() => setOpenTrace(null)}
        onSubmitLabel={handleSubmitLabel}
      />
    </div>
  );
};
