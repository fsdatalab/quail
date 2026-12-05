import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { FisheyeTraceView } from "./components/FisheyeTraceView";
import { UnifiedDiffView } from "./components/TrajectoryViewer";
import type {
  CalibrationSummary,
  DashboardBundle,
  FindingItem,
  RolloutIndexRow,
  SqlPreset,
  TrajectoryRecord,
} from "./types";

type StaticDatasetId = "tbench" | "swerebench";

const DATASETS: Record<
  StaticDatasetId,
  { label: string; bundleUrl: string; tracePrefix: string; defaultPreset: string; storageKey: string }
> = {
  tbench: {
    label: "Terminal-Bench 2.1",
    bundleUrl: "/tbench-bundle.json",
    tracePrefix: "/tbench-traces",
    defaultPreset: "failed",
    storageKey: "quail_audit_labels_tbench_v1",
  },
  swerebench: {
    label: "SWE-rebench",
    bundleUrl: "/sample-bundle.json",
    tracePrefix: "/traces",
    defaultPreset: "passed_own_tests_failed_eval",
    storageKey: "quail_audit_explorer_labels_v2",
  },
};

const FINDING_META: Record<string, { label: string; tone: string; color: string }> = {
  resolved: { label: "Passed", tone: "ok", color: "#15803d" },
  partial_verifier_pass: {
    label: "Partial verifier pass",
    tone: "",
    color: "#64748b",
  },
  verifier_failed: {
    label: "Failed verifier tests",
    tone: "",
    color: "#475569",
  },
  infra_invalid: {
    label: "Infra / harness invalid",
    tone: "",
    color: "#94a3b8",
  },
  passed_own_tests_failed_eval: {
    label: "Passed own tests, failed eval",
    tone: "",
    color: "#64748b",
  },
  stuck_in_loop: { label: "Command / wait loop", tone: "", color: "#94a3b8" },
  max_iterations_exhausted: { label: "Hit 100-turn limit", tone: "", color: "#cbd5e1" },
  infra_timeout: { label: "API / infra timeout", tone: "", color: "#e2e8f0" },
  wrong_patch: { label: "Wrong patch", tone: "", color: "#475569" },
};

const FALLBACK_PRESETS: SqlPreset[] = [
  {
    id: "all",
    label: "All Rollouts",
    description: "All rollouts in the current warehouse.",
    sql: "SELECT trajectory_id, task_id, reward, stop_reason, num_steps, total_tokens FROM trajectories;",
  },
  {
    id: "failed",
    label: "Failed Rollouts",
    description: "Rollouts with reward < 0.5.",
    sql: "SELECT trajectory_id, task_id, stop_reason, error_type FROM trajectories WHERE reward < 0.5;",
  },
  {
    id: "paired",
    label: "FAIL vs PASS Same Issue",
    description: "Issues with both a failing and passing rollout.",
    sql: "SELECT a.task_id, a.trajectory_id AS fail_id, b.trajectory_id AS pass_id FROM trajectories a JOIN trajectories b ON a.task_id = b.task_id WHERE a.reward = 0 AND b.reward = 1;",
  },
];

function computeLocalCalibration(
  findings: FindingItem[],
  labels: CalibrationSummary["labels"]
): CalibrationSummary {
  const pred = new Map<string, number>();
  for (const f of findings) {
    if (f.label && f.label !== "resolved") {
      pred.set(f.trajectory_id, 0.9);
    }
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

function buildRolloutsFallback(bundle: DashboardBundle): RolloutIndexRow[] {
  if (bundle.rollouts && bundle.rollouts.length > 0) return bundle.rollouts;
  const sp = bundle.triage.scatter_points;
  const findingByTid = new Map<string, FindingItem>();
  for (const f of bundle.root_cause.findings) {
    if (!findingByTid.has(f.trajectory_id)) findingByTid.set(f.trajectory_id, f);
  }
  const siblingByTid = new Map<string, { id: string; reward: number }>();
  for (const p of bundle.checkpoint_diff.pairs) {
    const a = String(p.traj_a ?? "");
    const b = String(p.traj_b ?? "");
    if (a && b) {
      siblingByTid.set(a, { id: b, reward: Number(p.reward_b ?? 1) });
      siblingByTid.set(b, { id: a, reward: Number(p.reward_a ?? 0) });
    }
  }
  const n = sp.trajectory_id?.length ?? 0;
  const rows: RolloutIndexRow[] = [];
  for (let i = 0; i < n; i++) {
    const tid = sp.trajectory_id[i];
    const reward = sp.reward[i] ?? 0;
    const f = findingByTid.get(tid);
    const sib = siblingByTid.get(tid);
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
      finding_label: f?.label ?? (reward >= 0.5 ? "resolved" : "wrong_patch"),
      finding_query_id: f?.query_id ?? (reward < 0.5 ? "S5" : ""),
      finding_step: f?.step_number ?? null,
      finding_quote: f?.span_text ?? "",
      sibling_trajectory_id: sib?.id ?? null,
      sibling_reward: sib?.reward ?? null,
    });
  }
  return rows;
}

export const App: React.FC = () => {
  const [bundle, setBundle] = useState<DashboardBundle | null>(null);
  const [sampleMode, setSampleMode] = useState<boolean>(false);
  const [datasetId, setDatasetId] = useState<StaticDatasetId>("tbench");
  const [error, setError] = useState<string>("");

  const [activePresetId, setActivePresetId] = useState<string>("failed");
  const [showSql, setShowSql] = useState<boolean>(false);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [sortBy, setSortBy] = useState<"default" | "steps_desc" | "tokens_desc" | "steps_asc">("default");

  const [selectedTid, setSelectedTid] = useState<string | null>(null);
  const [inspectorTab, setInspectorTab] = useState<"transcript" | "patch" | "compare">("transcript");
  const [compareMode, setCompareMode] = useState<"steps" | "patch">("steps");
  const [jumpTargetStep, setJumpTargetStep] = useState<number | null>(null);

  const [trace, setTrace] = useState<TrajectoryRecord | null>(null);
  const [siblingTrace, setSiblingTrace] = useState<TrajectoryRecord | null>(null);
  const [loadingTrace, setLoadingTrace] = useState<boolean>(false);
  const [busyLabel, setBusyLabel] = useState<boolean>(false);

  const traceCacheRef = useRef<Map<string, TrajectoryRecord>>(new Map());
  const liveCheckedRef = useRef<boolean>(false);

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
    return { data, cfg };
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
              setActivePresetId(data.sql_presets?.[0]?.id ?? "all");
            }
            return;
          }
        } catch {
          // Static hosting falls back to bundled real datasets
        }
      }
      try {
        const { data, cfg } = await loadStaticDataset(datasetId);
        if (!cancelled) {
          setBundle(data);
          setSampleMode(true);
          setSelectedTid(null);
          setTrace(null);
          setSiblingTrace(null);
          setSearchQuery("");
          setInspectorTab("transcript");
          setActivePresetId(cfg.defaultPreset);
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

  const allRollouts = useMemo(() => (bundle ? buildRolloutsFallback(bundle) : []), [bundle]);
  const presets = useMemo(
    () => (bundle?.sql_presets && bundle.sql_presets.length > 0 ? bundle.sql_presets : FALLBACK_PRESETS),
    [bundle]
  );

  const labelByTraj = useMemo(() => {
    const map = new Map<string, string>();
    for (const rec of bundle?.calibration.labels ?? []) {
      map.set(rec.trajectory_id, rec.human_label);
    }
    return map;
  }, [bundle?.calibration.labels]);

  const matchesPreset = useCallback((row: RolloutIndexRow, presetId: string): boolean => {
    if (presetId === "all") return true;
    if (presetId === "failed") return row.reward < 0.5;
    if (presetId === "resolved") return row.reward >= 0.5;
    if (presetId === "paired") return Boolean(row.sibling_trajectory_id) && row.reward < 0.5;
    if (presetId === "stuck_in_loop") return row.finding_label === "stuck_in_loop" || row.has_tool_loop;
    return row.finding_label === presetId;
  }, []);

  const countForPreset = useCallback(
    (presetId: string): number => allRollouts.filter((r) => matchesPreset(r, presetId)).length,
    [allRollouts, matchesPreset]
  );

  const filteredRollouts = useMemo(() => {
    let rows = allRollouts.filter((r) => matchesPreset(r, activePresetId));
    if (searchQuery.trim()) {
      const q = searchQuery.trim().toLowerCase();
      rows = rows.filter((r) =>
        `${r.task_id} ${r.repo} ${r.trajectory_id} ${r.finding_label} ${r.finding_quote} ${r.top_repeated_sig}`
          .toLowerCase()
          .includes(q)
      );
    }
    const copy = [...rows];
    if (sortBy === "steps_desc") copy.sort((a, b) => b.num_steps - a.num_steps);
    else if (sortBy === "steps_asc") copy.sort((a, b) => a.num_steps - b.num_steps);
    else if (sortBy === "tokens_desc") copy.sort((a, b) => b.total_tokens - a.total_tokens);
    return copy;
  }, [allRollouts, activePresetId, matchesPreset, searchQuery, sortBy]);

  useEffect(() => {
    if (filteredRollouts.length === 0) {
      setSelectedTid(null);
      return;
    }
    if (!selectedTid || !filteredRollouts.some((r) => r.trajectory_id === selectedTid)) {
      setSelectedTid(filteredRollouts[0].trajectory_id);
    }
  }, [filteredRollouts, selectedTid]);

  const selectedRow = useMemo(
    () => filteredRollouts.find((r) => r.trajectory_id === selectedTid) ?? null,
    [filteredRollouts, selectedTid]
  );

  useEffect(() => {
    if (!selectedRow) {
      setTrace(null);
      setSiblingTrace(null);
      return;
    }
    let alive = true;
    setLoadingTrace(true);
    setJumpTargetStep(null);
    if (activePresetId === "paired" && selectedRow.sibling_trajectory_id) {
      setInspectorTab("compare");
    } else if (inspectorTab === "compare" && !selectedRow.sibling_trajectory_id) {
      setInspectorTab("transcript");
    }
    const loadMain = fetchTrajectory(selectedRow.trajectory_id);
    const loadSib = selectedRow.sibling_trajectory_id
      ? fetchTrajectory(selectedRow.sibling_trajectory_id)
      : Promise.resolve(null);
    Promise.all([loadMain, loadSib]).then(([mainRec, sibRec]) => {
      if (!alive) return;
      setTrace(mainRec);
      setSiblingTrace(sibRec);
      setLoadingTrace(false);
    });
    return () => {
      alive = false;
    };
  }, [selectedRow?.trajectory_id, selectedRow?.sibling_trajectory_id, fetchTrajectory]);

  const handleVote = useCallback(
    async (verdict: "positive" | "negative") => {
      if (!selectedRow) return;
      const queryId = selectedRow.finding_query_id || "S5";
      const tid = selectedRow.trajectory_id;
      setBusyLabel(true);
      try {
        if (!sampleMode) {
          const res = await fetch("/api/labels", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              query_id: queryId,
              item_id: `${queryId}:${tid}`,
              trajectory_id: tid,
              human_label: verdict,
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
          const itemId = `${queryId}:${tid}`;
          const existing = prev.calibration.labels.filter((l) => l.trajectory_id !== tid);
          const nextLabels = [
            ...existing,
            {
              item_id: itemId,
              query_id: queryId,
              trajectory_id: tid,
              human_label: verdict,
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
      } finally {
        setBusyLabel(false);
      }
    },
    [selectedRow, sampleMode, datasetId]
  );

  // Keyboard navigation for fast trace review
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (filteredRollouts.length === 0) return;
      const idx = filteredRollouts.findIndex((r) => r.trajectory_id === selectedTid);
      if (e.key === "ArrowDown" || e.key === "j") {
        e.preventDefault();
        const next = filteredRollouts[Math.min(filteredRollouts.length - 1, Math.max(0, idx + 1))];
        if (next) setSelectedTid(next.trajectory_id);
      } else if (e.key === "ArrowUp" || e.key === "k") {
        e.preventDefault();
        const prev = filteredRollouts[Math.max(0, idx - 1)];
        if (prev) setSelectedTid(prev.trajectory_id);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [filteredRollouts, selectedTid]);

  const jumpToStep = (stepNumber: number) => {
    setInspectorTab("transcript");
    setJumpTargetStep(stepNumber);
  };

  if (error) {
    return <div style={{ padding: 24 }}>Failed to load audit bundle: {error}</div>;
  }
  if (!bundle) {
    return <div style={{ padding: 24, color: "var(--muted)" }}>Loading traces…</div>;
  }

  const activePreset = presets.find((p) => p.id === activePresetId) ?? presets[0];
  const resolvedCount = allRollouts.filter((r) => r.reward >= 0.5).length;
  const passRate = allRollouts.length > 0 ? (resolvedCount / allRollouts.length) * 100 : 0;

  const currentVerdict = selectedRow ? labelByTraj.get(selectedRow.trajectory_id) : undefined;
  const selectedMeta = selectedRow ? FINDING_META[selectedRow.finding_label] : undefined;
  const isVerifierReport = Boolean(trace?.model_patch?.startsWith("--- Terminal-Bench"));

  return (
    <div className="workspace-shell">
      <header className="topbar">
        <div className="topbar-left">
          <div className="topbar-brand">
            <h1>Quail Audit</h1>
          </div>
          {sampleMode && (
            <>
              <div className="topbar-divider" />
              <div className="dataset-switch" data-testid="dataset-switch">
                {(["tbench", "swerebench"] as StaticDatasetId[]).map((id) => (
                  <button
                    key={id}
                    className={`dataset-btn ${datasetId === id ? "active" : ""}`}
                    onClick={() => setDatasetId(id)}
                  >
                    {DATASETS[id].label}
                  </button>
                ))}
              </div>
            </>
          )}
          <div className="topbar-divider" />
          <div className="preset-tabs" role="tablist">
            {presets.map((preset) => (
              <button
                key={preset.id}
                className={`preset-pill ${activePresetId === preset.id ? "active" : ""}`}
                onClick={() => setActivePresetId(preset.id)}
              >
                <span>{preset.label}</span>
                <span className="preset-count">{countForPreset(preset.id)}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="topbar-right">
          <span className="stat-inline">
            <span className="legend-dot" style={{ background: "#15803d", marginRight: 0 }} />
            <strong>{resolvedCount}</strong>/{allRollouts.length} ({passRate.toFixed(0)}%)
          </span>
          <span className="stat-inline" data-testid="calibration-counter">
            <strong>{bundle.calibration.num_labeled}</strong> audited
          </span>
          <button
            className={`btn-sm ${showSql ? "is-active" : ""}`}
            onClick={() => setShowSql((v) => !v)}
            data-testid="toggle-sql-btn"
          >
            {showSql ? "Hide SQL" : "SQL"}
          </button>
        </div>
      </header>

      {showSql && activePreset && (
        <div className="sql-drawer" data-testid="quail-sql-drawer">
          <div className="sql-drawer-head">
            <span>
              <strong>Quail SQL</strong> · {activePreset.description}
            </span>
            <span>
              {filteredRollouts.length} matching · {bundle.kv_backend}
            </span>
          </div>
          <pre>{activePreset.sql}</pre>
        </div>
      )}

      <main className="split-workspace">
        <aside className="list-pane" data-testid="rollout-list-pane">
          <div className="list-controls">
            <input
              className="search-input"
              type="text"
              placeholder={datasetId === "tbench" ? "Filter task…" : "Filter repo or issue…"}
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
            <select
              className="sort-select"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as typeof sortBy)}
            >
              <option value="default">Default</option>
              <option value="steps_desc">Most turns</option>
              <option value="tokens_desc">Most tokens</option>
              <option value="steps_asc">Fewest turns</option>
            </select>
          </div>

          <div className="rollout-list">
            {filteredRollouts.map((row) => {
              const meta = FINDING_META[row.finding_label];
              const isSel = row.trajectory_id === selectedTid;
              const verdict = labelByTraj.get(row.trajectory_id);
              const showFindingLine =
                activePresetId === "all" || activePresetId === "failed" || activePresetId === "paired";
              return (
                <button
                  key={row.trajectory_id}
                  className={`rollout-row ${isSel ? "selected" : ""}`}
                  data-testid="rollout-row"
                  onClick={() => setSelectedTid(row.trajectory_id)}
                >
                  <div className="rollout-row-top">
                    <span className="rollout-task">{row.task_id}</span>
                    <span className={`status-text ${row.reward >= 0.5 ? "ok" : "danger"}`}>
                      {row.reward >= 0.5 ? "PASS" : "FAIL"}
                    </span>
                  </div>
                  {showFindingLine && (
                    <div className="rollout-row-finding">
                      {meta?.label ?? row.finding_label}
                      {row.repo && row.repo.includes("tests") ? ` · ${row.repo}` : ""}
                    </div>
                  )}
                  <div className="rollout-row-meta">
                    <span>
                      {row.num_steps > 0 ? `${row.num_steps}t · ` : ""}
                      {(row.total_tokens / 1000).toFixed(1)}k tok
                      {row.has_tool_loop && row.top_repeated_count >= 3
                        ? ` · loop ×${row.top_repeated_count}`
                        : ""}
                    </span>
                    <span style={{ display: "inline-flex", gap: 6 }}>
                      {verdict && (
                        <span className={`status-text ${verdict === "positive" ? "ok" : "danger"}`}>
                          {verdict === "positive" ? "✓" : "✗"}
                        </span>
                      )}
                      {row.sibling_trajectory_id && (
                        <span className="status-text accent">↔ pair</span>
                      )}
                    </span>
                  </div>
                </button>
              );
            })}
            {filteredRollouts.length === 0 && (
              <div style={{ padding: 20, color: "var(--muted)", textAlign: "center" }}>
                No rollouts match.
              </div>
            )}
          </div>
        </aside>

        <section className="inspector-pane" data-testid="trace-inspector-pane">
          {selectedRow ? (
            <>
              <div className="inspector-header">
                <div className="inspector-header-row">
                  <div className="inspector-title-group">
                    <h2>{selectedRow.task_id}</h2>
                    <span className={`status-text ${selectedRow.reward >= 0.5 ? "ok" : "danger"}`}>
                      {selectedRow.reward >= 0.5 ? "PASS" : "FAIL"}
                    </span>
                    <span className="inspector-sub">
                      {selectedMeta?.label ?? selectedRow.finding_label}
                      {selectedRow.repo && selectedRow.repo.includes("tests") ? ` (${selectedRow.repo})` : ""}
                      {" · "}
                      {trace?.num_steps ?? selectedRow.num_steps} turns ·{" "}
                      {(trace?.total_tokens ?? selectedRow.total_tokens).toLocaleString()} tok
                    </span>
                  </div>

                  {selectedRow.reward < 0.5 && (
                    <div className="inspector-actions" data-testid="inline-audit-bar">
                      {selectedRow.finding_step && (
                        <button
                          className="btn-sm"
                          onClick={() => jumpToStep(selectedRow.finding_step!)}
                        >
                          Jump #{selectedRow.finding_step}
                        </button>
                      )}
                      <button
                        className={`btn-ok ${currentVerdict === "positive" ? "is-active" : ""}`}
                        disabled={busyLabel}
                        onClick={() => handleVote("positive")}
                      >
                        {currentVerdict === "positive" ? "✓ Agreed" : "Agree"}
                      </button>
                      <button
                        className={`btn-danger ${currentVerdict === "negative" ? "is-active" : ""}`}
                        disabled={busyLabel}
                        onClick={() => handleVote("negative")}
                      >
                        {currentVerdict === "negative" ? "✗ False Alarm" : "False Alarm"}
                      </button>
                    </div>
                  )}
                </div>

                <div className="inspector-tabs-row">
                  <div className="underline-tabs">
                    <button
                      className={`tab-btn ${inspectorTab === "transcript" ? "active" : ""}`}
                      onClick={() => setInspectorTab("transcript")}
                    >
                      Transcript ({trace?.steps.length ?? 0})
                    </button>
                    <button
                      className={`tab-btn ${inspectorTab === "patch" ? "active" : ""}`}
                      onClick={() => setInspectorTab("patch")}
                    >
                      {isVerifierReport
                        ? `Verifier (${selectedRow.repo || `${selectedRow.patch_lines}L`})`
                        : `Git Patch (${selectedRow.patch_lines > 0 ? `${selectedRow.patch_lines}L` : "empty"})`}
                    </button>
                    {selectedRow.sibling_trajectory_id && (
                      <button
                        className={`tab-btn ${inspectorTab === "compare" ? "active" : ""}`}
                        onClick={() => setInspectorTab("compare")}
                      >
                        Compare FAIL vs PASS
                      </button>
                    )}
                  </div>

                  {inspectorTab === "compare" && (
                    <div className="timeline-controls" style={{ paddingBottom: 4 }}>
                      <button
                        className={`btn-ghost ${compareMode === "steps" ? "active" : ""}`}
                        onClick={() => setCompareMode("steps")}
                      >
                        Behavior
                      </button>
                      <button
                        className={`btn-ghost ${compareMode === "patch" ? "active" : ""}`}
                        onClick={() => setCompareMode("patch")}
                      >
                        Git Patches
                      </button>
                    </div>
                  )}
                </div>
              </div>

              <div className="inspector-body">
                {loadingTrace && (
                  <div style={{ padding: 20, color: "var(--muted)" }}>
                    Loading trajectory…
                  </div>
                )}

                {!loadingTrace && trace && inspectorTab === "transcript" && (
                  <FisheyeTraceView
                    trace={trace}
                    flaggedStep={selectedRow.finding_step}
                    findingLabel={selectedRow.finding_label}
                    evidenceSnippet={selectedRow.finding_quote}
                    activeQueryId={activePresetId}
                    jumpTargetStep={jumpTargetStep}
                    onJumpHandled={() => setJumpTargetStep(null)}
                    onOpenVerifier={() => setInspectorTab("patch")}
                  />
                )}

                {!loadingTrace && trace && inspectorTab === "patch" && (
                  <UnifiedDiffView patch={trace.model_patch} />
                )}

                {!loadingTrace && trace && siblingTrace && inspectorTab === "compare" && (
                  <div className="grid-2">
                    {[
                      trace.reward < 0.5 ? trace : siblingTrace,
                      trace.reward < 0.5 ? siblingTrace : trace,
                    ].map((rec) => (
                      <div
                        key={rec.trajectory_id}
                        className={`compare-col ${rec.reward >= 0.5 ? "pass" : "fail"}`}
                      >
                        <div
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "baseline",
                            marginBottom: 10,
                          }}
                        >
                          <span className={`status-text ${rec.reward >= 0.5 ? "ok" : "danger"}`}>
                            {rec.reward >= 0.5 ? "PASSED EVAL" : "FAILED EVAL"}
                          </span>
                          <span style={{ fontSize: 11.5, color: "var(--muted)", fontFamily: "var(--mono)" }}>
                            {rec.num_steps}t · {(rec.total_tokens / 1000).toFixed(1)}k tok
                          </span>
                        </div>
                        {compareMode === "patch" ? (
                          <UnifiedDiffView patch={rec.model_patch} />
                        ) : (
                          <FisheyeTraceView trace={rec} />
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          ) : (
            <div style={{ padding: 28, color: "var(--muted)" }}>
              Select a rollout from the left list.
            </div>
          )}
        </section>
      </main>
    </div>
  );
};
