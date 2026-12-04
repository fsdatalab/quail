import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { StageTimelineRibbon } from "./components/StageTimelineRibbon";
import { StepCard, UnifiedDiffView } from "./components/TrajectoryViewer";
import type {
  CalibrationSummary,
  DashboardBundle,
  FindingItem,
  RolloutIndexRow,
  SqlPreset,
  TrajectoryRecord,
} from "./types";

const LOCAL_LABELS_KEY = "quail_audit_explorer_labels_v2";

const FINDING_META: Record<string, { label: string; tone: string; color: string }> = {
  resolved: { label: "Resolved", tone: "ok", color: "#16a34a" },
  passed_own_tests_failed_eval: {
    label: "Passed own tests, failed eval",
    tone: "warn",
    color: "#d97706",
  },
  stuck_in_loop: { label: "Stuck in tool loop", tone: "danger", color: "#ea580c" },
  max_iterations_exhausted: { label: "Hit 100-turn limit", tone: "danger", color: "#dc2626" },
  infra_timeout: { label: "API / infra timeout", tone: "purple", color: "#7c3aed" },
  wrong_patch: { label: "Wrong patch", tone: "", color: "#64748b" },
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
  const [error, setError] = useState<string>("");

  const [activePresetId, setActivePresetId] = useState<string>("passed_own_tests_failed_eval");
  const [showSql, setShowSql] = useState<boolean>(false);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [sortBy, setSortBy] = useState<"default" | "steps_desc" | "tokens_desc" | "steps_asc">("default");

  const [selectedTid, setSelectedTid] = useState<string | null>(null);
  const [inspectorTab, setInspectorTab] = useState<"transcript" | "patch" | "compare">("transcript");
  const [stepFilter, setStepFilter] = useState<"all" | "errors" | "edits_tests">("all");
  const [compareMode, setCompareMode] = useState<"patch" | "steps">("patch");
  const [activeStep, setActiveStep] = useState<number | null>(null);
  const [showProblem, setShowProblem] = useState<boolean>(false);

  const [trace, setTrace] = useState<TrajectoryRecord | null>(null);
  const [siblingTrace, setSiblingTrace] = useState<TrajectoryRecord | null>(null);
  const [loadingTrace, setLoadingTrace] = useState<boolean>(false);
  const [busyLabel, setBusyLabel] = useState<boolean>(false);

  const traceCacheRef = useRef<Map<string, TrajectoryRecord>>(new Map());
  const transcriptRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const res = await fetch("/api/bundle");
        const ct = res.headers.get("content-type") ?? "";
        if (res.ok && ct.includes("application/json")) {
          const data = (await res.json()) as DashboardBundle;
          if (!cancelled) {
            setBundle(data);
            setSampleMode(false);
            if (!data.sql_presets) setActivePresetId("all");
          }
          return;
        }
      } catch {
        // Static hosting falls back to real SWE-rebench sample cohort
      }
      try {
        const res = await fetch("/sample-bundle.json");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = (await res.json()) as DashboardBundle;
        try {
          const saved = window.localStorage.getItem(LOCAL_LABELS_KEY);
          if (saved) {
            const parsed = JSON.parse(saved) as CalibrationSummary["labels"];
            data.calibration = computeLocalCalibration(data.root_cause.findings, parsed);
          }
        } catch {
          // Ignore storage read errors
        }
        if (!cancelled) {
          setBundle(data);
          setSampleMode(true);
        }
      } catch (err) {
        if (!cancelled) setError(String(err));
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const fetchTrajectory = useCallback(
    async (trajectoryId: string): Promise<TrajectoryRecord | null> => {
      const cached = traceCacheRef.current.get(trajectoryId);
      if (cached) return cached;
      if (!sampleMode) {
        try {
          const res = await fetch(`/api/trajectory/${encodeURIComponent(trajectoryId)}`);
          const ct = res.headers.get("content-type") ?? "";
          if (res.ok && ct.includes("application/json")) {
            const rec = (await res.json()) as TrajectoryRecord;
            traceCacheRef.current.set(trajectoryId, rec);
            return rec;
          }
        } catch {
          // Fall back to static trace JSON
        }
      }
      try {
        const res = await fetch(`/traces/${encodeURIComponent(trajectoryId)}.json`);
        if (!res.ok) return null;
        const rec = (await res.json()) as TrajectoryRecord;
        traceCacheRef.current.set(trajectoryId, rec);
        return rec;
      } catch {
        return null;
      }
    },
    [sampleMode]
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

  const countForPreset = useCallback(
    (presetId: string): number => {
      if (presetId === "all") return allRollouts.length;
      if (presetId === "failed") return allRollouts.filter((r) => r.reward < 0.5).length;
      if (presetId === "paired") {
        return allRollouts.filter((r) => r.sibling_trajectory_id && r.reward < 0.5).length;
      }
      return allRollouts.filter((r) => r.finding_label === presetId).length;
    },
    [allRollouts]
  );

  const filteredRollouts = useMemo(() => {
    let rows = allRollouts;
    if (activePresetId === "failed") {
      rows = rows.filter((r) => r.reward < 0.5);
    } else if (activePresetId === "paired") {
      rows = rows.filter((r) => Boolean(r.sibling_trajectory_id) && r.reward < 0.5);
    } else if (activePresetId !== "all") {
      rows = rows.filter((r) => r.finding_label === activePresetId);
    }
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
  }, [allRollouts, activePresetId, searchQuery, sortBy]);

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
    setActiveStep(selectedRow.finding_step ?? null);
    setShowProblem(false);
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
            window.localStorage.setItem(LOCAL_LABELS_KEY, JSON.stringify(nextLabels));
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
    [selectedRow, sampleMode]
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
    setStepFilter("all");
    setActiveStep(stepNumber);
    requestAnimationFrame(() => {
      const el = transcriptRef.current?.querySelector(`[data-step="${stepNumber}"]`);
      el?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  };

  const visibleSteps = useMemo(() => {
    const steps = trace?.steps ?? [];
    if (stepFilter === "errors") {
      return steps.filter((s) => s.tool_calls.some((c) => c.is_error || (c.exit_code ?? 0) !== 0));
    }
    if (stepFilter === "edits_tests") {
      return steps.filter((s) => s.stage_hint === "execute" || s.stage_hint === "verify");
    }
    return steps;
  }, [trace, stepFilter]);

  if (error) {
    return <div style={{ padding: 24 }}>Failed to load audit bundle: {error}</div>;
  }
  if (!bundle) {
    return <div style={{ padding: 24, color: "var(--muted)" }}>Loading real SWE-rebench traces…</div>;
  }

  const activePreset = presets.find((p) => p.id === activePresetId) ?? presets[0];
  const resolvedCount = allRollouts.filter((r) => r.reward >= 0.5).length;
  const failedCount = allRollouts.length - resolvedCount;
  const passRate = allRollouts.length > 0 ? (resolvedCount / allRollouts.length) * 100 : 0;

  const breakdownSegments = [
    "resolved",
    "passed_own_tests_failed_eval",
    "stuck_in_loop",
    "max_iterations_exhausted",
    "infra_timeout",
    "wrong_patch",
  ]
    .map((key) => ({
      key,
      count: allRollouts.filter((r) => r.finding_label === key).length,
      meta: FINDING_META[key],
    }))
    .filter((s) => s.count > 0);

  const currentVerdict = selectedRow ? labelByTraj.get(selectedRow.trajectory_id) : undefined;
  const selectedMeta = selectedRow ? FINDING_META[selectedRow.finding_label] : undefined;

  return (
    <div className="workspace-shell">
      <header className="topbar">
        <div className="topbar-brand">
          <h1>Quail Trajectory Audit</h1>
          <span className="meta-pill">{bundle.meta.run_id}</span>
        </div>
        <div className="topbar-stats">
          <span className="stat-chip">
            <span className="legend-dot" style={{ background: "#16a34a", marginRight: 0 }} />
            <strong>{resolvedCount}</strong> resolved ({passRate.toFixed(1)}%)
          </span>
          <span className="stat-chip">
            <span className="legend-dot" style={{ background: "#dc2626", marginRight: 0 }} />
            <strong>{failedCount}</strong> failed
          </span>
          <span className="stat-chip" data-testid="calibration-counter">
            Audit: <strong>{bundle.calibration.num_labeled}</strong> labeled
            {bundle.calibration.num_labeled > 0
              ? ` · ${(bundle.calibration.precision * 100).toFixed(0)}% agree`
              : ""}
          </span>
        </div>
      </header>

      <section className="question-bar">
        <div className="preset-row">
          <div className="preset-pills" role="tablist">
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
          <button
            className="btn-sm"
            onClick={() => setShowSql((v) => !v)}
            data-testid="toggle-sql-btn"
          >
            {showSql ? "Hide Quail SQL ▲" : "View Quail SQL ▼"}
          </button>
        </div>

        <div className="breakdown-strip" title="Click any colored segment to filter by outcome">
          {breakdownSegments.map((seg) => (
            <button
              key={seg.key}
              className="breakdown-seg"
              title={`${seg.meta.label}: ${seg.count} rollouts (${((seg.count / Math.max(1, allRollouts.length)) * 100).toFixed(1)}%)`}
              style={{
                width: `${(seg.count / Math.max(1, allRollouts.length)) * 100}%`,
                background: seg.meta.color,
              }}
              onClick={() =>
                setActivePresetId(
                  presets.some((p) => p.id === seg.key) ? seg.key : "all"
                )
              }
            />
          ))}
        </div>

        {showSql && activePreset && (
          <div className="sql-drawer" data-testid="quail-sql-drawer">
            <div className="sql-drawer-head">
              <span>
                <strong>Quail SQL</strong> · {activePreset.description}
              </span>
              <span>
                {filteredRollouts.length} matching rollouts · backend: {bundle.kv_backend}
              </span>
            </div>
            <pre>{activePreset.sql}</pre>
          </div>
        )}
      </section>

      <main className="split-workspace">
        <aside className="list-pane" data-testid="rollout-list-pane">
          <div className="list-controls">
            <input
              className="search-input"
              type="text"
              placeholder="Search repo, issue, or command…"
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
              return (
                <div
                  key={row.trajectory_id}
                  className={`rollout-row ${isSel ? "selected" : ""}`}
                  data-testid="rollout-row"
                  onClick={() => setSelectedTid(row.trajectory_id)}
                >
                  <div className="rollout-row-top">
                    <span className="rollout-task">{row.task_id}</span>
                    <span className={`badge ${row.reward >= 0.5 ? "ok" : "danger"}`}>
                      {row.reward >= 0.5 ? "PASS" : "FAIL"}
                    </span>
                  </div>
                  <div className="rollout-row-mid">
                    <span className={`badge ${meta?.tone ?? ""}`}>
                      {meta?.label ?? row.finding_label}
                    </span>
                    {row.sibling_trajectory_id && (
                      <span className="badge info">
                        has {row.sibling_reward && row.sibling_reward >= 0.5 ? "PASS" : "FAIL"} pair
                      </span>
                    )}
                    {verdict && (
                      <span className={`badge ${verdict === "positive" ? "ok" : "danger"}`}>
                        {verdict === "positive" ? "✓ Agreed" : "✗ False Alarm"}
                      </span>
                    )}
                  </div>
                  <div className="rollout-row-meta">
                    <span>
                      {row.num_steps > 0 ? `${row.num_steps} turns · ` : ""}
                      {(row.total_tokens / 1000).toFixed(1)}k tok
                    </span>
                    <span>{row.has_patch ? `${row.patch_lines}L diff` : "no patch"}</span>
                  </div>
                </div>
              );
            })}
            {filteredRollouts.length === 0 && (
              <div style={{ padding: 20, color: "var(--muted)", textAlign: "center" }}>
                No rollouts match this filter.
              </div>
            )}
          </div>
        </aside>

        <section className="inspector-pane" data-testid="trace-inspector-pane">
          {selectedRow ? (
            <>
              <div className="inspector-header">
                <div className="inspector-title-row">
                  <div>
                    <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                      <h2>{selectedRow.task_id}</h2>
                      <span className={`badge ${selectedRow.reward >= 0.5 ? "ok" : "danger"}`}>
                        {selectedRow.reward >= 0.5 ? "RESOLVED (PASS)" : "FAILED EVAL"}
                      </span>
                      {selectedRow.repo && <span className="meta-pill">{selectedRow.repo}</span>}
                    </div>
                    <div style={{ display: "flex", gap: 8, marginTop: 5, fontSize: 12, color: "var(--muted)", flexWrap: "wrap" }}>
                      <span>{trace?.num_steps ?? selectedRow.num_steps} turns</span>
                      <span>·</span>
                      <span>{(trace?.total_tokens ?? selectedRow.total_tokens).toLocaleString()} tokens</span>
                      <span>·</span>
                      <span>exit: <code>{selectedRow.stop_reason}</code></span>
                      {selectedRow.top_repeated_sig && (
                        <>
                          <span>·</span>
                          <span>repeated {selectedRow.top_repeated_count}×: <code>{selectedRow.top_repeated_sig.slice(0, 48)}</code></span>
                        </>
                      )}
                    </div>
                  </div>
                </div>

                {selectedRow.reward < 0.5 ? (
                  <div className="audit-bar" data-testid="inline-audit-bar">
                    <div className="audit-bar-text">
                      <div>
                        <strong style={{ color: "#991b1b" }}>
                          Automated Label: {selectedMeta?.label ?? selectedRow.finding_label}
                        </strong>
                        {selectedRow.finding_step && (
                          <span style={{ marginLeft: 6, color: "var(--muted)" }}>
                            (Turn #{selectedRow.finding_step})
                          </span>
                        )}
                      </div>
                      {selectedRow.finding_quote && (
                        <div style={{ fontFamily: "var(--mono)", fontSize: 11.5, color: "#7f1d1d", marginTop: 3 }}>
                          “{selectedRow.finding_quote.slice(0, 140)}”
                        </div>
                      )}
                    </div>
                    <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                      {selectedRow.finding_step && (
                        <button
                          className="btn-sm"
                          onClick={() => jumpToStep(selectedRow.finding_step!)}
                        >
                          Jump to Turn #{selectedRow.finding_step}
                        </button>
                      )}
                      <button
                        className="btn-ok"
                        disabled={busyLabel}
                        onClick={() => handleVote("positive")}
                      >
                        {currentVerdict === "positive" ? "✓ Agreed" : "✓ Agree"}
                      </button>
                      <button
                        className="btn-danger"
                        disabled={busyLabel}
                        onClick={() => handleVote("negative")}
                      >
                        {currentVerdict === "negative" ? "✗ Marked False Alarm" : "✗ False Alarm"}
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="audit-bar resolved-bar">
                    <div className="audit-bar-text" style={{ color: "#166534" }}>
                      <strong>Passed ground-truth evaluation suite.</strong>{" "}
                      {selectedRow.sibling_trajectory_id
                        ? "Use Compare FAIL vs PASS below to inspect how this solution differed from the failed attempt on the same issue."
                        : "Inspect the final git patch or step transcript below."}
                    </div>
                  </div>
                )}
              </div>

              <div className="inspector-subtabs">
                <div className="tab-strip">
                  <button
                    className={`tab-btn ${inspectorTab === "transcript" ? "active" : ""}`}
                    onClick={() => setInspectorTab("transcript")}
                  >
                    Transcript ({trace?.steps.length ?? 0} turns)
                  </button>
                  <button
                    className={`tab-btn ${inspectorTab === "patch" ? "active" : ""}`}
                    onClick={() => setInspectorTab("patch")}
                  >
                    Git Patch ({selectedRow.patch_lines > 0 ? `${selectedRow.patch_lines} lines` : "empty"})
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

                {inspectorTab === "transcript" && (
                  <div className="tab-strip">
                    {(
                      [
                        ["all", "All turns"],
                        ["edits_tests", "Edits & Tests"],
                        ["errors", "Errors only"],
                      ] as const
                    ).map(([id, label]) => (
                      <button
                        key={id}
                        className={`tab-btn ${stepFilter === id ? "active" : ""}`}
                        style={{ padding: "4px 9px", fontSize: 11.5 }}
                        onClick={() => setStepFilter(id)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                )}

                {inspectorTab === "compare" && (
                  <div className="tab-strip">
                    <button
                      className={`tab-btn ${compareMode === "patch" ? "active" : ""}`}
                      style={{ padding: "4px 9px", fontSize: 11.5 }}
                      onClick={() => setCompareMode("patch")}
                    >
                      Compare Git Patches
                    </button>
                    <button
                      className={`tab-btn ${compareMode === "steps" ? "active" : ""}`}
                      style={{ padding: "4px 9px", fontSize: 11.5 }}
                      onClick={() => setCompareMode("steps")}
                    >
                      Compare Turns
                    </button>
                  </div>
                )}
              </div>

              <div className="inspector-body" ref={transcriptRef}>
                {loadingTrace && (
                  <div style={{ padding: 24, color: "var(--muted)" }}>
                    Loading real trajectory transcript and git diff…
                  </div>
                )}

                {!loadingTrace && trace && inspectorTab === "transcript" && (
                  <>
                    {trace.problem_statement && (
                      <div
                        style={{
                          border: "1px solid var(--border)",
                          borderRadius: 8,
                          padding: "9px 13px",
                          marginBottom: 12,
                          background: "var(--surface)",
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            cursor: "pointer",
                            alignItems: "center",
                          }}
                          onClick={() => setShowProblem((v) => !v)}
                        >
                          <strong style={{ fontSize: 12.5 }}>
                            GitHub Issue Description ({trace.repo ?? trace.task_id})
                          </strong>
                          <span style={{ fontSize: 12, color: "var(--accent)", fontWeight: 500 }}>
                            {showProblem ? "Hide ▲" : "Read issue ▼"}
                          </span>
                        </div>
                        {showProblem && (
                          <pre className="mono-pre light" style={{ maxHeight: 240, marginTop: 8 }}>
                            {trace.problem_statement}
                          </pre>
                        )}
                      </div>
                    )}

                    <StageTimelineRibbon
                      steps={trace.steps}
                      activeStep={activeStep}
                      onJumpStep={jumpToStep}
                    />

                    {visibleSteps.length === 0 ? (
                      <div style={{ padding: 20, color: "var(--muted)" }}>
                        No turns match the current turn filter.
                      </div>
                    ) : (
                      visibleSteps.map((step) => (
                        <StepCard
                          key={step.step_id}
                          step={step}
                          highlighted={activeStep === step.step_number}
                          evidenceSnippet={selectedRow.finding_quote}
                        />
                      ))
                    )}
                  </>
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
                        style={{
                          background: "var(--surface)",
                          border: `1px solid ${rec.reward >= 0.5 ? "#bbf7d0" : "#fecaca"}`,
                          borderTop: `3px solid ${rec.reward >= 0.5 ? "#16a34a" : "#dc2626"}`,
                          borderRadius: 8,
                          padding: 12,
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "center",
                            marginBottom: 10,
                            flexWrap: "wrap",
                            gap: 6,
                          }}
                        >
                          <span className={`badge ${rec.reward >= 0.5 ? "ok" : "danger"}`}>
                            {rec.reward >= 0.5 ? "PASSED EVAL" : "FAILED EVAL"}
                          </span>
                          <span className="meta-pill">
                            {rec.num_steps} turns · {(rec.total_tokens / 1000).toFixed(1)}k tok
                          </span>
                        </div>
                        {compareMode === "patch" ? (
                          <UnifiedDiffView patch={rec.model_patch} />
                        ) : (
                          <div>
                            {rec.steps.map((s) => (
                              <StepCard
                                key={s.step_id}
                                step={s}
                                highlighted={false}
                                evidenceSnippet=""
                              />
                            ))}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          ) : (
            <div style={{ padding: 28, color: "var(--muted)" }}>
              Select any rollout from the left list to inspect its real transcript, git patch, and automated failure label.
            </div>
          )}
        </section>
      </main>
    </div>
  );
};
