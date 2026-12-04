import React, { useCallback, useEffect, useRef, useState } from "react";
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
import type { CalibrationSummary, DashboardBundle, FindingItem, TrajectoryRecord } from "./types";

const LOCAL_LABELS_KEY = "quail_audit_swe_rebench_labels_v1";

const TAB_LABELS: Record<string, string> = {
  overview: "1. Overview & Actions",
  triage: "2. Trace Triage",
  diagnostics: "3. Why It Fails",
  diff: "4. Side-by-Side Diff",
  calibration: "5. Evaluate & Label",
};

function computeLocalCalibration(
  findings: FindingItem[],
  labels: CalibrationSummary["labels"]
): CalibrationSummary {
  const pred = new Map<string, number>();
  for (const f of findings) {
    if (f.label && !["proper_verification", "healthy", "sound_plan", "no_issue"].includes(f.label)) {
      pred.set(f.trajectory_id, Math.max(pred.get(f.trajectory_id) ?? 0, 0.9));
    }
  }
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let confSum = 0;
  let accSum = 0;
  for (const rec of labels) {
    const humanPos = ["true", "1", "yes", "positive", "hack", "loop", "bad"].includes(
      rec.human_label.toLowerCase()
    );
    const score = pred.get(rec.trajectory_id);
    const judgePos = score !== undefined;
    confSum += score ?? 0.1;
    accSum += humanPos ? 1 : 0;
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
  const ece = total > 0 ? Math.abs(confSum / total - accSum / total) : 0;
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
    ece,
    labels: labels.slice(-100),
  };
}

export const App: React.FC = () => {
  const [bundle, setBundle] = useState<DashboardBundle | null>(null);
  const [sampleMode, setSampleMode] = useState<boolean>(false);
  const [error, setError] = useState<string>("");
  const [activeTab, setActiveTab] = useState<string>("overview");
  const [stepRange, setStepRange] = useState<[number, number] | null>(null);
  const [openTrace, setOpenTrace] = useState<TrajectoryRecord | null>(null);
  const [traceLoading, setTraceLoading] = useState<boolean>(false);
  const [selectedPair, setSelectedPair] = useState<[string, string] | null>(null);
  const traceCacheRef = useRef<Map<string, TrajectoryRecord>>(new Map());

  useEffect(() => {
    let cancelled = false;
    async function loadBundle() {
      try {
        const apiRes = await fetch("/api/bundle");
        const contentType = apiRes.headers.get("content-type") ?? "";
        if (apiRes.ok && contentType.includes("application/json")) {
          const data = (await apiRes.json()) as DashboardBundle;
          if (!cancelled) {
            setBundle(data);
            setSampleMode(false);
          }
          return;
        }
      } catch {
        // Static hosting falls back to bundled real SWE-rebench trajectories
      }
      try {
        const sampleRes = await fetch("/sample-bundle.json");
        if (!sampleRes.ok) throw new Error(`HTTP ${sampleRes.status}`);
        const data = (await sampleRes.json()) as DashboardBundle;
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
    void loadBundle();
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
          const contentType = res.headers.get("content-type") ?? "";
          if (res.ok && contentType.includes("application/json")) {
            const rec = (await res.json()) as TrajectoryRecord;
            traceCacheRef.current.set(trajectoryId, rec);
            return rec;
          }
        } catch {
          // Fall back to static trace file below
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

  const handleOpenTrajectory = useCallback(
    async (trajectoryId: string) => {
      setTraceLoading(true);
      const data = await fetchTrajectory(trajectoryId);
      setOpenTrace(data);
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
        if (!res.ok) return;
        const updated = (await res.json()) as CalibrationSummary;
        setBundle((prev) => (prev ? { ...prev, calibration: updated } : prev));
        return;
      }
      setBundle((prev) => {
        if (!prev) return prev;
        const itemId = `${queryId}:${trajectoryId}`;
        const existing = prev.calibration.labels.filter((l) => l.item_id !== itemId);
        const nextLabels = [
          ...existing,
          {
            item_id: itemId,
            query_id: queryId,
            trajectory_id: trajectoryId,
            human_label: humanLabel,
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
    },
    [sampleMode]
  );

  if (error) {
    return <div className="app-shell">Failed to load dashboard bundle: {error}</div>;
  }
  if (!bundle) {
    return <div className="app-shell">Loading real RL trajectory audit bundle…</div>;
  }

  const tabs = bundle.layout?.tabs ?? ["overview", "triage", "diagnostics", "diff", "calibration"];

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="title-row">
          <div className="title-main">
            <h1>{bundle.layout?.title ?? "RL Trajectory Audit"}</h1>
            <span className="meta-pill accent">{bundle.meta.run_id}</span>
            {sampleMode && <span className="meta-pill">Real SWE-rebench OpenHands traces</span>}
          </div>
          <div className="subtitle-row">
            <span>
              {bundle.meta.num_trajectories.toLocaleString()} real GitHub issue rollouts ·{" "}
              {bundle.meta.num_steps.toLocaleString()} agent turns ·{" "}
              {bundle.checkpoint_diff.pairs.length} paired FAIL/PASS issues
            </span>
          </div>
        </div>
        <nav className="tab-strip">
          {tabs.map((tab) => (
            <button
              key={tab}
              className={`tab-btn ${activeTab === tab ? "active" : ""}`}
              onClick={() => setActiveTab(tab)}
            >
              {TAB_LABELS[tab] ?? tab}
            </button>
          ))}
        </nav>
      </header>

      {activeTab === "overview" && (
        <>
          <PlateauAlertBanner
            bundle={bundle}
            plateaus={bundle.monitoring.plateaus}
            grpo={bundle.monitoring.grpo}
            onJumpRange={(range) => setStepRange(range)}
            onNavigateTab={setActiveTab}
            onSelectTrajectory={handleOpenTrajectory}
          />
          <SyncedMetricStrip
            timeseries={bundle.monitoring.timeseries}
            grpo={bundle.monitoring.grpo}
            stepRange={stepRange}
            onSelectRange={setStepRange}
          />
          <InterventionDeltaCard scoreboard={bundle.checkpoint_diff.scoreboard} />
          <div className="grid-2">
            <EfficiencyScatterPlot
              points={bundle.triage.scatter_points}
              stepRange={stepRange}
              onSelectTrajectory={handleOpenTrajectory}
            />
            <InfraBurstTimeline bursts={bundle.root_cause.infra_bursts} />
          </div>
          <TriageQueueTable
            errors={bundle.triage.errors}
            longOutliers={bundle.triage.long_outliers}
            inefficientWinners={bundle.triage.inefficient_winners}
            flips={bundle.triage.flips}
            novelClusters={bundle.discovery.clusters}
            stepRange={stepRange}
            onSelectTrajectory={handleOpenTrajectory}
            onSelectPair={(a, b) => {
              setSelectedPair([a, b]);
              setActiveTab("diff");
            }}
          />
        </>
      )}

      {activeTab === "triage" && (
        <>
          <EfficiencyScatterPlot
            points={bundle.triage.scatter_points}
            stepRange={stepRange}
            onSelectTrajectory={handleOpenTrajectory}
          />
          <TriageQueueTable
            errors={bundle.triage.errors}
            longOutliers={bundle.triage.long_outliers}
            inefficientWinners={bundle.triage.inefficient_winners}
            flips={bundle.triage.flips}
            novelClusters={bundle.discovery.clusters}
            stepRange={stepRange}
            onSelectTrajectory={handleOpenTrajectory}
            onSelectPair={(a, b) => {
              setSelectedPair([a, b]);
              setActiveTab("diff");
            }}
          />
        </>
      )}

      {activeTab === "diagnostics" && (
        <>
          <RootCauseMatrix
            matrix={bundle.root_cause.matrix}
            onSelectTrajectory={handleOpenTrajectory}
          />
          <div className="grid-2">
            <StageBudgetChart budget={bundle.stages.budget} />
            <InfraBurstTimeline bursts={bundle.root_cause.infra_bursts} />
          </div>
          <LoopDiagnosticsPanel
            toolLoops={bundle.loops.tool_loops}
            trends={bundle.loops.trends}
            onSelectTrajectory={handleOpenTrajectory}
          />
          <OpenDiscoveryClusterView
            clusters={bundle.discovery.clusters}
            onSelectTrajectory={handleOpenTrajectory}
          />
        </>
      )}

      {activeTab === "diff" && (
        <>
          <InterventionDeltaCard scoreboard={bundle.checkpoint_diff.scoreboard} />
          <CheckpointDiffViewer
            pairs={bundle.checkpoint_diff.pairs}
            selectedPair={selectedPair}
            onSelectPair={setSelectedPair}
            fetchTrajectory={fetchTrajectory}
          />
        </>
      )}

      {activeTab === "calibration" && (
        <JudgeCalibrationWidget
          calibration={bundle.calibration}
          candidates={bundle.root_cause.findings}
          onSubmitLabel={handleSubmitLabel}
          onSelectTrajectory={handleOpenTrajectory}
          fetchTrajectory={fetchTrajectory}
        />
      )}

      <QueryCostBar costs={bundle.query_costs} kvBackend={bundle.kv_backend} />

      <TrajectoryViewer
        trajectory={openTrace}
        findings={bundle.root_cause.findings}
        loading={traceLoading}
        onClose={() => setOpenTrace(null)}
        onSubmitLabel={handleSubmitLabel}
      />
    </div>
  );
};
