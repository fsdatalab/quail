import React, { useCallback, useEffect, useState } from "react";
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
import type { CalibrationSummary, DashboardBundle, TrajectoryRecord } from "./types";

export const App: React.FC = () => {
  const [bundle, setBundle] = useState<DashboardBundle | null>(null);
  const [error, setError] = useState<string>("");
  const [activeTab, setActiveTab] = useState<string>("overview");
  const [stepRange, setStepRange] = useState<[number, number] | null>(null);
  const [openTrace, setOpenTrace] = useState<TrajectoryRecord | null>(null);
  const [traceLoading, setTraceLoading] = useState<boolean>(false);
  const [selectedPair, setSelectedPair] = useState<[string, string] | null>(null);

  useEffect(() => {
    fetch("/api/bundle")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data: DashboardBundle) => setBundle(data))
      .catch((err) => setError(String(err)));
  }, []);

  const fetchTrajectory = useCallback(async (trajectoryId: string): Promise<TrajectoryRecord | null> => {
    const res = await fetch(`/api/trajectory/${encodeURIComponent(trajectoryId)}`);
    if (!res.ok) return null;
    return (await res.json()) as TrajectoryRecord;
  }, []);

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
    },
    []
  );

  if (error) {
    return <div className="app-shell">Failed to load dashboard bundle: {error}</div>;
  }
  if (!bundle) {
    return <div className="app-shell">Loading trajectory audit bundle…</div>;
  }

  const tabs = bundle.layout?.tabs ?? ["overview", "triage", "diagnostics", "diff", "calibration"];

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="title-row">
          <h1>{bundle.layout?.title ?? "RL Trajectory Audit"}</h1>
          <span className="meta-pill">{bundle.meta.run_id}</span>
          <span className="meta-pill">
            {bundle.meta.num_trajectories.toLocaleString()} rollouts · {bundle.meta.num_steps.toLocaleString()} steps
          </span>
          <span className="meta-pill">snap {bundle.snapshot_id}</span>
        </div>
        <nav className="tab-strip">
          {tabs.map((tab) => (
            <button
              key={tab}
              className={`tab-btn ${activeTab === tab ? "active" : ""}`}
              onClick={() => setActiveTab(tab)}
            >
              {tab}
            </button>
          ))}
        </nav>
      </header>

      <PlateauAlertBanner
        plateaus={bundle.monitoring.plateaus}
        grpo={bundle.monitoring.grpo}
        onJumpRange={(range) => setStepRange(range)}
      />

      {activeTab === "overview" && (
        <>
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
          <div className="grid-2">
            <StageBudgetChart budget={bundle.stages.budget} />
            <InfraBurstTimeline bursts={bundle.root_cause.infra_bursts} />
          </div>
          <LoopDiagnosticsPanel
            toolLoops={bundle.loops.tool_loops}
            trends={bundle.loops.trends}
            onSelectTrajectory={handleOpenTrajectory}
          />
          <RootCauseMatrix
            matrix={bundle.root_cause.matrix}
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
        />
      )}

      <QueryCostBar costs={bundle.query_costs} kvBackend={bundle.kv_backend} />

      <TrajectoryViewer
        trajectory={openTrace}
        findings={bundle.root_cause.findings}
        loading={traceLoading}
        onClose={() => setOpenTrace(null)}
      />
    </div>
  );
};
