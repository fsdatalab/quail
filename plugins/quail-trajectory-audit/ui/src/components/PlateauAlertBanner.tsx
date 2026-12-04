import React from "react";
import type { DashboardBundle, GrpoRow, PlateauRow } from "../types";

interface Props {
  bundle?: DashboardBundle;
  plateaus: PlateauRow[];
  grpo: GrpoRow[];
  onJumpRange: (range: [number, number]) => void;
  onNavigateTab?: (tab: string) => void;
  onSelectTrajectory?: (trajectoryId: string) => void;
}

export const PlateauAlertBanner: React.FC<Props> = ({
  bundle,
  plateaus,
  grpo,
  onJumpRange,
  onNavigateTab,
  onSelectTrajectory,
}) => {
  const alerts = plateaus.filter((p) => p.alert_status !== "normal");
  const latestGrpo = grpo[grpo.length - 1];

  const findings = bundle?.root_cause.findings ?? [];
  const totalRollouts = bundle?.meta.num_trajectories ?? 0;
  const resolvedCount =
    bundle?.triage.scatter_points.reward.filter((r) => r >= 0.5).length ?? 0;
  const resolveRate = totalRollouts > 0 ? (resolvedCount / totalRollouts) * 100 : 0;

  const blindSpots = findings.filter((f) => f.label === "passed_own_tests_failed_eval");
  const loops = findings.filter((f) => f.label === "stuck_in_loop");
  const maxIters = findings.filter((f) => f.label === "max_iterations_exhausted");
  const infraErrors = findings.filter((f) => f.label === "infra_timeout");
  const pairsCount = bundle?.checkpoint_diff.pairs.length ?? 0;

  return (
    <div data-testid="plateau-alert-banner" style={{ marginBottom: 16 }}>
      {bundle && (
        <div className="card" style={{ marginBottom: 12 }}>
          <div className="card-header">
            <div className="card-title-block">
              <h2 className="card-title">Run Summary &amp; Recommended Next Actions</h2>
              <p className="card-subtitle">
                Start here: see why rollouts failed, how much reward each failure mode costs, and jump directly into real traces.
              </p>
            </div>
            {alerts.length > 0 && (
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {alerts.slice(0, 2).map((a) => (
                  <button
                    key={a.checkpoint_step}
                    className="btn-sm"
                    style={{ borderColor: "#fca5a5", background: "#fef2f2", color: "#991b1b" }}
                    onClick={() => onJumpRange([Math.max(0, a.checkpoint_step - 500), a.checkpoint_step])}
                  >
                    {a.alert_status === "reward_drop" ? "Reward drop" : "Token bloat"} at step{" "}
                    {a.checkpoint_step} (Δ{(a.delta_reward ?? 0).toFixed(2)}) · Filter
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="kpi-strip" style={{ marginBottom: 14 }}>
            <div className="kpi-box">
              <div className="kpi-label">Resolve Rate (Pass@1)</div>
              <div className="kpi-val" style={{ color: "#15803d" }}>
                {resolveRate.toFixed(1)}%
              </div>
              <div className="kpi-sub">
                {resolvedCount} of {totalRollouts} issues solved
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Verification Blind Spots</div>
              <div className="kpi-val" style={{ color: "#dc2626" }}>
                {blindSpots.length}
              </div>
              <div className="kpi-sub">Passed own tests, failed repo eval</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Runaway &amp; Loop Failures</div>
              <div className="kpi-val" style={{ color: "#d97706" }}>
                {loops.length + maxIters.length}
              </div>
              <div className="kpi-sub">
                {loops.length} stuck in loop · {maxIters.length} hit 100 steps
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Infra / API Timeouts</div>
              <div className="kpi-val" style={{ color: "#475569" }}>
                {infraErrors.length}
              </div>
              <div className="kpi-sub">
                Not agent fault · filter from RL loss
              </div>
            </div>
            {latestGrpo && (
              <div className="kpi-box">
                <div className="kpi-label">Effective Gradient Signal</div>
                <div className="kpi-val" style={{ color: "#1d4ed8" }}>
                  {(latestGrpo.effective_pg_fraction * 100).toFixed(0)}%
                </div>
                <div className="kpi-sub">
                  {(latestGrpo.zero_advantage_rate * 100).toFixed(0)}% zero-advantage groups
                </div>
              </div>
            )}
          </div>

          <div className="grid-3">
            <div className="action-card severity-high">
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                  <span className="badge danger">Priority 1 · Verifier Gap</span>
                  <span className="meta-pill">{blindSpots.length} rollouts</span>
                </div>
                <h3>Agents pass their own tests, then fail eval</h3>
                <p style={{ marginTop: 4 }}>
                  <strong>Action:</strong> Add a pre-submit checklist prompt requiring edge-case and regression tests from the existing repo suite before calling <code>finish</code>.
                </p>
              </div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {blindSpots[0] && onSelectTrajectory && (
                  <button
                    className="btn-primary"
                    onClick={() => onSelectTrajectory(blindSpots[0].trajectory_id)}
                  >
                    Inspect example trace
                  </button>
                )}
                {onNavigateTab && (
                  <button className="btn-sm" onClick={() => onNavigateTab("calibration")}>
                    Audit &amp; label these
                  </button>
                )}
              </div>
            </div>

            <div className="action-card severity-med">
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                  <span className="badge warn">Priority 2 · Tool Loops &amp; Budget</span>
                  <span className="meta-pill">{loops.length + maxIters.length} rollouts</span>
                </div>
                <h3>{loops.length} agents looped; {maxIters.length} burned 100 steps</h3>
                <p style={{ marginTop: 4 }}>
                  <strong>Action:</strong> Inject a harness nudge after 3 identical tool calls and add a step-budget warning at step 70 so agents submit partial fixes instead of timing out.
                </p>
              </div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {loops[0] && onSelectTrajectory && (
                  <button
                    className="btn-sm"
                    onClick={() => onSelectTrajectory(loops[0].trajectory_id)}
                  >
                    Open loop trace
                  </button>
                )}
                {onNavigateTab && (
                  <button className="btn-sm" onClick={() => onNavigateTab("diagnostics")}>
                    See repeated commands
                  </button>
                )}
              </div>
            </div>

            <div className="action-card severity-info">
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                  <span className="badge info">Priority 3 · Side-by-Side Diffs</span>
                  <span className="meta-pill">{pairsCount} matched issues</span>
                </div>
                <h3>Compare FAIL vs PASS on the exact same issue</h3>
                <p style={{ marginTop: 4 }}>
                  <strong>Action:</strong> Read paired rollouts on identical GitHub issues to see which search, edit, or test step separated a passing patch from a failed one.
                </p>
              </div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {onNavigateTab && (
                  <button className="btn-primary" onClick={() => onNavigateTab("diff")}>
                    Compare FAIL vs PASS
                  </button>
                )}
                {infraErrors[0] && onSelectTrajectory && (
                  <button
                    className="btn-sm"
                    onClick={() => onSelectTrajectory(infraErrors[0].trajectory_id)}
                  >
                    Check API timeout ({infraErrors.length})
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
