import React, { useEffect, useState } from "react";
import type { TrajectoryRecord } from "../types";
import { StageTimelineRibbon } from "./StageTimelineRibbon";
import { StepCard, UnifiedDiffView } from "./TrajectoryViewer";

interface Props {
  pairs: Array<Record<string, unknown>>;
  selectedPair: [string, string] | null;
  onSelectPair: (pair: [string, string]) => void;
  fetchTrajectory: (trajectoryId: string) => Promise<TrajectoryRecord | null>;
}

export const CheckpointDiffViewer: React.FC<Props> = ({
  pairs,
  selectedPair,
  onSelectPair,
  fetchTrajectory,
}) => {
  const [traceA, setTraceA] = useState<TrajectoryRecord | null>(null);
  const [traceB, setTraceB] = useState<TrajectoryRecord | null>(null);
  const [activeA, setActiveA] = useState<number | null>(null);
  const [activeB, setActiveB] = useState<number | null>(null);
  const [mode, setMode] = useState<"patch" | "steps">("patch");
  const [loading, setLoading] = useState(false);

  const active =
    selectedPair ??
    (pairs[0]
      ? ([String(pairs[0].traj_a), String(pairs[0].traj_b)] as [string, string])
      : null);

  useEffect(() => {
    if (!active) return;
    let alive = true;
    setLoading(true);
    Promise.all([fetchTrajectory(active[0]), fetchTrajectory(active[1])]).then(
      ([a, b]) => {
        if (!alive) return;
        setTraceA(a);
        setTraceB(b);
        setLoading(false);
      }
    );
    return () => {
      alive = false;
    };
  }, [active?.[0], active?.[1], fetchTrajectory]);

  return (
    <div className="card" data-testid="checkpoint-diff-viewer">
      <div className="card-header">
        <div className="card-title-block">
          <h2 className="card-title">Side-by-Side Comparison: FAIL vs PASS on the Exact Same Issue</h2>
          <p className="card-subtitle">
            Compare two real rollouts that attempted the identical GitHub issue — switch between their submitted git patches and step-by-step transcripts to see what made one pass and the other fail.
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <select
            className="search-input"
            value={active ? `${active[0]}|${active[1]}` : ""}
            onChange={(e) => {
              const [a, b] = e.target.value.split("|");
              if (a && b) onSelectPair([a, b]);
            }}
          >
            {pairs.map((p) => {
              const key = `${p.traj_a}|${p.traj_b}`;
              const label = p.transition === "0->1" ? "FAIL → PASS" : "PASS → FAIL (regression)";
              return (
                <option key={key} value={key}>
                  {String(p.task_id)} · {label}
                </option>
              );
            })}
          </select>
          <div className="tab-strip">
            <button
              className={`tab-btn ${mode === "patch" ? "active" : ""}`}
              onClick={() => setMode("patch")}
            >
              Compare Git Patches
            </button>
            <button
              className={`tab-btn ${mode === "steps" ? "active" : ""}`}
              onClick={() => setMode("steps")}
            >
              Compare Steps
            </button>
          </div>
        </div>
      </div>

      {loading && <div style={{ padding: 20, color: "var(--muted)" }}>Loading paired trajectories…</div>}

      {!loading && traceA && traceB ? (
        <>
          {traceA.problem_statement && (
            <details style={{ marginBottom: 14, border: "1px solid var(--border)", borderRadius: 7, padding: "8px 12px", background: "#f8fafc" }}>
              <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 12.5 }}>
                Shared GitHub Issue: {traceA.task_id} ({traceA.repo ?? "repository"}) — click to expand problem statement
              </summary>
              <pre className="mono-pre light" style={{ maxHeight: 200, marginTop: 8 }}>
                {traceA.problem_statement}
              </pre>
            </details>
          )}

          <div className="grid-2">
            {[
              { title: `Earlier Checkpoint (step ${traceA.checkpoint_step})`, trace: traceA, act: activeA, setAct: setActiveA },
              { title: `Later Checkpoint (step ${traceB.checkpoint_step})`, trace: traceB, act: activeB, setAct: setActiveB },
            ].map(({ title, trace, act, setAct }) => (
              <div
                key={trace.trajectory_id}
                style={{
                  border: `1px solid ${trace.reward >= 0.5 ? "#bbf7d0" : "#fecaca"}`,
                  borderTop: `3px solid ${trace.reward >= 0.5 ? "#16a34a" : "#dc2626"}`,
                  borderRadius: 8,
                  padding: 12,
                  background: "#ffffff",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8, flexWrap: "wrap", gap: 6 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <strong>{title}</strong>
                    <span className={`badge ${trace.reward >= 0.5 ? "ok" : "danger"}`}>
                      {trace.reward >= 0.5 ? "PASS (1.0)" : "FAIL (0.0)"}
                    </span>
                  </div>
                  <div style={{ display: "flex", gap: 5 }}>
                    <span className="meta-pill">{trace.total_tokens.toLocaleString()} tok</span>
                    <span className="meta-pill">{trace.num_steps} turns</span>
                  </div>
                </div>

                {mode === "patch" ? (
                  <UnifiedDiffView patch={trace.model_patch} />
                ) : (
                  <>
                    <StageTimelineRibbon steps={trace.steps} activeStep={act} onJumpStep={setAct} />
                    <div style={{ maxHeight: 520, overflowY: "auto", paddingRight: 4 }}>
                      {trace.steps.map((s) => (
                        <StepCard
                          key={s.step_id}
                          step={s}
                          highlighted={act === s.step_number}
                          evidenceSnippet=""
                        />
                      ))}
                    </div>
                  </>
                )}
              </div>
            ))}
          </div>
        </>
      ) : (
        !loading && (
          <div style={{ color: "var(--muted)", padding: 14 }}>
            No matched checkpoint flip pairs available.
          </div>
        )
      )}
    </div>
  );
};
