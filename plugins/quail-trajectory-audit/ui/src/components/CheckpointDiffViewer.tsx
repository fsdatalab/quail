import React, { useEffect, useState } from "react";
import type { TrajectoryRecord } from "../types";
import { StageTimelineRibbon } from "./StageTimelineRibbon";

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

  const active =
    selectedPair ??
    (pairs[0]
      ? ([String(pairs[0].traj_a), String(pairs[0].traj_b)] as [string, string])
      : null);

  useEffect(() => {
    if (!active) return;
    let alive = true;
    Promise.all([fetchTrajectory(active[0]), fetchTrajectory(active[1])]).then(
      ([a, b]) => {
        if (!alive) return;
        setTraceA(a);
        setTraceB(b);
      }
    );
    return () => {
      alive = false;
    };
  }, [active?.[0], active?.[1]]);

  return (
    <div className="card" data-testid="checkpoint-diff-viewer">
      <div className="card-header">
        <h2 className="card-title">T4 / C2 · Checkpoint Diff Viewer</h2>
        <select
          className="btn-sm"
          value={active ? `${active[0]}|${active[1]}` : ""}
          onChange={(e) => {
            const [a, b] = e.target.value.split("|");
            if (a && b) onSelectPair([a, b]);
          }}
        >
          {pairs.map((p) => {
            const key = `${p.traj_a}|${p.traj_b}`;
            return (
              <option key={key} value={key}>
                {String(p.task_id)} ({String(p.transition)} · Δ{String(p.delta_tokens)} tok)
              </option>
            );
          })}
        </select>
      </div>

      {traceA && traceB ? (
        <div className="grid-2">
          {[
            { label: `Checkpoint ${traceA.checkpoint_step}`, trace: traceA, act: activeA, setAct: setActiveA },
            { label: `Checkpoint ${traceB.checkpoint_step}`, trace: traceB, act: activeB, setAct: setActiveB },
          ].map(({ label, trace, act, setAct }) => (
            <div key={trace.trajectory_id} style={{ border: "1px solid var(--border)", borderRadius: 5, padding: 8 }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                <strong>{label}</strong>
                <div style={{ display: "flex", gap: 4 }}>
                  <span className={`badge ${trace.reward >= 0.5 ? "ok" : "danger"}`}>r={trace.reward}</span>
                  <span className="meta-pill">{trace.total_tokens} tok</span>
                  <span className="meta-pill">{trace.num_steps} steps</span>
                </div>
              </div>
              <StageTimelineRibbon steps={trace.steps} activeStep={act} onJumpStep={setAct} />
              <div style={{ maxHeight: 340, overflowY: "auto" }}>
                {trace.steps.map((s) => (
                  <div key={s.step_id} className={`step-card ${act === s.step_number ? "highlighted" : ""}`}>
                    <div style={{ display: "flex", gap: 6 }}>
                      <span className="badge">#{s.step_number}</span>
                      <span className="badge">{s.stage_hint}</span>
                      <span className="meta-pill">{s.tokens} tok</span>
                    </div>
                    <div style={{ marginTop: 4, fontSize: 12 }}>{s.content}</div>
                    {s.tool_calls.map((c) => (
                      <div key={c.tool_call_id} className="mono-pre">
                        {c.tool_name}: {c.command || c.target_path} → exit {c.exit_code ?? 0}
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div style={{ color: "var(--muted)", padding: 12 }}>No matched checkpoint flip pairs available.</div>
      )}
    </div>
  );
};
