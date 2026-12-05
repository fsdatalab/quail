import React, { useEffect, useMemo, useState } from "react";
import type { CalibrationSummary, FindingItem, TrajectoryRecord } from "../types";
import { StepCard, UnifiedDiffView } from "./TrajectoryViewer";

interface Props {
  calibration: CalibrationSummary;
  candidates: FindingItem[];
  onSubmitLabel: (
    queryId: string,
    trajectoryId: string,
    humanLabel: "positive" | "negative"
  ) => Promise<void>;
  onSelectTrajectory: (trajectoryId: string) => void;
  fetchTrajectory?: (trajectoryId: string) => Promise<TrajectoryRecord | null>;
}

const LABEL_NAMES: Record<string, { title: string; question: string }> = {
  passed_own_tests_failed_eval: {
    title: "Verification Blind Spot",
    question: "Did this agent actually run weak/incomplete tests and miss an edge case before submitting?",
  },
  stuck_in_loop: {
    title: "Stuck in Tool Loop",
    question: "Did this agent genuinely get stuck repeating unproductive actions without recovering?",
  },
  max_iterations_exhausted: {
    title: "Exhausted 100-Step Budget",
    question: "Did this agent burn its step budget spinning or over-exploring without submitting a patch?",
  },
  infra_timeout: {
    title: "Infra / API Timeout",
    question: "Was this failure genuinely caused by an external API/sandbox timeout rather than agent mistakes?",
  },
  partial_verifier_pass: {
    title: "Partial verifier pass",
    question: "Did the verifier fail because the required artifact was wrong or incomplete?",
  },
  verifier_failed: {
    title: "Failed verifier tests",
    question: "Did the agent fail the task tests for the reason in the assertion?",
  },
  infra_invalid: {
    title: "Infra / harness invalid",
    question: "Did the harness or environment fail before the agent could finish the task?",
  },
};

export const JudgeCalibrationWidget: React.FC<Props> = ({
  calibration,
  candidates,
  onSubmitLabel,
  onSelectTrajectory,
  fetchTrajectory,
}) => {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [filterMode, setFilterMode] = useState<"all" | "unlabeled">("all");
  const [busyId, setBusyId] = useState<string | null>(null);
  const [inlineTrace, setInlineTrace] = useState<TrajectoryRecord | null>(null);
  const [loadingTrace, setLoadingTrace] = useState(false);

  const labelByTraj = useMemo(() => {
    const map = new Map<string, string>();
    for (const rec of calibration.labels) {
      map.set(`${rec.query_id}:${rec.trajectory_id}`, rec.human_label);
    }
    return map;
  }, [calibration.labels]);

  const filtered = useMemo(() => {
    if (filterMode === "all") return candidates;
    return candidates.filter((c) => !labelByTraj.has(`${c.query_id}:${c.trajectory_id}`));
  }, [candidates, filterMode, labelByTraj]);

  const activeItem = filtered[Math.min(selectedIdx, Math.max(0, filtered.length - 1))] ?? null;

  useEffect(() => {
    if (!activeItem || !fetchTrajectory) {
      setInlineTrace(null);
      return;
    }
    let alive = true;
    setLoadingTrace(true);
    fetchTrajectory(activeItem.trajectory_id).then((tr) => {
      if (!alive) return;
      setInlineTrace(tr);
      setLoadingTrace(false);
    });
    return () => {
      alive = false;
    };
  }, [activeItem?.trajectory_id, fetchTrajectory]);

  const handleVote = async (verdict: "positive" | "negative") => {
    if (!activeItem) return;
    setBusyId(activeItem.trajectory_id);
    try {
      await onSubmitLabel(activeItem.query_id, activeItem.trajectory_id, verdict);
      if (selectedIdx + 1 < filtered.length) {
        setSelectedIdx(selectedIdx + 1);
      }
    } finally {
      setBusyId(null);
    }
  };

  const healthVerdict =
    calibration.num_labeled < 5
      ? { text: `Label at least ${5 - calibration.num_labeled} more traces to calibrate judge reliability`, tone: "info" }
      : calibration.precision >= 0.8
      ? { text: "Judge precision is strong (≥80%) — safe to trust automated counts", tone: "ok" }
      : { text: "Judge has too many false alarms (<80% precision) — tighten judge prompt before acting", tone: "danger" };

  const flaggedSteps = useMemo(() => {
    if (!inlineTrace || !activeItem) return [];
    const target = activeItem.step_number;
    const around = inlineTrace.steps.filter(
      (s) => Math.abs(s.step_number - target) <= 2
    );
    return around.length > 0 ? around : inlineTrace.steps.slice(-3);
  }, [inlineTrace, activeItem]);

  return (
    <div data-testid="judge-calibration-widget">
      <div className="card">
        <div className="card-header">
          <div className="card-title-block">
            <h2 className="card-title">Evaluate &amp; Calibrate Automated Labels Against Real Traces</h2>
            <p className="card-subtitle">
              Never trust an automated failure label blindly. Read the actual agent steps below, mark whether you agree or disagree, and watch judge precision &amp; agreement update live.
            </p>
          </div>
          <span className={`badge ${healthVerdict.tone}`}>{healthVerdict.text}</span>
        </div>

        <div className="kpi-strip">
          <div className="kpi-box">
            <div className="kpi-label">Human-Reviewed Traces</div>
            <div className="kpi-val">{calibration.num_labeled}</div>
            <div className="kpi-sub">Saved persistently</div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Judge Precision</div>
            <div className="kpi-val">{(calibration.precision * 100).toFixed(0)}%</div>
            <div className="kpi-sub">
              {calibration.tp} agreed · {calibration.fp} false alarms
            </div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">F1 Score</div>
            <div className="kpi-val">{(calibration.f1 * 100).toFixed(0)}%</div>
            <div className="kpi-sub">Harmonic precision/recall</div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Cohen&apos;s κ Agreement</div>
            <div className="kpi-val">{calibration.cohen_kappa.toFixed(2)}</div>
            <div className="kpi-sub">Target ≥ 0.70</div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Calibration Error (ECE)</div>
            <div className="kpi-val">{(calibration.ece ?? 0).toFixed(3)}</div>
            <div className="kpi-sub">Lower is better</div>
          </div>
        </div>
      </div>

      <div className="eval-workbench">
        <div className="card" style={{ padding: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
            <strong style={{ fontSize: 13 }}>Flagged Queue ({filtered.length})</strong>
            <div className="tab-strip">
              <button
                className={`tab-btn ${filterMode === "all" ? "active" : ""}`}
                style={{ padding: "4px 9px", fontSize: 11.5 }}
                onClick={() => {
                  setFilterMode("all");
                  setSelectedIdx(0);
                }}
              >
                All
              </button>
              <button
                className={`tab-btn ${filterMode === "unlabeled" ? "active" : ""}`}
                style={{ padding: "4px 9px", fontSize: 11.5 }}
                onClick={() => {
                  setFilterMode("unlabeled");
                  setSelectedIdx(0);
                }}
              >
                Unlabeled
              </button>
            </div>
          </div>

          <div style={{ maxHeight: 620, overflowY: "auto" }}>
            <table className="data-table">
              <tbody>
                {filtered.map((item, idx) => {
                  const key = `${item.query_id}:${item.trajectory_id}`;
                  const verdict = labelByTraj.get(key);
                  const isSel = activeItem?.trajectory_id === item.trajectory_id && activeItem?.query_id === item.query_id;
                  const meta = LABEL_NAMES[item.label];
                  return (
                    <tr
                      key={`${key}-${idx}`}
                      className={`clickable ${isSel ? "selected" : ""}`}
                      onClick={() => setSelectedIdx(idx)}
                    >
                      <td>
                        <div style={{ fontWeight: 600, fontSize: 12.5 }}>
                          {item.task_id ?? item.trajectory_id.slice(0, 22)}
                        </div>
                        <div style={{ display: "flex", gap: 5, marginTop: 3, flexWrap: "wrap" }}>
                          <span className="badge warn">{meta?.title ?? item.label}</span>
                          {verdict && (
                            <span className={`badge ${verdict === "positive" ? "ok" : "danger"}`}>
                              {verdict === "positive" ? "✓ Agreed" : "✗ False Alarm"}
                            </span>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
                {filtered.length === 0 && (
                  <tr>
                    <td style={{ color: "var(--muted)", padding: 16 }}>
                      All flagged rollouts in this queue have been labeled.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          {activeItem ? (
            <>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "flex-start",
                  gap: 12,
                  flexWrap: "wrap",
                  paddingBottom: 12,
                  borderBottom: "1px solid var(--border)",
                  marginBottom: 12,
                }}
              >
                <div>
                  <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                    <strong style={{ fontSize: 15 }}>
                      {activeItem.task_id ?? activeItem.trajectory_id}
                    </strong>
                    <span className="badge danger">
                      {LABEL_NAMES[activeItem.label]?.title ?? activeItem.label}
                    </span>
                    <span className="meta-pill">step #{activeItem.step_number}</span>
                  </div>
                  <p style={{ margin: "6px 0 0", fontSize: 13, color: "var(--text-secondary)" }}>
                    <strong>Evaluation Question:</strong>{" "}
                    {LABEL_NAMES[activeItem.label]?.question ??
                      "Does the trace evidence below support the automated label?"}
                  </p>
                </div>

                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  <button
                    className="btn-ok"
                    disabled={busyId === activeItem.trajectory_id}
                    onClick={() => handleVote("positive")}
                  >
                    ✓ Agree (True Positive)
                  </button>
                  <button
                    className="btn-danger"
                    disabled={busyId === activeItem.trajectory_id}
                    onClick={() => handleVote("negative")}
                  >
                    ✗ Disagree (False Alarm)
                  </button>
                  <button
                    className="btn-sm"
                    onClick={() => onSelectTrajectory(activeItem.trajectory_id)}
                  >
                    Open Full Trace ↗
                  </button>
                </div>
              </div>

              {loadingTrace && (
                <div style={{ padding: 20, color: "var(--muted)" }}>
                  Loading real trace context for evaluation…
                </div>
              )}

              {!loadingTrace && inlineTrace && (
                <>
                  {inlineTrace.problem_statement && (
                    <details style={{ marginBottom: 12, background: "#f8fafc", border: "1px solid var(--border)", borderRadius: 7, padding: "8px 12px" }}>
                      <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 12.5 }}>
                        GitHub Issue Prompt ({inlineTrace.repo})
                      </summary>
                      <pre className="mono-pre light" style={{ maxHeight: 180, marginTop: 8 }}>
                        {inlineTrace.problem_statement}
                      </pre>
                    </details>
                  )}

                  <div style={{ marginBottom: 12 }}>
                    <div style={{ fontSize: 12, fontWeight: 650, color: "var(--muted)", marginBottom: 6 }}>
                      EXACT AGENT TURNS AROUND FLAGGED STEP #{activeItem.step_number}
                    </div>
                    {flaggedSteps.map((s) => (
                      <StepCard
                        key={s.step_id}
                        step={s}
                        highlighted={s.step_number === activeItem.step_number}
                        evidenceSnippet={activeItem.span_text}
                      />
                    ))}
                  </div>

                  {inlineTrace.model_patch && (
                    <details>
                      <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 12.5, marginBottom: 6 }}>
                        Submitted Git Patch ({inlineTrace.model_patch.split("\n").length} lines)
                      </summary>
                      <UnifiedDiffView patch={inlineTrace.model_patch} />
                    </details>
                  )}
                </>
              )}
            </>
          ) : (
            <div style={{ padding: 20, color: "var(--muted)" }}>
              Select any flagged rollout on the left to read its real trace and evaluate the judge label.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
