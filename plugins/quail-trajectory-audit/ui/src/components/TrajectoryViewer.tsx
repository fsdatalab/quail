import React, { useMemo, useRef, useState } from "react";
import type { FindingItem, StepItem, TrajectoryRecord } from "../types";
import { StageTimelineRibbon } from "./StageTimelineRibbon";

interface Props {
  trajectory: TrajectoryRecord | null;
  findings: FindingItem[];
  loading: boolean;
  onClose: () => void;
  onSubmitLabel?: (
    queryId: string,
    trajectoryId: string,
    humanLabel: "positive" | "negative"
  ) => Promise<void>;
}

const LABEL_TEXT: Record<string, string> = {
  passed_own_tests_failed_eval: "Passed self-written tests, failed ground-truth eval",
  stuck_in_loop: "Stuck in repeated tool loop",
  max_iterations_exhausted: "Hit 100-iteration limit without finishing",
  infra_timeout: "LLM API timeout / service unavailable",
  partial_verifier_pass: "Verifier passed some checks and failed the required artifact",
  verifier_failed: "Verifier tests failed",
  infra_invalid: "Harness or environment was invalid",
  resolved: "Passed",
};

function highlightEvidence(text: string, snippet: string): React.ReactNode {
  if (!snippet || snippet.length < 6) return text;
  const probe = snippet.slice(0, 60).toLowerCase();
  const idx = text.toLowerCase().indexOf(probe);
  if (idx === -1) return text;
  return (
    <>
      {text.slice(0, idx)}
      <mark className="evidence-span">{text.slice(idx, idx + Math.min(snippet.length, 160))}</mark>
      {text.slice(idx + Math.min(snippet.length, 160))}
    </>
  );
}

export const UnifiedDiffView: React.FC<{ patch?: string }> = ({ patch }) => {
  if (!patch || !patch.trim()) {
    return (
      <div style={{ color: "var(--muted)", padding: 14, fontStyle: "italic" }}>
        No git diff patch was produced by this rollout.
      </div>
    );
  }
  const lines = patch.split("\n");
  return (
    <div className="diff-box">
      {lines.map((line, i) => {
        let cls = "diff-line";
        if (line.startsWith("diff --git") || line.startsWith("+++ ") || line.startsWith("--- ")) {
          cls += " file";
        } else if (line.startsWith("@@")) {
          cls += " hunk";
        } else if (line.startsWith("+")) {
          cls += " add";
        } else if (line.startsWith("-")) {
          cls += " del";
        }
        return (
          <div key={i} className={cls}>
            {line || " "}
          </div>
        );
      })}
    </div>
  );
};

export const TrajectoryViewer: React.FC<Props> = ({
  trajectory,
  findings,
  loading,
  onClose,
  onSubmitLabel,
}) => {
  const [activeStep, setActiveStep] = useState<number | null>(null);
  const [drawerTab, setDrawerTab] = useState<"transcript" | "patch">("transcript");
  const [showProblem, setShowProblem] = useState<boolean>(false);
  const [findingIdx, setFindingIdx] = useState(0);
  const [feedbackNote, setFeedbackNote] = useState<string>("");
  const listRef = useRef<HTMLDivElement | null>(null);

  const traceFindings = useMemo(() => {
    if (!trajectory) return [];
    return findings.filter((f) => f.trajectory_id === trajectory.trajectory_id);
  }, [trajectory, findings]);

  const currentFinding = traceFindings[findingIdx] ?? null;

  const jumpToStep = (stepNumber: number) => {
    setDrawerTab("transcript");
    setActiveStep(stepNumber);
    requestAnimationFrame(() => {
      const el = listRef.current?.querySelector(`[data-step="${stepNumber}"]`);
      el?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  };

  if (!trajectory && !loading) return null;

  const steps = trajectory?.steps ?? [];

  return (
    <div className="drawer-backdrop" onClick={onClose} data-testid="trajectory-viewer">
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div
          className="card-header"
          style={{ borderBottom: "1px solid var(--border)", paddingBottom: 12, marginBottom: 12 }}
        >
          <div style={{ minWidth: 0 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <strong style={{ fontSize: 16 }}>
                {trajectory?.task_id ?? "Loading trajectory…"}
              </strong>
              {trajectory && (
                <span className={`badge ${trajectory.reward >= 0.5 ? "ok" : "danger"}`}>
                  {trajectory.reward >= 0.5 ? "RESOLVED (PASS)" : "FAILED EVAL (0.0)"}
                </span>
              )}
              {trajectory?.error_type && (
                <span className="badge warn">{trajectory.error_type}</span>
              )}
            </div>
            {trajectory && (
              <div style={{ display: "flex", gap: 6, marginTop: 6, flexWrap: "wrap" }}>
                {trajectory.repo && <span className="meta-pill accent">{trajectory.repo}</span>}
                <span className="meta-pill">step {trajectory.checkpoint_step}</span>
                <span className="meta-pill">{trajectory.total_tokens.toLocaleString()} tokens</span>
                <span className="meta-pill">{trajectory.num_steps} turns</span>
                {trajectory.pred_passes_gen_tests === 1 && trajectory.reward < 0.5 && (
                  <span className="badge warn">Passed own tests, failed repo eval</span>
                )}
              </div>
            )}
          </div>
          <button className="btn-sm" onClick={onClose}>
            Close ✕
          </button>
        </div>

        {loading && (
          <div style={{ padding: 24, color: "var(--muted)" }}>
            Loading real trajectory transcript and git diff…
          </div>
        )}

        {trajectory && (
          <>
            {trajectory.problem_statement && (
              <div
                style={{
                  border: "1px solid var(--border)",
                  borderRadius: 7,
                  padding: "8px 12px",
                  marginBottom: 10,
                  background: "#f8fafc",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    cursor: "pointer",
                  }}
                  onClick={() => setShowProblem((v) => !v)}
                >
                  <strong style={{ fontSize: 12.5 }}>
                    GitHub Issue / Problem Statement
                  </strong>
                  <span style={{ fontSize: 12, color: "var(--accent)" }}>
                    {showProblem ? "Hide ▲" : "Read issue ▼"}
                  </span>
                </div>
                {showProblem && (
                  <pre className="mono-pre light" style={{ maxHeight: 200, marginTop: 8 }}>
                    {trajectory.problem_statement}
                  </pre>
                )}
              </div>
            )}

            {currentFinding && (
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 10,
                  flexWrap: "wrap",
                  padding: "9px 12px",
                  background: "#fef2f2",
                  border: "1px solid #fecaca",
                  borderRadius: 7,
                  marginBottom: 10,
                }}
              >
                <div style={{ fontSize: 12.5, flex: 1, minWidth: 240 }}>
                  <span className="badge danger" style={{ marginRight: 6 }}>
                    Flagged at step #{currentFinding.step_number}
                  </span>
                  <strong>{LABEL_TEXT[currentFinding.label] ?? currentFinding.label}</strong>
                  {currentFinding.span_text && (
                    <div
                      style={{
                        fontFamily: "var(--mono)",
                        fontSize: 11.5,
                        color: "#7f1d1d",
                        marginTop: 4,
                      }}
                    >
                      Evidence: “{currentFinding.span_text.slice(0, 120)}”
                    </div>
                  )}
                </div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                  <button
                    className="btn-sm"
                    onClick={() => jumpToStep(currentFinding.step_number)}
                  >
                    Jump to step #{currentFinding.step_number}
                  </button>
                  {onSubmitLabel && (
                    <>
                      <button
                        className="btn-sm"
                        data-testid="agree-label"
                        style={{ borderColor: "#16a34a", color: "#15803d" }}
                        onClick={async () => {
                          await onSubmitLabel(currentFinding.query_id, trajectory.trajectory_id, "positive");
                          setFeedbackNote("Saved: Agreed (True Positive)");
                        }}
                      >
                        ✓ Agree
                      </button>
                      <button
                        className="btn-sm"
                        style={{ borderColor: "#dc2626", color: "#dc2626" }}
                        onClick={async () => {
                          await onSubmitLabel(currentFinding.query_id, trajectory.trajectory_id, "negative");
                          setFeedbackNote("Saved: Disagreed (False Positive)");
                        }}
                      >
                        ✗ False Alarm
                      </button>
                    </>
                  )}
                  {traceFindings.length > 1 && (
                    <button
                      className="btn-sm"
                      onClick={() => {
                        const next = (findingIdx + 1) % traceFindings.length;
                        setFindingIdx(next);
                        jumpToStep(traceFindings[next].step_number);
                      }}
                    >
                      Next ({findingIdx + 1}/{traceFindings.length})
                    </button>
                  )}
                </div>
                {feedbackNote && (
                  <div style={{ width: "100%", fontSize: 12, color: "#15803d", fontWeight: 600 }}>
                    {feedbackNote}
                  </div>
                )}
              </div>
            )}

            {!currentFinding && onSubmitLabel && (
              <div style={{ display: "flex", gap: 6, marginBottom: 10 }}>
                <button
                  className="btn-sm"
                  data-testid="agree-label"
                  style={{ borderColor: "#16a34a", color: "#15803d" }}
                  onClick={async () => {
                    await onSubmitLabel("R3", trajectory.trajectory_id, "positive");
                    setFeedbackNote("Saved: Agreed (True Positive)");
                  }}
                >
                  ✓ Agree
                </button>
                <button
                  className="btn-sm"
                  style={{ borderColor: "#dc2626", color: "#dc2626" }}
                  onClick={async () => {
                    await onSubmitLabel("R3", trajectory.trajectory_id, "negative");
                    setFeedbackNote("Saved: Disagreed (False Positive)");
                  }}
                >
                  ✗ False Alarm
                </button>
                {feedbackNote && (
                  <span style={{ fontSize: 12, color: "#15803d", fontWeight: 600 }}>{feedbackNote}</span>
                )}
              </div>
            )}

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
              <div className="tab-strip">
                <button
                  className={`tab-btn ${drawerTab === "transcript" ? "active" : ""}`}
                  onClick={() => setDrawerTab("transcript")}
                >
                  Step-by-Step Transcript ({steps.length} shown of {trajectory.num_steps})
                </button>
                <button
                  className={`tab-btn ${drawerTab === "patch" ? "active" : ""}`}
                  onClick={() => setDrawerTab("patch")}
                >
                  Final Git Patch ({trajectory.model_patch ? `${trajectory.model_patch.split("\n").length} lines` : "empty"})
                </button>
              </div>
            </div>

            {drawerTab === "transcript" ? (
              <>
                <StageTimelineRibbon
                  steps={steps}
                  activeStep={activeStep}
                  onJumpStep={jumpToStep}
                />
                <div ref={listRef} style={{ flex: 1, overflowY: "auto", paddingRight: 4 }}>
                  {steps.map((step) => (
                    <StepCard
                      key={step.step_id}
                      step={step}
                      highlighted={activeStep === step.step_number}
                      evidenceSnippet={currentFinding?.span_text ?? ""}
                    />
                  ))}
                </div>
              </>
            ) : (
              <div style={{ flex: 1, overflowY: "auto" }}>
                <UnifiedDiffView patch={trajectory.model_patch} />
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
};

export const StepCard: React.FC<{
  step: StepItem;
  highlighted: boolean;
  evidenceSnippet: string;
}> = ({ step, highlighted, evidenceSnippet }) => {
  const hasError = step.tool_calls.some((c) => c.is_error || (c.exit_code ?? 0) !== 0);
  return (
    <div
      data-step={step.step_number}
      className={`step-card ${highlighted ? "highlighted" : ""} ${hasError ? "has-error" : ""}`}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
        <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
          <span className="badge">Turn #{step.step_number}</span>
          <span className="badge info">{step.stage_hint}</span>
          {step.tool_calls.map((c) => (
            <span key={c.tool_call_id} className={`badge ${c.is_error ? "danger" : ""}`}>
              {c.tool_name}
              {c.is_error ? " · error" : ""}
            </span>
          ))}
        </div>
        <span className="meta-pill">{step.tokens} tok</span>
      </div>

      {step.thinking && (
        <details style={{ marginTop: 8 }}>
          <summary style={{ cursor: "pointer", color: "#6d28d9", fontSize: 12, fontWeight: 500 }}>
            Agent internal thought ({step.thinking.length} chars)
          </summary>
          <pre className="mono-pre light" style={{ marginTop: 6 }}>
            {highlightEvidence(step.thinking, evidenceSnippet)}
          </pre>
        </details>
      )}

      {step.content && (
        <div style={{ marginTop: 8, fontSize: 13, whiteSpace: "pre-wrap", color: "var(--text)" }}>
          {highlightEvidence(step.content, evidenceSnippet)}
        </div>
      )}

      {step.tool_calls.map((call) => (
        <div key={call.tool_call_id} style={{ marginTop: 8 }}>
          <div style={{ fontSize: 11.5, fontWeight: 600, color: "var(--muted)", marginBottom: 3 }}>
            Tool Call: <code>{call.tool_name}</code>
            {call.target_path ? ` · ${call.target_path}` : ""}
          </div>
          {call.command && (
            <pre className="mono-pre">{highlightEvidence(call.command, evidenceSnippet)}</pre>
          )}
          {call.output && (
            <details open={Boolean(call.is_error)}>
              <summary
                style={{
                  cursor: "pointer",
                  fontSize: 11.5,
                  color: call.is_error ? "#dc2626" : "var(--muted)",
                  marginTop: 5,
                  fontWeight: call.is_error ? 600 : 500,
                }}
              >
                {call.is_error ? "Tool error output" : "Tool stdout"} ({call.output_chars ?? call.output.length} chars)
              </summary>
              <pre className="mono-pre light" style={{ marginTop: 4 }}>
                {highlightEvidence(call.output, evidenceSnippet)}
              </pre>
            </details>
          )}
        </div>
      ))}
    </div>
  );
};
