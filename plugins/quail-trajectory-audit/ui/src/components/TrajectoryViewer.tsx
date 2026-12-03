import React, { useMemo, useRef, useState } from "react";
import type { FindingItem, StepItem, TrajectoryRecord } from "../types";
import { StageTimelineRibbon } from "./StageTimelineRibbon";

interface Props {
  trajectory: TrajectoryRecord | null;
  findings: FindingItem[];
  loading: boolean;
  onClose: () => void;
}

function highlightEvidence(text: string, snippet: string): React.ReactNode {
  if (!snippet || snippet.length < 4) return text;
  const idx = text.toLowerCase().indexOf(snippet.toLowerCase());
  if (idx === -1) return text;
  return (
    <>
      {text.slice(0, idx)}
      <mark className="evidence-span">{text.slice(idx, idx + snippet.length)}</mark>
      {text.slice(idx + snippet.length)}
    </>
  );
}

export const TrajectoryViewer: React.FC<Props> = ({
  trajectory,
  findings,
  loading,
  onClose,
}) => {
  const [activeStep, setActiveStep] = useState<number | null>(null);
  const [findingIdx, setFindingIdx] = useState(0);
  const [windowStart, setWindowStart] = useState(0);
  const listRef = useRef<HTMLDivElement | null>(null);

  const traceFindings = useMemo(() => {
    if (!trajectory) return [];
    return findings.filter((f) => f.trajectory_id === trajectory.trajectory_id);
  }, [trajectory, findings]);

  const currentFinding = traceFindings[findingIdx] ?? null;

  const jumpToStep = (stepNumber: number) => {
    setActiveStep(stepNumber);
    if (trajectory && trajectory.steps.length > 80) {
      const pos = trajectory.steps.findIndex((s) => s.step_number === stepNumber);
      if (pos >= 0) setWindowStart(Math.max(0, pos - 5));
    }
    requestAnimationFrame(() => {
      const el = listRef.current?.querySelector(`[data-step="${stepNumber}"]`);
      el?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  };

  if (!trajectory && !loading) return null;

  const steps = trajectory?.steps ?? [];
  const PAGE = 80;
  const visibleSteps = steps.length > PAGE ? steps.slice(windowStart, windowStart + PAGE) : steps;

  return (
    <div className="drawer-backdrop" onClick={onClose} data-testid="trajectory-viewer">
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="card-header" style={{ borderBottom: "1px solid var(--border)", paddingBottom: 8 }}>
          <div>
            <strong style={{ fontFamily: "var(--mono)", fontSize: 14 }}>
              {trajectory?.trajectory_id ?? "Loading…"}
            </strong>
            {trajectory && (
              <div style={{ display: "flex", gap: 6, marginTop: 4, flexWrap: "wrap" }}>
                <span className="meta-pill">ckpt {trajectory.checkpoint_step}</span>
                <span className="meta-pill">{trajectory.task_id}</span>
                <span className={`badge ${trajectory.reward >= 0.5 ? "ok" : "danger"}`}>
                  reward {trajectory.reward}
                </span>
                <span className="meta-pill">{trajectory.total_tokens} tok</span>
                <span className="meta-pill">{trajectory.num_steps} steps</span>
                {trajectory.fetch_ms !== undefined && (
                  <span className="meta-pill">O(1) {trajectory.fetch_ms}ms</span>
                )}
              </div>
            )}
          </div>
          <button className="btn-sm" onClick={onClose}>
            Close
          </button>
        </div>

        {loading && <div style={{ padding: 20, color: "var(--muted)" }}>Fetching trajectory…</div>}

        {trajectory && (
          <>
            <StageTimelineRibbon
              steps={steps}
              activeStep={activeStep}
              onJumpStep={jumpToStep}
            />

            {traceFindings.length > 0 && (
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                  padding: "6px 8px",
                  background: "#fef2f2",
                  border: "1px solid #fecaca",
                  borderRadius: 4,
                  marginBottom: 8,
                }}
              >
                <span style={{ fontSize: 12 }}>
                  <span className="badge danger">{currentFinding?.query_id}</span>{" "}
                  <strong>{currentFinding?.label}</strong>
                  {currentFinding?.span_text && (
                    <span style={{ fontFamily: "var(--mono)", marginLeft: 6 }}>
                      “{currentFinding.span_text.slice(0, 80)}”
                    </span>
                  )}
                </span>
                <div style={{ display: "flex", gap: 4 }}>
                  <button
                    className="btn-sm"
                    onClick={() => {
                      const next = (findingIdx - 1 + traceFindings.length) % traceFindings.length;
                      setFindingIdx(next);
                      jumpToStep(traceFindings[next].step_number);
                    }}
                  >
                    Prev
                  </button>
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
                </div>
              </div>
            )}

            {steps.length > PAGE && (
              <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 6 }}>
                <span className="meta-pill">
                  Showing steps {windowStart + 1}–{Math.min(steps.length, windowStart + PAGE)} of {steps.length}
                </span>
                <button
                  className="btn-sm"
                  disabled={windowStart === 0}
                  onClick={() => setWindowStart(Math.max(0, windowStart - PAGE))}
                >
                  Prev {PAGE}
                </button>
                <button
                  className="btn-sm"
                  disabled={windowStart + PAGE >= steps.length}
                  onClick={() => setWindowStart(windowStart + PAGE)}
                >
                  Next {PAGE}
                </button>
              </div>
            )}

            <div ref={listRef} style={{ flex: 1, overflowY: "auto", paddingRight: 4 }}>
              {visibleSteps.map((step) => (
                <StepCard
                  key={step.step_id}
                  step={step}
                  highlighted={activeStep === step.step_number}
                  evidenceSnippet={
                    currentFinding && currentFinding.step_number === step.step_number
                      ? currentFinding.span_text
                      : currentFinding?.span_text ?? ""
                  }
                />
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
};

const StepCard: React.FC<{
  step: StepItem;
  highlighted: boolean;
  evidenceSnippet: string;
}> = ({ step, highlighted, evidenceSnippet }) => {
  return (
    <div
      data-step={step.step_number}
      className={`step-card ${highlighted ? "highlighted" : ""}`}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <span className="badge">#{step.step_number}</span>
          <span className="badge">{step.stage_hint}</span>
          <span className="meta-pill">{step.tokens} tok</span>
          {step.mean_entropy !== null && (
            <span className="meta-pill">H={Number(step.mean_entropy).toFixed(2)}</span>
          )}
          {step.line_rep_ratio >= 0.35 && (
            <span className="badge warn">rep {(step.line_rep_ratio * 100).toFixed(0)}%</span>
          )}
        </div>
      </div>

      {step.thinking && (
        <details style={{ marginTop: 6 }}>
          <summary style={{ cursor: "pointer", fontSize: 11, color: "var(--muted)" }}>
            &lt;think&gt; ({step.think_tokens} tok)
          </summary>
          <pre className="mono-pre">{highlightEvidence(step.thinking, evidenceSnippet)}</pre>
        </details>
      )}

      {step.content && (
        <div style={{ marginTop: 6, whiteSpace: "pre-wrap" }}>
          {highlightEvidence(step.content, evidenceSnippet)}
        </div>
      )}

      {step.tool_calls.map((call) => (
        <div
          key={call.tool_call_id}
          style={{
            marginTop: 6,
            padding: "5px 8px",
            borderRadius: 4,
            border: "1px solid var(--border)",
            background: "#f8fafc",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontFamily: "var(--mono)", fontSize: 11, fontWeight: 600 }}>
              {call.tool_name} {call.command || call.target_path}
            </span>
            <span className={`badge ${call.is_error ? "danger" : "ok"}`}>
              exit {call.exit_code ?? 0}
            </span>
          </div>
          {call.output && (
            <details style={{ marginTop: 4 }}>
              <summary style={{ cursor: "pointer", fontSize: 11, color: "var(--muted)" }}>
                output ({call.output_chars ?? call.output.length} chars)
              </summary>
              <pre className="mono-pre">{highlightEvidence(call.output, evidenceSnippet)}</pre>
            </details>
          )}
        </div>
      ))}
    </div>
  );
};
