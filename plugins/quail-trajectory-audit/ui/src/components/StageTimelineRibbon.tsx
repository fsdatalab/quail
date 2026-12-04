import React from "react";
import type { StepItem } from "../types";

interface Props {
  steps: StepItem[];
  activeStep: number | null;
  onJumpStep: (stepNumber: number) => void;
}

const STAGE_META: Record<string, { color: string; label: string }> = {
  search: { color: "#0284c7", label: "Explore / View" },
  plan: { color: "#7c3aed", label: "Think / Plan" },
  execute: { color: "#d97706", label: "Edit / Bash" },
  verify: { color: "#16a34a", label: "Test / Finish" },
};

export const StageTimelineRibbon: React.FC<Props> = ({
  steps,
  activeStep,
  onJumpStep,
}) => {
  if (steps.length === 0) return null;
  const totalTok = steps.reduce((acc, s) => acc + Math.max(1, s.tokens), 0);

  return (
    <div style={{ marginBottom: 12 }} data-testid="stage-timeline-ribbon">
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: 5,
          flexWrap: "wrap",
          gap: 6,
        }}
      >
        <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--muted)" }}>
          Execution Timeline (click any block to jump to that step)
        </span>
        <div className="legend-row" style={{ fontSize: 11 }}>
          {Object.entries(STAGE_META).map(([key, meta]) => (
            <span key={key}>
              <span className="legend-dot" style={{ background: meta.color }} />
              {meta.label}
            </span>
          ))}
          <span>
            <span className="legend-dot" style={{ background: "#dc2626" }} />
            Tool Error
          </span>
        </div>
      </div>

      <div
        style={{
          display: "flex",
          width: "100%",
          height: 18,
          borderRadius: 5,
          overflow: "hidden",
          border: "1px solid var(--border)",
          background: "#f1f5f9",
        }}
      >
        {steps.map((step) => {
          const pct = (Math.max(1, step.tokens) / totalTok) * 100;
          const hasErr = step.tool_calls.some((c) => c.is_error || (c.exit_code ?? 0) !== 0);
          const color = hasErr
            ? "#dc2626"
            : STAGE_META[step.stage_hint]?.color ?? "#64748b";
          const isActive = activeStep === step.step_number;
          return (
            <button
              key={step.step_id}
              title={`Step #${step.step_number} · ${STAGE_META[step.stage_hint]?.label ?? step.stage_hint} · ${step.tokens} tok${hasErr ? " · ERROR" : ""}`}
              onClick={() => onJumpStep(step.step_number)}
              style={{
                width: `${pct}%`,
                minWidth: 5,
                height: "100%",
                border: "none",
                borderRight: "1px solid rgba(255,255,255,0.45)",
                padding: 0,
                background: color,
                opacity: isActive ? 1 : 0.82,
                outline: isActive ? "2px solid #0f172a" : "none",
                outlineOffset: -2,
                cursor: "pointer",
              }}
            />
          );
        })}
      </div>
    </div>
  );
};
