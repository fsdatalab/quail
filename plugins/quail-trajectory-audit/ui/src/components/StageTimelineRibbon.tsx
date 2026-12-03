import React from "react";
import type { StepItem } from "../types";

interface Props {
  steps: StepItem[];
  activeStep: number | null;
  onJumpStep: (stepNumber: number) => void;
}

const STAGE_COLORS: Record<string, string> = {
  search_localization: "var(--search)",
  planning: "var(--plan)",
  execution: "var(--exec)",
  verification: "var(--verify)",
};

export const StageTimelineRibbon: React.FC<Props> = ({
  steps,
  activeStep,
  onJumpStep,
}) => {
  if (steps.length === 0) return null;

  return (
    <div data-testid="stage-timeline-ribbon" style={{ marginBottom: 8 }}>
      <div
        style={{
          display: "flex",
          gap: 2,
          height: 18,
          alignItems: "stretch",
          background: "var(--surface-alt)",
          padding: 2,
          borderRadius: 4,
          border: "1px solid var(--border)",
        }}
      >
        {steps.map((step) => {
          const hasError = step.tool_calls.some((c) => c.is_error);
          const isLoop = step.line_rep_ratio >= 0.45;
          const isActive = activeStep === step.step_number;
          return (
            <button
              key={step.step_id}
              title={`Step ${step.step_number} · ${step.stage_hint} · ${step.tokens} tok`}
              onClick={() => onJumpStep(step.step_number)}
              style={{
                flex: Math.max(1, step.tokens),
                minWidth: 4,
                border: isActive ? "2px solid var(--text)" : "none",
                borderTop: hasError
                  ? "3px solid var(--danger)"
                  : isLoop
                  ? "3px solid var(--warn)"
                  : "none",
                background: STAGE_COLORS[step.stage_hint] ?? "#94a3b8",
                borderRadius: 2,
                padding: 0,
                cursor: "pointer",
              }}
            />
          );
        })}
      </div>
      <div style={{ display: "flex", gap: 10, marginTop: 4, fontSize: 11, color: "var(--muted)" }}>
        <span>■ Search</span>
        <span style={{ color: "var(--plan)" }}>■ Plan</span>
        <span style={{ color: "var(--exec)" }}>■ Execute</span>
        <span style={{ color: "var(--verify)" }}>■ Verify</span>
        <span style={{ color: "var(--danger)" }}>▬ Error</span>
      </div>
    </div>
  );
};
