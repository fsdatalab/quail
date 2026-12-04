import React from "react";
import type { StepItem } from "../types";

interface Props {
  steps: StepItem[];
  activeStep: number | null;
  linkedSteps?: Set<number>;
  loopSteps?: Set<number>;
  onJumpStep: (stepNumber: number) => void;
}

export const StageTimelineRibbon: React.FC<Props> = ({
  steps,
  activeStep,
  linkedSteps,
  loopSteps,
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
        <span style={{ fontSize: 11.5, fontWeight: 500, color: "var(--muted)" }}>
          Timeline (click any turn to move focus)
        </span>
        <div className="legend-row" style={{ fontSize: 11 }}>
          <span>
            <span className="legend-dot" style={{ background: "#2563eb" }} />
            Focus
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#93c5fd" }} />
            Causally linked
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#475569" }} />
            Edit / Test
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#dc2626" }} />
            Loop / Error
          </span>
        </div>
      </div>

      <div
        style={{
          display: "flex",
          width: "100%",
          height: 14,
          borderRadius: 4,
          overflow: "hidden",
          border: "1px solid var(--border)",
          background: "#f1f5f9",
        }}
      >
        {steps.map((step) => {
          const pct = (Math.max(1, step.tokens) / totalTok) * 100;
          const hasErr = step.tool_calls.some((c) => c.is_error || (c.exit_code ?? 0) !== 0);
          const isLoop = Boolean(loopSteps?.has(step.step_number));
          const isFocus = activeStep === step.step_number;
          const isLinked = Boolean(linkedSteps?.has(step.step_number));
          const isKey = step.stage_hint === "execute" || step.stage_hint === "verify";

          let color = "#cbd5e1";
          if (isFocus) color = "#2563eb";
          else if (isLoop || hasErr) color = "#dc2626";
          else if (isLinked) color = "#93c5fd";
          else if (isKey) color = "#475569";

          return (
            <button
              key={step.step_id}
              title={`Turn #${step.step_number} · ${step.stage_hint}${isLoop ? " · stuck loop" : ""}${hasErr ? " · error" : ""}${isLinked ? " · causally linked to focus" : ""}`}
              onClick={() => onJumpStep(step.step_number)}
              style={{
                width: `${pct}%`,
                minWidth: 4,
                height: "100%",
                border: "none",
                borderRight: "1px solid rgba(255,255,255,0.65)",
                padding: 0,
                background: color,
                cursor: "pointer",
              }}
            />
          );
        })}
      </div>
    </div>
  );
};
