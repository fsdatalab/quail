import React from "react";
import type { StepItem } from "../types";

interface Props {
  steps: StepItem[];
  activeStep: number | null;
  linkedSteps?: Set<number>;
  loopSteps?: Set<number>;
  foldedSteps?: Set<number>;
  onJumpStep: (stepNumber: number) => void;
}

export const StageTimelineRibbon: React.FC<Props> = ({
  steps,
  activeStep,
  linkedSteps,
  loopSteps,
  foldedSteps,
  onJumpStep,
}) => {
  if (steps.length === 0) return null;
  const totalTok = steps.reduce((acc, s) => acc + Math.max(1, s.tokens), 0);

  return (
    <div className="timeline-bar" data-testid="stage-timeline-ribbon">
      {steps.map((step) => {
        const pct = (Math.max(1, step.tokens) / totalTok) * 100;
        const hasErr = step.tool_calls.some((c) => c.is_error || (c.exit_code ?? 0) !== 0);
        const isLoop = Boolean(loopSteps?.has(step.step_number));
        const isFocus = activeStep === step.step_number;
        const isLinked = Boolean(linkedSteps?.has(step.step_number));
        const isFolded = Boolean(foldedSteps?.has(step.step_number));
        const isKey = step.stage_hint === "execute" || step.stage_hint === "verify";

        let color = "#cbd5e1";
        if (isFocus) color = "#2563eb";
        else if (isLoop || hasErr) color = "#dc2626";
        else if (isLinked) color = "#93c5fd";
        else if (isFolded) color = "#e2e8f0";
        else if (isKey) color = "#475569";

        return (
          <button
            key={step.step_id}
            title={`Turn #${step.step_number} · ${step.stage_hint}${isLoop ? " · loop" : ""}${hasErr ? " · error" : ""}${isLinked ? " · same artifact" : ""}${isFolded ? " · folded" : ""}`}
            onClick={() => onJumpStep(step.step_number)}
            style={{
              width: `${pct}%`,
              minWidth: 3,
              height: "100%",
              border: "none",
              borderRight: "1px solid rgba(255,255,255,0.7)",
              padding: 0,
              background: color,
              cursor: "pointer",
            }}
          />
        );
      })}
    </div>
  );
};
