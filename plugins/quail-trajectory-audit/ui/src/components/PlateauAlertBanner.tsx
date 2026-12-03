import React from "react";
import type { GrpoRow, PlateauRow } from "../types";

interface Props {
  plateaus: PlateauRow[];
  grpo: GrpoRow[];
  onJumpRange: (range: [number, number]) => void;
}

export const PlateauAlertBanner: React.FC<Props> = ({
  plateaus,
  grpo,
  onJumpRange,
}) => {
  const alerts = plateaus.filter((p) => p.alert_status !== "normal");
  const highZeroAdv = grpo.filter((g) => g.zero_advantage_rate >= 0.35);

  if (alerts.length === 0 && highZeroAdv.length === 0) {
    return null;
  }

  const flaggedSteps = [
    ...alerts.map((a) => a.checkpoint_step),
    ...highZeroAdv.map((g) => g.checkpoint_step),
  ];
  const minStep = Math.min(...flaggedSteps);
  const maxStep = Math.max(...flaggedSteps);

  return (
    <div
      className="card"
      data-testid="plateau-alert-banner"
      style={{
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 10,
        background: "#fff7ed",
        borderColor: "#fed7aa",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        {alerts.length > 0 && (
          <span className="badge danger">
            M3 Plateau/Bloat · steps {alerts.map((a) => a.checkpoint_step).join(", ")}
          </span>
        )}
        {highZeroAdv.length > 0 && (
          <span className="badge warn">
            M4 GRPO Zero-Adv ≥35% · steps {highZeroAdv.map((g) => g.checkpoint_step).join(", ")}
          </span>
        )}
      </div>
      <button
        className="btn-sm"
        onClick={() => onJumpRange([minStep, maxStep])}
      >
        Filter steps {minStep}–{maxStep}
      </button>
    </div>
  );
};
