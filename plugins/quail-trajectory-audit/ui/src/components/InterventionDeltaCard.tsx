import React from "react";

interface Props {
  scoreboard: Array<Record<string, unknown>>;
}

export const InterventionDeltaCard: React.FC<Props> = ({ scoreboard }) => {
  const row = scoreboard[0];
  if (!row) {
    return null;
  }
  const num = (k: string) => Number(row[k] ?? 0);
  const deltaR = num("delta_reward");
  const earlyStop = num("early_stop_guardrail_rate");

  return (
    <div className="card" data-testid="intervention-delta-card">
      <div className="card-header">
        <h2 className="card-title">
          C1 · Matched-Task Delta (ckpt {String(row.ckpt_a)} → {String(row.ckpt_b)} ·{" "}
          {String(row.matched_tasks)} tasks)
        </h2>
        <span className={`badge ${earlyStop > 0.1 ? "warn" : "ok"}`}>
          early-stop guardrail {(earlyStop * 100).toFixed(1)}%
        </span>
      </div>
      <div className="kpi-strip">
        <div className="kpi-box">
          <div className="kpi-label">Δ Reward</div>
          <div className="kpi-val" style={{ color: deltaR >= 0 ? "var(--verify)" : "var(--danger)" }}>
            {deltaR >= 0 ? "+" : ""}
            {(deltaR * 100).toFixed(1)}%
          </div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">0→1 Gain</div>
          <div className="kpi-val">{(num("gain_0_to_1_rate") * 100).toFixed(1)}%</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">1→0 Regr</div>
          <div className="kpi-val">{(num("regression_1_to_0_rate") * 100).toFixed(1)}%</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">Δ Tokens</div>
          <div className="kpi-val">{Math.round(num("mean_delta_tokens"))}</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">Loop Rate</div>
          <div className="kpi-val">
            {(num("loop_rate_before") * 100).toFixed(0)}%→{(num("loop_rate_after") * 100).toFixed(0)}%
          </div>
        </div>
      </div>
    </div>
  );
};
