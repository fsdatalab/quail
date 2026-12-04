import React from "react";

interface Props {
  scoreboard: Array<Record<string, unknown>>;
}

export const InterventionDeltaCard: React.FC<Props> = ({ scoreboard }) => {
  return (
    <div className="card" data-testid="intervention-delta-card">
      <div className="card-header">
        <div className="card-title-block">
          <h2 className="card-title">Checkpoint-to-Checkpoint Scoreboard (Step 1,000 → Step 4,000)</h2>
          <p className="card-subtitle">
            Net change between the earliest and latest checkpoints on resolve rate, response length, loop frequency, and matched issue flips.
          </p>
        </div>
      </div>
      <div className="kpi-strip">
        {scoreboard.map((row) => {
          const metric = String(row.metric ?? "");
          const a = Number(row.ckpt_a ?? 0);
          const b = Number(row.ckpt_b ?? 0);
          const delta = Number(row.delta ?? b - a);
          const lowerIsBetter =
            metric.toLowerCase().includes("token") || metric.toLowerCase().includes("loop");
          const isGood = lowerIsBetter ? delta <= 0 : delta >= 0;
          const isPct =
            metric.toLowerCase().includes("rate") || metric.toLowerCase().includes("pass");
          const fmt = (v: number) =>
            isPct ? `${(v * 100).toFixed(1)}%` : Math.abs(v) >= 100 ? Math.round(v).toLocaleString() : `${v}`;
          return (
            <div key={metric} className="kpi-box">
              <div className="kpi-label">{metric}</div>
              <div className="kpi-val" style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
                <span>{fmt(b)}</span>
                <span className={`badge ${isGood ? "ok" : "danger"}`}>
                  {delta >= 0 ? "+" : ""}
                  {fmt(delta)}
                </span>
              </div>
              <div className="kpi-sub">from {fmt(a)} at earliest ckpt</div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
