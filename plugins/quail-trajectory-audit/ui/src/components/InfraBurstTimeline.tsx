import React from "react";

interface Props {
  bursts: Array<Record<string, unknown>>;
}

export const InfraBurstTimeline: React.FC<Props> = ({ bursts }) => {
  const maxRate = Math.max(
    0.05,
    ...bursts.map((b) => Number(b.infra_error_rate ?? 0))
  );
  const totalInfra = bursts.reduce((acc, b) => acc + Number(b.infra_errors ?? 0), 0);

  return (
    <div className="card" data-testid="infra-burst-timeline">
      <div className="card-header">
        <div className="card-title-block">
          <h2 className="card-title">Infrastructure &amp; API Timeout Spikes</h2>
          <p className="card-subtitle">
            Checks whether failures clustered on specific checkpoints due to API timeouts or sandbox crashes rather than model regressions.
          </p>
        </div>
        <span className={`badge ${totalInfra > 0 ? "warn" : "ok"}`}>
          {totalInfra} infra failure{totalInfra === 1 ? "" : "s"}
        </span>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 9 }}>
        {bursts.map((b, i) => {
          const rate = Number(b.infra_error_rate ?? 0);
          const count = Number(b.infra_errors ?? 0);
          const total = Number(b.total_trajectories ?? 0);
          const pct = Math.min(100, (rate / maxRate) * 100);
          return (
            <div
              key={`${b.checkpoint_step}-${i}`}
              style={{ display: "flex", alignItems: "center", gap: 10 }}
            >
              <span style={{ fontFamily: "var(--mono)", fontSize: 12, width: 78, color: "var(--text-secondary)" }}>
                step {String(b.checkpoint_step)}
              </span>
              <div
                style={{
                  flex: 1,
                  height: 16,
                  background: "#f1f5f9",
                  borderRadius: 4,
                  overflow: "hidden",
                  border: "1px solid var(--border)",
                }}
              >
                <div
                  style={{
                    width: `${count > 0 ? Math.max(6, pct) : 0}%`,
                    height: "100%",
                    background: count > 0 ? "#dc2626" : "#16a34a",
                  }}
                />
              </div>
              <span style={{ fontFamily: "var(--mono)", fontSize: 12, width: 96, textAlign: "right" }}>
                {count}/{total} ({(rate * 100).toFixed(1)}%)
              </span>
            </div>
          );
        })}
      </div>

      <div className="action-callout">
        <span>
          <strong>How to act:</strong> Always mask <code>APITimeoutError</code> and <code>ServiceUnavailableError</code> rollouts out of RL advantage estimation so infra blips do not penalize valid agent trajectories.
        </span>
      </div>
    </div>
  );
};
