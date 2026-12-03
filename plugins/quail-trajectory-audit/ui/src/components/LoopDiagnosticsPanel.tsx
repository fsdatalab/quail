import React from "react";

interface Props {
  toolLoops: Array<Record<string, unknown>>;
  trends: Array<Record<string, unknown>>;
  onSelectTrajectory: (trajectoryId: string) => void;
}

export const LoopDiagnosticsPanel: React.FC<Props> = ({
  toolLoops,
  trends,
  onSelectTrajectory,
}) => {
  const bySignature = new Map<string, { sig: string; count: number; sampleTraj: string; kind: string }>();
  for (const row of toolLoops) {
    const sig = String(row.command_signature ?? "");
    const existing = bySignature.get(sig) ?? {
      sig,
      count: 0,
      sampleTraj: String(row.trajectory_id ?? ""),
      kind: String(row.loop_kind ?? "tool_loop"),
    };
    existing.count += 1;
    bySignature.set(sig, existing);
  }
  const topClusters = Array.from(bySignature.values())
    .sort((a, b) => b.count - a.count)
    .slice(0, 8);

  const latestTrend = trends[trends.length - 1];

  return (
    <div className="card" data-testid="loop-diagnostics-panel">
      <div className="card-header">
        <h2 className="card-title">L1–L4 · Loop Diagnostics</h2>
        {latestTrend && (
          <div style={{ display: "flex", gap: 6 }}>
            <span className="badge warn">
              tool loops {(Number(latestTrend.tool_loop_rate ?? 0) * 100).toFixed(1)}%
            </span>
            <span className="badge danger">
              token loops {(Number(latestTrend.token_loop_rate ?? 0) * 100).toFixed(1)}%
            </span>
            <span className="meta-pill">
              wasted tok {(Number(latestTrend.loop_token_share ?? 0) * 100).toFixed(1)}%
            </span>
          </div>
        )}
      </div>

      <table className="data-table">
        <thead>
          <tr>
            <th>Command Signature</th>
            <th>Kind</th>
            <th>Traces</th>
            <th>Inspect</th>
          </tr>
        </thead>
        <tbody>
          {topClusters.map((item) => (
            <tr
              key={item.sig}
              className="clickable"
              onClick={() => onSelectTrajectory(item.sampleTraj)}
            >
              <td>{item.sig.slice(0, 52)}</td>
              <td>
                <span className="badge warn">{item.kind}</span>
              </td>
              <td>{item.count}</td>
              <td>{item.sampleTraj}</td>
            </tr>
          ))}
          {topClusters.length === 0 && (
            <tr>
              <td colSpan={4} style={{ color: "var(--muted)" }}>
                No repeated command signatures detected.
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
};
