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
  const bySignature = new Map<
    string,
    { sig: string; count: number; maxRep: number; sampleTraj: string; sampleTask: string; kind: string }
  >();
  for (const row of toolLoops) {
    const sig = String(row.command_signature ?? "");
    const rep = Number(row.repeat_count ?? 1);
    const existing = bySignature.get(sig) ?? {
      sig,
      count: 0,
      maxRep: rep,
      sampleTraj: String(row.trajectory_id ?? ""),
      sampleTask: String(row.task_id ?? row.trajectory_id ?? ""),
      kind: String(row.loop_kind ?? "repeated_command"),
    };
    existing.count += 1;
    if (rep > existing.maxRep) existing.maxRep = rep;
    bySignature.set(sig, existing);
  }
  const topClusters = Array.from(bySignature.values())
    .sort((a, b) => b.count - a.count || b.maxRep - a.maxRep)
    .slice(0, 10);

  const latestTrend = trends[trends.length - 1];

  return (
    <div className="card" data-testid="loop-diagnostics-panel">
      <div className="card-header">
        <div className="card-title-block">
          <h2 className="card-title">Repeated Tool Call Loops — Exact Commands Where Agents Get Stuck</h2>
          <p className="card-subtitle">
            Lists the exact bash or editor commands agents repeated most often without making progress. Click any row to open the stuck trace.
          </p>
        </div>
        {latestTrend && (
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            <span className="badge warn">
              Latest loop rate: {(Number(latestTrend.tool_loop_rate ?? 0) * 100).toFixed(1)}%
            </span>
            <span className="meta-pill">
              Wasted token share: {(Number(latestTrend.loop_token_share ?? 0) * 100).toFixed(1)}%
            </span>
          </div>
        )}
      </div>

      <table className="data-table">
        <thead>
          <tr>
            <th>Repeated Tool &amp; Command</th>
            <th>Loop Type</th>
            <th>Rollouts</th>
            <th>Max Repeats</th>
            <th>Example Issue</th>
          </tr>
        </thead>
        <tbody>
          {topClusters.map((item) => (
            <tr
              key={item.sig}
              className="clickable"
              onClick={() => onSelectTrajectory(item.sampleTraj)}
            >
              <td style={{ fontFamily: "var(--mono)", fontSize: 12 }}>
                {item.sig.slice(0, 72)}
              </td>
              <td>
                <span className={`badge ${item.kind === "stuck_in_loop_error" ? "danger" : "warn"}`}>
                  {item.kind === "stuck_in_loop_error" ? "Harness aborted loop" : "Repeated command"}
                </span>
              </td>
              <td style={{ fontFamily: "var(--mono)" }}>{item.count}</td>
              <td style={{ fontFamily: "var(--mono)" }}>{item.maxRep}×</td>
              <td>
                <button
                  className="btn-sm"
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectTrajectory(item.sampleTraj);
                  }}
                >
                  Inspect {item.sampleTask.slice(0, 26)} →
                </button>
              </td>
            </tr>
          ))}
          {topClusters.length === 0 && (
            <tr>
              <td colSpan={5} style={{ color: "var(--muted)", padding: 14 }}>
                No repeated command signatures detected.
              </td>
            </tr>
          )}
        </tbody>
      </table>

      <div className="action-callout">
        <span>
          <strong>How to act:</strong> Add a harness guard that detects 3 consecutive identical tool calls and injects a corrective message (<em>“You ran this exact command 3 times with the same result; try a different file or strategy”</em>).
        </span>
      </div>
    </div>
  );
};
