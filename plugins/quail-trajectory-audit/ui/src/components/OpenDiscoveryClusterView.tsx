import React from "react";

interface Props {
  clusters: Array<{ label: string; count: number; trajectory_ids: string[] }>;
  onSelectTrajectory: (trajectoryId: string) => void;
}

export const OpenDiscoveryClusterView: React.FC<Props> = ({
  clusters,
  onSelectTrajectory,
}) => {
  return (
    <div className="card" data-testid="open-discovery-clusters">
      <div className="card-header">
        <h2 className="card-title">D1 · Open-Ended Anomaly Discovery</h2>
        <span className="meta-pill">{clusters.length} novel clusters</span>
      </div>
      {clusters.length === 0 ? (
        <div style={{ color: "var(--muted)" }}>No novel out-of-taxonomy anomalies detected.</div>
      ) : (
        <table className="data-table">
          <thead>
            <tr>
              <th>Discovered Pattern</th>
              <th>Hits</th>
              <th>Sample Traces</th>
            </tr>
          </thead>
          <tbody>
            {clusters.map((c) => (
              <tr key={c.label}>
                <td>{c.label}</td>
                <td>{c.count}</td>
                <td>
                  <div style={{ display: "flex", gap: 4 }}>
                    {c.trajectory_ids.slice(0, 3).map((tid) => (
                      <button
                        key={tid}
                        className="btn-sm"
                        onClick={() => onSelectTrajectory(tid)}
                      >
                        {tid}
                      </button>
                    ))}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
};
