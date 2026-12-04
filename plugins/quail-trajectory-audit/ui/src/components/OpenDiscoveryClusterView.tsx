import React from "react";

interface Cluster {
  label: string;
  count: number;
  trajectory_ids: string[];
}

interface Props {
  clusters: Cluster[];
  onSelectTrajectory: (trajectoryId: string) => void;
}

export const OpenDiscoveryClusterView: React.FC<Props> = ({
  clusters,
  onSelectTrajectory,
}) => {
  return (
    <div className="card" data-testid="open-discovery-cluster-view">
      <div className="card-header">
        <div className="card-title-block">
          <h2 className="card-title">Recurring Failure Clusters — Click Any Sample Trace</h2>
          <p className="card-subtitle">
            Groups failed rollouts into recurring themes so you can sample 2–3 real trajectories per theme before writing a new rule or reward adjustment.
          </p>
        </div>
      </div>

      <div className="grid-3">
        {clusters.map((cluster) => (
          <div
            key={cluster.label}
            style={{
              border: "1px solid var(--border)",
              borderRadius: 8,
              padding: 12,
              background: "#fbfcfd",
              display: "flex",
              flexDirection: "column",
              justifyContent: "space-between",
              gap: 10,
            }}
          >
            <div>
              <span className="badge warn" style={{ marginBottom: 6 }}>
                {cluster.count} rollouts
              </span>
              <div style={{ fontWeight: 600, fontSize: 13.5, color: "var(--text)" }}>
                {cluster.label}
              </div>
            </div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {cluster.trajectory_ids.slice(0, 4).map((tid, idx) => (
                <button
                  key={tid}
                  className="btn-sm"
                  onClick={() => onSelectTrajectory(tid)}
                >
                  Trace #{idx + 1} →
                </button>
              ))}
            </div>
          </div>
        ))}
        {clusters.length === 0 && (
          <div style={{ color: "var(--muted)" }}>No clusters detected.</div>
        )}
      </div>
    </div>
  );
};
