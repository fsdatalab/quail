import React from "react";

interface MatrixItem {
  behavior: string;
  bucket: string;
  count: number;
  sample_quote: string;
  sample_trajectory_id: string;
}

interface Props {
  matrix: MatrixItem[];
  onSelectTrajectory: (trajectoryId: string) => void;
}

const BUCKET_LABELS: Record<string, string> = {
  training_capability: "Training / Capability",
  data_env_verifier: "Data / Verifier",
  policy_prompt_tool: "Policy / Prompt / Tool",
  infrastructure: "Infrastructure",
};

export const RootCauseMatrix: React.FC<Props> = ({ matrix, onSelectTrajectory }) => {
  return (
    <div className="card" data-testid="root-cause-matrix">
      <div className="card-header">
        <h2 className="card-title">R3 · Root-Cause Attribution Matrix</h2>
      </div>
      <table className="data-table">
        <thead>
          <tr>
            <th>Observed Behavior</th>
            <th>Investigation Bucket</th>
            <th>Count</th>
            <th>Evidence Span</th>
          </tr>
        </thead>
        <tbody>
          {matrix.map((item) => (
            <tr
              key={`${item.behavior}-${item.bucket}`}
              className="clickable"
              onClick={() => {
                if (item.sample_trajectory_id) onSelectTrajectory(item.sample_trajectory_id);
              }}
            >
              <td>{item.behavior}</td>
              <td>
                <span className="badge">{BUCKET_LABELS[item.bucket] ?? item.bucket}</span>
              </td>
              <td>{item.count}</td>
              <td style={{ maxWidth: 320, overflow: "hidden", textOverflow: "ellipsis" }}>
                {item.sample_quote || "—"}
              </td>
            </tr>
          ))}
          {matrix.length === 0 && (
            <tr>
              <td colSpan={4} style={{ color: "var(--muted)" }}>
                No root-cause buckets populated.
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
};
