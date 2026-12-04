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

const BUCKET_META: Record<string, { label: string; owner: string; tone: string }> = {
  data_env_verifier: {
    label: "Verifier / Test Gap",
    owner: "Improve prompt verification step or add negative tests",
    tone: "danger",
  },
  policy_prompt_tool: {
    label: "Harness / Tool Loop",
    owner: "Add loop-breaker or improve tool error feedback",
    tone: "warn",
  },
  training_capability: {
    label: "Policy / Step Budget",
    owner: "Add turn-budget countdown or train on shorter expert traces",
    tone: "info",
  },
  infrastructure: {
    label: "Infra / API Timeout",
    owner: "Exclude from RL loss & add retries in rollout harness",
    tone: "",
  },
};

export const RootCauseMatrix: React.FC<Props> = ({ matrix, onSelectTrajectory }) => {
  const total = Math.max(1, matrix.reduce((acc, m) => acc + m.count, 0));

  return (
    <div className="card" data-testid="root-cause-matrix">
      <div className="card-header">
        <div className="card-title-block">
          <h2 className="card-title">Root-Cause Breakdown — Who Owns Each Failure Mode?</h2>
          <p className="card-subtitle">
            Separates model/policy failures from harness loops, weak self-testing, and infrastructure timeouts so you fix the highest-leverage bottleneck first.
          </p>
        </div>
      </div>

      <table className="data-table">
        <thead>
          <tr>
            <th>Failure Behavior</th>
            <th>Owner Bucket</th>
            <th>Count &amp; Share</th>
            <th>Recommended Fix</th>
            <th>Real Evidence</th>
          </tr>
        </thead>
        <tbody>
          {matrix.map((item) => {
            const meta = BUCKET_META[item.bucket] ?? {
              label: item.bucket,
              owner: "Inspect sample trace",
              tone: "",
            };
            const share = Math.round((item.count / total) * 100);
            return (
              <tr
                key={`${item.behavior}-${item.bucket}`}
                className="clickable"
                onClick={() => {
                  if (item.sample_trajectory_id) onSelectTrajectory(item.sample_trajectory_id);
                }}
              >
                <td style={{ fontWeight: 600 }}>{item.behavior}</td>
                <td>
                  <span className={`badge ${meta.tone}`}>{meta.label}</span>
                </td>
                <td style={{ fontFamily: "var(--mono)", whiteSpace: "nowrap" }}>
                  <strong>{item.count}</strong> ({share}%)
                </td>
                <td style={{ fontSize: 12, color: "var(--text-secondary)" }}>{meta.owner}</td>
                <td>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <span
                      style={{
                        maxWidth: 240,
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                        fontFamily: "var(--mono)",
                        fontSize: 11.5,
                        color: "var(--muted)",
                      }}
                    >
                      {item.sample_quote || "—"}
                    </span>
                    <button
                      className="btn-sm"
                      onClick={(e) => {
                        e.stopPropagation();
                        if (item.sample_trajectory_id) onSelectTrajectory(item.sample_trajectory_id);
                      }}
                    >
                      Inspect →
                    </button>
                  </div>
                </td>
              </tr>
            );
          })}
          {matrix.length === 0 && (
            <tr>
              <td colSpan={5} style={{ color: "var(--muted)", padding: 14 }}>
                No root-cause buckets populated.
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
};
