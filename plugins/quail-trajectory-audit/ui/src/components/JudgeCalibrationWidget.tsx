import React, { useState } from "react";
import type { CalibrationSummary, FindingItem } from "../types";

interface Props {
  calibration: CalibrationSummary;
  candidates: FindingItem[];
  onSubmitLabel: (
    queryId: string,
    trajectoryId: string,
    humanLabel: "positive" | "negative"
  ) => Promise<void>;
  onSelectTrajectory: (trajectoryId: string) => void;
}

export const JudgeCalibrationWidget: React.FC<Props> = ({
  calibration,
  candidates,
  onSubmitLabel,
  onSelectTrajectory,
}) => {
  const [busyId, setBusyId] = useState<string | null>(null);

  const label = async (
    queryId: string,
    trajectoryId: string,
    verdict: "positive" | "negative"
  ) => {
    setBusyId(trajectoryId);
    try {
      await onSubmitLabel(queryId, trajectoryId, verdict);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="card" data-testid="judge-calibration-widget">
      <div className="card-header">
        <h2 className="card-title">J1 · Judge Calibration (SlateDB Persistent)</h2>
        <span className="meta-pill">{calibration.num_labeled} human labels</span>
      </div>

      <div className="kpi-strip" style={{ marginBottom: 10 }}>
        <div className="kpi-box">
          <div className="kpi-label">TPR</div>
          <div className="kpi-val">{(calibration.tpr * 100).toFixed(1)}%</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">TNR</div>
          <div className="kpi-val">{(calibration.tnr * 100).toFixed(1)}%</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">F1</div>
          <div className="kpi-val">{(calibration.f1 * 100).toFixed(1)}%</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">Cohen κ</div>
          <div className="kpi-val">{calibration.cohen_kappa.toFixed(2)}</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">ECE</div>
          <div className="kpi-val">{(calibration.ece ?? 0).toFixed(3)}</div>
        </div>
        <div className="kpi-box">
          <div className="kpi-label">TP / FP / TN / FN</div>
          <div className="kpi-val">
            {calibration.tp}/{calibration.fp}/{calibration.tn}/{calibration.fn}
          </div>
        </div>
      </div>

      <table className="data-table">
        <thead>
          <tr>
            <th>Query</th>
            <th>Trajectory</th>
            <th>Judge Label</th>
            <th>Human Audit</th>
          </tr>
        </thead>
        <tbody>
          {candidates.slice(0, 12).map((item) => (
            <tr key={`${item.query_id}-${item.trajectory_id}`}>
              <td>
                <span className="badge">{item.query_id}</span>
              </td>
              <td>
                <button
                  className="btn-sm"
                  onClick={() => onSelectTrajectory(item.trajectory_id)}
                >
                  {item.trajectory_id}
                </button>
              </td>
              <td>{item.label}</td>
              <td>
                <div style={{ display: "flex", gap: 4 }}>
                  <button
                    className="btn-sm"
                    disabled={busyId === item.trajectory_id}
                    onClick={() => label(item.query_id, item.trajectory_id, "positive")}
                  >
                    True Pos
                  </button>
                  <button
                    className="btn-sm"
                    disabled={busyId === item.trajectory_id}
                    onClick={() => label(item.query_id, item.trajectory_id, "negative")}
                  >
                    False Pos
                  </button>
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};
