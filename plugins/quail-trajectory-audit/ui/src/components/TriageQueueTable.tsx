import React, { useMemo, useState } from "react";

interface Props {
  errors: Array<Record<string, unknown>>;
  longOutliers: Array<Record<string, unknown>>;
  inefficientWinners: Array<Record<string, unknown>>;
  flips: Array<Record<string, unknown>>;
  novelClusters: Array<{ label: string; count: number; trajectory_ids: string[] }>;
  stepRange: [number, number] | null;
  onSelectTrajectory: (trajectoryId: string) => void;
  onSelectPair?: (trajA: string, trajB: string) => void;
}

type QueueTab = "errors" | "long" | "inefficient" | "flips" | "novel";

const ROW_HEIGHT = 28;
const VIEWPORT_HEIGHT = 280;

export const TriageQueueTable: React.FC<Props> = ({
  errors,
  longOutliers,
  inefficientWinners,
  flips,
  novelClusters,
  stepRange,
  onSelectTrajectory,
  onSelectPair,
}) => {
  const [tab, setTab] = useState<QueueTab>("errors");
  const [scrollTop, setScrollTop] = useState(0);

  const filterStep = (rows: Array<Record<string, unknown>>) => {
    if (!stepRange) return rows;
    return rows.filter((r) => {
      const s = Number(r.checkpoint_step ?? r.ckpt_b ?? 0);
      return s >= stepRange[0] && s <= stepRange[1];
    });
  };

  const rows = useMemo<Array<Record<string, unknown>>>(() => {
    if (tab === "errors") return filterStep(errors);
    if (tab === "long") return filterStep(longOutliers);
    if (tab === "inefficient") return filterStep(inefficientWinners);
    if (tab === "flips") return flips;
    return novelClusters.flatMap((c) =>
      c.trajectory_ids.map((tid) => ({
        trajectory_id: tid,
        novel_label: c.label,
        cluster_count: c.count,
      }))
    );
  }, [tab, errors, longOutliers, inefficientWinners, flips, novelClusters, stepRange]);

  const startIdx = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - 3);
  const visibleCount = Math.ceil(VIEWPORT_HEIGHT / ROW_HEIGHT) + 6;
  const visibleRows = rows.slice(startIdx, startIdx + visibleCount);

  return (
    <div className="card" data-testid="triage-queue-table">
      <div className="card-header">
        <h2 className="card-title">Level 2 · Priority Triage Queues</h2>
        <div className="tab-strip">
          {(
            [
              ["errors", `T1 Errors (${errors.length})`],
              ["long", `T2 Long (${longOutliers.length})`],
              ["inefficient", `T3 Ineff. Winners (${inefficientWinners.length})`],
              ["flips", `T4 Flips (${flips.length})`],
              ["novel", `D1 Novel (${novelClusters.length})`],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              className={`tab-btn ${tab === id ? "active" : ""}`}
              onClick={() => {
                setTab(id);
                setScrollTop(0);
              }}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div
        style={{ height: VIEWPORT_HEIGHT, overflowY: "auto", position: "relative" }}
        onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}
      >
        <div style={{ height: rows.length * ROW_HEIGHT, position: "relative" }}>
          <table
            className="data-table"
            style={{ position: "absolute", top: startIdx * ROW_HEIGHT, left: 0, right: 0 }}
          >
            <thead>
              <tr>
                <th>Trajectory</th>
                <th>Step</th>
                <th>Task</th>
                <th>Metric</th>
                <th>Flags</th>
              </tr>
            </thead>
            <tbody>
              {visibleRows.map((row, i) => {
                const tid = String(row.trajectory_id ?? row.traj_b ?? "");
                return (
                  <tr
                    key={`${tid}-${startIdx + i}`}
                    className="clickable"
                    style={{ height: ROW_HEIGHT }}
                    onClick={() => {
                      if (tab === "flips" && onSelectPair && row.traj_a && row.traj_b) {
                        onSelectPair(String(row.traj_a), String(row.traj_b));
                      } else if (tid) {
                        onSelectTrajectory(tid);
                      }
                    }}
                  >
                    <td>{tid}</td>
                    <td>{String(row.checkpoint_step ?? row.ckpt_b ?? "—")}</td>
                    <td>{String(row.task_id ?? "—")}</td>
                    <td>
                      {tab === "errors" && String(row.error_type ?? row.stop_reason ?? "")}
                      {tab === "long" && `${row.total_tokens} tok (z=${Number(row.token_z_score ?? 0).toFixed(1)})`}
                      {tab === "inefficient" && `${row.num_search_calls} searches (${Number(row.search_overhead_ratio ?? 0).toFixed(1)}x)`}
                      {tab === "flips" && `${row.transition} (Δ${row.delta_tokens} tok)`}
                      {tab === "novel" && String(row.novel_label ?? "")}
                    </td>
                    <td>
                      {Boolean(row.has_tool_loop) && <span className="badge warn">loop</span>}
                      {row.error_type ? <span className="badge danger">{String(row.error_type)}</span> : null}
                      {tab === "flips" && (
                        <span className={`badge ${row.transition === "0->1" ? "ok" : "danger"}`}>
                          {String(row.transition)}
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
              {rows.length === 0 && (
                <tr>
                  <td colSpan={5} style={{ color: "var(--muted)" }}>
                    No rows in current filter.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
