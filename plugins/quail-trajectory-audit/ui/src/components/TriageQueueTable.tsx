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

type QueueTab = "errors" | "flips" | "long" | "inefficient" | "novel";

const TAB_HELP: Record<QueueTab, string> = {
  errors: "Rollouts that aborted early due to stuck-in-loop, 100-iteration cutoff, or API timeout. Click any row to read the exact failure turn.",
  flips: "Exact same GitHub issue attempted twice — one FAILED and one PASSED. Click any row to compare both traces and git diffs side-by-side.",
  long: "Highest-token rollouts (z-score > 0.8). Inspect these to see whether extra context helped solve hard bugs or just burned budget.",
  inefficient: "Rollouts that eventually passed, but burned 35+ steps or heavy repeated file views. Useful for prompt/tool efficiency tuning.",
  novel: "Grouped failure patterns across this run. Click any row to inspect a representative real trace from that cluster.",
};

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
  const [query, setQuery] = useState("");

  const filterRows = (rows: Array<Record<string, unknown>>) => {
    return rows.filter((r) => {
      if (stepRange) {
        const s = Number(r.checkpoint_step ?? r.ckpt_b ?? 0);
        if (s < stepRange[0] || s > stepRange[1]) return false;
      }
      if (query.trim()) {
        const hay = `${r.task_id ?? ""} ${r.repo ?? ""} ${r.trajectory_id ?? ""} ${r.error_type ?? ""} ${r.novel_label ?? ""}`.toLowerCase();
        if (!hay.includes(query.trim().toLowerCase())) return false;
      }
      return true;
    });
  };

  const rows = useMemo<Array<Record<string, unknown>>>(() => {
    if (tab === "errors") return filterRows(errors);
    if (tab === "flips") return filterRows(flips);
    if (tab === "long") return filterRows(longOutliers);
    if (tab === "inefficient") return filterRows(inefficientWinners);
    return filterRows(
      novelClusters.flatMap((c) =>
        c.trajectory_ids.map((tid) => ({
          trajectory_id: tid,
          novel_label: c.label,
          cluster_count: c.count,
        }))
      )
    );
  }, [tab, errors, longOutliers, inefficientWinners, flips, novelClusters, stepRange, query]);

  return (
    <div className="card" data-testid="triage-queue-table">
      <div className="card-header">
        <div className="card-title-block">
          <h2 className="card-title">Rollout Triage Queue — Click Any Issue to Inspect</h2>
          <p className="card-subtitle">{TAB_HELP[tab]}</p>
        </div>
        <input
          className="search-input"
          type="text"
          placeholder="Filter by repo or issue (e.g. httpx, Pillow)…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>

      <div className="tab-strip" style={{ marginBottom: 12 }}>
        {(
          [
            ["errors", `Aborts & Loops (${errors.length})`],
            ["flips", `FAIL vs PASS Pairs (${flips.length})`],
            ["long", `Longest Rollouts (${longOutliers.length})`],
            ["inefficient", `Bloated Wins (${inefficientWinners.length})`],
            ["novel", `Failure Patterns (${novelClusters.length})`],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            className={`tab-btn ${tab === id ? "active" : ""}`}
            onClick={() => setTab(id)}
          >
            {label}
          </button>
        ))}
      </div>

      <div style={{ maxHeight: 380, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 8 }}>
        <table className="data-table">
          <thead>
            <tr>
              <th>GitHub Issue / Rollout</th>
              <th>Step</th>
              <th>What Happened</th>
              <th>Cost</th>
              <th style={{ textAlign: "right" }}>Action</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => {
              const tid = String(row.trajectory_id ?? row.traj_b ?? "");
              const taskLabel = String(row.task_id ?? tid);
              return (
                <tr
                  key={`${tid}-${i}`}
                  className="clickable"
                  onClick={() => {
                    if (tab === "flips" && onSelectPair && row.traj_a && row.traj_b) {
                      onSelectPair(String(row.traj_a), String(row.traj_b));
                    } else if (tid) {
                      onSelectTrajectory(tid);
                    }
                  }}
                >
                  <td>
                    <div style={{ fontWeight: 600, color: "var(--text)" }}>{taskLabel}</div>
                    <div style={{ fontSize: 11, fontFamily: "var(--mono)", color: "var(--muted)" }}>
                      {tid.slice(0, 28)}
                    </div>
                  </td>
                  <td>
                    <span className="meta-pill">
                      {tab === "flips"
                        ? `${row.ckpt_a} → ${row.ckpt_b}`
                        : `step ${String(row.checkpoint_step ?? "—")}`}
                    </span>
                  </td>
                  <td>
                    {tab === "errors" && (
                      <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                        <span
                          className={`badge ${
                            row.error_type === "api_timeout" || row.error_type === "service_unavailable"
                              ? "info"
                              : row.error_type === "stuck_in_loop"
                              ? "warn"
                              : "danger"
                          }`}
                        >
                          {String(row.error_type ?? row.stop_reason)}
                        </span>
                        <span style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                          {String(row.summary ?? "").slice(0, 65)}
                        </span>
                      </div>
                    )}
                    {tab === "flips" && (
                      <span className={`badge ${row.transition === "0->1" ? "ok" : "danger"}`}>
                        {row.transition === "0->1" ? "Fixed (FAIL → PASS)" : "Regressed (PASS → FAIL)"}
                      </span>
                    )}
                    {tab === "long" && (
                      <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                        <span className={`badge ${Number(row.reward ?? 0) >= 0.5 ? "ok" : "danger"}`}>
                          {Number(row.reward ?? 0) >= 0.5 ? "PASS" : "FAIL"}
                        </span>
                        <span>z = {Number(row.token_z_score ?? 0).toFixed(1)}σ above mean</span>
                      </div>
                    )}
                    {tab === "inefficient" && (
                      <span>
                        <span className="badge ok">PASS</span>{" "}
                        {String(row.num_search_calls)} file views / searches ({Number(row.search_overhead_ratio ?? 0).toFixed(1)}x)
                      </span>
                    )}
                    {tab === "novel" && (
                      <span style={{ fontWeight: 500 }}>{String(row.novel_label ?? "")}</span>
                    )}
                  </td>
                  <td style={{ fontFamily: "var(--mono)", fontSize: 12, color: "var(--text-secondary)" }}>
                    {tab === "flips"
                      ? `Δ ${Number(row.delta_tokens ?? 0) >= 0 ? "+" : ""}${Number(row.delta_tokens ?? 0).toLocaleString()} tok`
                      : row.total_tokens
                      ? `${Number(row.total_tokens).toLocaleString()} tok · ${String(row.num_steps ?? "—")} steps`
                      : "—"}
                  </td>
                  <td style={{ textAlign: "right" }}>
                    <button
                      className="btn-sm"
                      onClick={(e) => {
                        e.stopPropagation();
                        if (tab === "flips" && onSelectPair && row.traj_a && row.traj_b) {
                          onSelectPair(String(row.traj_a), String(row.traj_b));
                        } else if (tid) {
                          onSelectTrajectory(tid);
                        }
                      }}
                    >
                      {tab === "flips" ? "Compare Diff →" : "Inspect Trace →"}
                    </button>
                  </td>
                </tr>
              );
            })}
            {rows.length === 0 && (
              <tr>
                <td colSpan={5} style={{ color: "var(--muted)", textAlign: "center", padding: 20 }}>
                  No rollouts match the current filter.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};
