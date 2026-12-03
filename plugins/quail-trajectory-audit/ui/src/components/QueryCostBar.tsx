import React from "react";
import type { QueryCostItem } from "../types";

interface Props {
  costs: QueryCostItem[];
  kvBackend: string;
}

export const QueryCostBar: React.FC<Props> = ({ costs, kvBackend }) => {
  const totalWall = costs.reduce((acc, c) => acc + c.wall_s, 0);
  const totalFresh = costs.reduce((acc, c) => acc + c.fresh_tokens, 0);
  const totalCached = costs.reduce((acc, c) => acc + c.cached_tokens, 0);
  const totalUsd = costs.reduce((acc, c) => acc + c.usd_per_query, 0);

  return (
    <div className="card" data-testid="query-cost-bar" style={{ padding: "8px 12px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <span className="card-title">Quail Cost &amp; Cache</span>
          <span className="meta-pill">kv={kvBackend}</span>
          <span className="meta-pill">{costs.length} queries</span>
          <span className="meta-pill">wall {totalWall.toFixed(3)}s</span>
          <span className="meta-pill">fresh {totalFresh.toLocaleString()} tok</span>
          <span className="meta-pill">cached {totalCached.toLocaleString()} tok</span>
          <span className="badge ok">${totalUsd.toFixed(4)}</span>
        </div>
        <details>
          <summary style={{ cursor: "pointer", fontSize: 11, color: "var(--muted)" }}>
            per-query breakdown
          </summary>
          <table className="data-table" style={{ marginTop: 6 }}>
            <thead>
              <tr>
                <th>ID</th>
                <th>Tier</th>
                <th>Backend</th>
                <th>Wall (s)</th>
                <th>AI Cache Hit</th>
                <th>Fresh Tok</th>
                <th>USD</th>
              </tr>
            </thead>
            <tbody>
              {costs.map((c, idx) => (
                <tr key={`${c.query_id}-${idx}`}>
                  <td>{c.query_id}</td>
                  <td>T{c.tier}</td>
                  <td>{c.backend}</td>
                  <td>{c.wall_s.toFixed(4)}</td>
                  <td>{(c.ai_cache_hit_rate * 100).toFixed(0)}%</td>
                  <td>{c.fresh_tokens.toLocaleString()}</td>
                  <td>${c.usd_per_query.toFixed(5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      </div>
    </div>
  );
};
