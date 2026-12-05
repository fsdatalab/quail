import React from "react";
import type { QueryCostItem } from "../types";

interface Props {
  costs: QueryCostItem[];
  kvBackend: string;
  source?: string;
}

export const QueryCostBar: React.FC<Props> = ({ costs, kvBackend, source }) => {
  const totalWall = costs.reduce((acc, c) => acc + c.wall_s, 0);
  const totalUsd = costs.reduce((acc, c) => acc + c.usd_per_query, 0);
  const totalHits = costs.reduce((acc, c) => acc + c.ai_cache_hits, 0);
  const totalMisses = costs.reduce((acc, c) => acc + c.ai_cache_misses, 0);
  const hitRate = totalHits + totalMisses > 0 ? (totalHits / (totalHits + totalMisses)) * 100 : 100;

  return (
    <footer className="cost-bar" data-testid="query-cost-bar">
      <div>
        <strong>Audit Engine Telemetry:</strong> {costs.length} queries executed ·{" "}
        {totalWall.toFixed(2)}s compute · AI cache hit rate {hitRate.toFixed(0)}% · est. $
        {totalUsd.toFixed(4)}
      </div>
      <div>
        Storage backend: <code>{kvBackend}</code>
        {source ? (
          <>
            {" "}
            · Source: <code>{source}</code>
          </>
        ) : null}
      </div>
    </footer>
  );
};
