import React from "react";

interface Props {
  budget: Array<Record<string, unknown>>;
}

const STAGE_ORDER = ["search_localization", "planning", "execution", "verification"];
const STAGE_COLORS: Record<string, string> = {
  search_localization: "var(--search)",
  planning: "var(--plan)",
  execution: "var(--exec)",
  verification: "var(--verify)",
};

export const StageBudgetChart: React.FC<Props> = ({ budget }) => {
  const groups = ["winner", "loser"];

  const aggregate = (outcome: string) => {
    const totals: Record<string, number> = {};
    let sum = 0;
    for (const row of budget) {
      if (String(row.outcome_group) !== outcome) continue;
      const stage = String(row.stage);
      const tokens = Number(row.stage_tokens ?? 0);
      totals[stage] = (totals[stage] ?? 0) + tokens;
      sum += tokens;
    }
    return { totals, sum };
  };

  return (
    <div className="card" data-testid="stage-budget-chart">
      <div className="card-header">
        <h2 className="card-title">S1 · Stage Token Allocation</h2>
      </div>
      {groups.map((outcome) => {
        const { totals, sum } = aggregate(outcome);
        return (
          <div key={outcome} style={{ marginBottom: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, marginBottom: 3 }}>
              <strong style={{ textTransform: "capitalize" }}>{outcome}s</strong>
              <span className="meta-pill">{sum.toLocaleString()} tok</span>
            </div>
            <div style={{ display: "flex", height: 18, borderRadius: 4, overflow: "hidden", background: "var(--surface-alt)" }}>
              {STAGE_ORDER.map((stage) => {
                const pct = sum > 0 ? ((totals[stage] ?? 0) / sum) * 100 : 0;
                if (pct < 0.5) return null;
                return (
                  <div
                    key={stage}
                    title={`${stage}: ${pct.toFixed(1)}%`}
                    style={{
                      width: `${pct}%`,
                      background: STAGE_COLORS[stage],
                      color: "#fff",
                      fontSize: 10,
                      fontFamily: "var(--mono)",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      overflow: "hidden",
                    }}
                  >
                    {pct >= 12 ? `${pct.toFixed(0)}%` : ""}
                  </div>
                );
              })}
            </div>
          </div>
        );
      })}
    </div>
  );
};
