import React from "react";

interface Props {
  budget: Array<Record<string, unknown>>;
}

const STAGE_STYLE: Record<string, { color: string; label: string }> = {
  search: { color: "#0284c7", label: "Explore / View Files" },
  plan: { color: "#7c3aed", label: "Think / Plan" },
  execute: { color: "#d97706", label: "Edit / Run Bash" },
  verify: { color: "#16a34a", label: "Run Tests / Finish" },
};

export const StageBudgetChart: React.FC<Props> = ({ budget }) => {
  const groups = new Map<string, Array<{ stage: string; share: number; steps: number }>>();
  for (const row of budget) {
    const outcome = String(row.outcome ?? "All");
    const list = groups.get(outcome) ?? [];
    list.push({
      stage: String(row.stage_hint ?? "execute"),
      share: Number(row.step_share ?? 0),
      steps: Number(row.step_count ?? 0),
    });
    groups.set(outcome, list);
  }

  return (
    <div className="card" data-testid="stage-budget-chart">
      <div className="card-header">
        <div className="card-title-block">
          <h2 className="card-title">Where Do Agents Spend Their Steps? (PASS vs FAIL)</h2>
          <p className="card-subtitle">
            Compares how resolved vs failed rollouts split their turns across exploring files, planning, editing code, and running tests.
          </p>
        </div>
      </div>

      <div className="legend-row" style={{ marginBottom: 12 }}>
        {Object.entries(STAGE_STYLE).map(([key, meta]) => (
          <span key={key}>
            <span className="legend-dot" style={{ background: meta.color }} />
            {meta.label}
          </span>
        ))}
      </div>

      {Array.from(groups.entries()).map(([outcome, slices]) => (
        <div key={outcome} style={{ marginBottom: 14 }}>
          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
            <strong style={{ fontSize: 13 }}>{outcome}</strong>
            <span style={{ fontSize: 11.5, color: "var(--muted)", fontFamily: "var(--mono)" }}>
              {slices.reduce((a, b) => a + b.steps, 0).toLocaleString()} total steps
            </span>
          </div>
          <div
            style={{
              display: "flex",
              height: 24,
              borderRadius: 6,
              overflow: "hidden",
              border: "1px solid var(--border)",
            }}
          >
            {slices.map((s) => (
              <div
                key={s.stage}
                title={`${STAGE_STYLE[s.stage]?.label ?? s.stage}: ${(s.share * 100).toFixed(1)}% (${s.steps} steps)`}
                style={{
                  width: `${s.share * 100}%`,
                  background: STAGE_STYLE[s.stage]?.color ?? "#64748b",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  color: "#ffffff",
                  fontSize: 11,
                  fontWeight: 600,
                }}
              >
                {s.share >= 0.1 ? `${(s.share * 100).toFixed(0)}%` : ""}
              </div>
            ))}
          </div>
        </div>
      ))}

      <div className="action-callout">
        <span>
          <strong>How to act:</strong> If failed rollouts spend noticeably less share on <em>Test / Verify</em> than passing ones, prompt the agent to run the target test file before editing and again before finishing.
        </span>
      </div>
    </div>
  );
};
