import React from "react";

interface Props {
  bursts: Array<Record<string, unknown>>;
}

export const InfraBurstTimeline: React.FC<Props> = ({ bursts }) => {
  const maxErr = Math.max(1, ...bursts.map((b) => Number(b.num_errors ?? 0)));
  const flagged = bursts.filter((b) => String(b.burst_status) === "infra_burst");

  return (
    <div className="card" data-testid="infra-burst-timeline">
      <div className="card-header">
        <h2 className="card-title">R1 · Wall-Clock Infrastructure Burst Timeline</h2>
        <span className={`badge ${flagged.length > 0 ? "danger" : "ok"}`}>
          {flagged.length} burst bucket{flagged.length === 1 ? "" : "s"}
        </span>
      </div>
      <div style={{ display: "flex", alignItems: "flex-end", gap: 3, height: 96, padding: "4px 0" }}>
        {bursts.slice(0, 60).map((b, i) => {
          const errs = Number(b.num_errors ?? 0);
          const h = Math.max(4, Math.round((errs / maxErr) * 84));
          const isBurst = String(b.burst_status) === "infra_burst";
          return (
            <div
              key={`${String(b.bucket_5m)}-${String(b.worker_host)}-${i}`}
              title={`${String(b.bucket_5m)} · ${String(b.worker_host)} · ${errs} errors (${(
                Number(b.error_rate ?? 0) * 100
              ).toFixed(0)}%)`}
              style={{
                flex: 1,
                minWidth: 4,
                height: h,
                borderRadius: "2px 2px 0 0",
                background: isBurst ? "var(--danger)" : "#cbd5e1",
              }}
            />
          );
        })}
      </div>
      {flagged.length > 0 && (
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 4 }}>
          {flagged.slice(0, 4).map((b, i) => (
            <span key={i} className="badge danger">
              {String(b.worker_host)} · {String(b.num_errors)} err · {String(b.distinct_tasks)} tasks
            </span>
          ))}
        </div>
      )}
    </div>
  );
};
