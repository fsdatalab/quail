import React, { useEffect, useRef, useState } from "react";
import type { GrpoRow, TimeseriesRow } from "../types";

interface Props {
  timeseries: TimeseriesRow[];
  grpo: GrpoRow[];
  stepRange: [number, number] | null;
  onSelectRange: (range: [number, number] | null) => void;
}

interface TrackSpec {
  id: string;
  label: string;
  meaning: string;
  color: string;
  fmt: (v: number) => string;
  values: (rows: TimeseriesRow[], grpoByStep: Map<number, GrpoRow>) => number[];
  bandValues?: (rows: TimeseriesRow[]) => number[];
}

const TRACKS: TrackSpec[] = [
  {
    id: "reward",
    label: "Resolve Rate (Pass@1)",
    meaning: "Higher is better — fraction of issues passing ground-truth repo tests",
    color: "#16a34a",
    fmt: (v) => `${(v * 100).toFixed(0)}%`,
    values: (rows) => rows.map((r) => r.mean_reward ?? 0),
  },
  {
    id: "tokens",
    label: "Tokens per Rollout (p50 & p95)",
    meaning: "Solid = median, shaded = 95th percentile. Rising p95 without reward means bloat",
    color: "#2563eb",
    fmt: (v) => `${(v / 1000).toFixed(1)}k`,
    values: (rows) => rows.map((r) => r.p50_tokens ?? r.mean_tokens ?? 0),
    bandValues: (rows) => rows.map((r) => r.p95_tokens ?? r.mean_tokens ?? 0),
  },
  {
    id: "error",
    label: "Abort / Error Rate",
    meaning: "Share of rollouts ending in max-iterations, loop abort, or API timeout",
    color: "#dc2626",
    fmt: (v) => `${(v * 100).toFixed(0)}%`,
    values: (rows) => rows.map((r) => r.error_rate ?? 0),
  },
  {
    id: "loops",
    label: "Consecutive Tool Loop Rate",
    meaning: "Share of rollouts repeating the exact same command ≥3 times in a row",
    color: "#d97706",
    fmt: (v) => `${(v * 100).toFixed(0)}%`,
    values: (rows) => rows.map((r) => r.loop_rate ?? 0),
  },
  {
    id: "steps",
    label: "Mean Turns per Rollout",
    meaning: "Average assistant steps taken before submit or cutoff (max 100)",
    color: "#7c3aed",
    fmt: (v) => `${v.toFixed(0)}`,
    values: (rows) => rows.map((r) => r.mean_steps ?? 0),
  },
  {
    id: "grpo",
    label: "Zero-Advantage Groups (GRPO)",
    meaning: "Rollout groups where all samples got identical reward (0 gradient signal)",
    color: "#0284c7",
    fmt: (v) => `${(v * 100).toFixed(0)}%`,
    values: (rows, map) =>
      rows.map((r) => map.get(r.checkpoint_step)?.zero_advantage_rate ?? 0),
  },
];

export const SyncedMetricStrip: React.FC<Props> = ({
  timeseries,
  grpo,
  stepRange,
  onSelectRange,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const grpoByStep = new Map(grpo.map((g) => [g.checkpoint_step, g]));
  const steps = timeseries.map((r) => r.checkpoint_step);

  return (
    <div className="card" data-testid="synced-metric-strip">
      <div className="card-header">
        <div className="card-title-block">
          <h2 className="card-title">Training Progression Across Checkpoints</h2>
          <p className="card-subtitle">
            Hover any chart to compare all 6 signals at the same checkpoint. Click and drag horizontally to filter the scatter plot and tables below to a specific step window.
          </p>
        </div>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          {hoverIdx !== null && steps[hoverIdx] !== undefined && (
            <span className="meta-pill accent">Hovering step {steps[hoverIdx]}</span>
          )}
          {stepRange && (
            <>
              <span className="badge info">
                Filtered: steps {stepRange[0]}–{stepRange[1]}
              </span>
              <button className="btn-sm" onClick={() => onSelectRange(null)}>
                Clear filter
              </button>
            </>
          )}
        </div>
      </div>

      <div className="grid-3">
        {TRACKS.map((track) => (
          <TrackCanvas
            key={track.id}
            spec={track}
            steps={steps}
            series={track.values(timeseries, grpoByStep)}
            upper={track.bandValues ? track.bandValues(timeseries) : undefined}
            stepRange={stepRange}
            hoverIdx={hoverIdx}
            onHoverIdx={setHoverIdx}
            onSelectRange={onSelectRange}
          />
        ))}
      </div>
    </div>
  );
};

interface TrackCanvasProps {
  spec: TrackSpec;
  steps: number[];
  series: number[];
  upper?: number[];
  stepRange: [number, number] | null;
  hoverIdx: number | null;
  onHoverIdx: (idx: number | null) => void;
  onSelectRange: (range: [number, number] | null) => void;
}

const TrackCanvas: React.FC<TrackCanvasProps> = ({
  spec,
  steps,
  series,
  upper,
  stepRange,
  hoverIdx,
  onHoverIdx,
  onSelectRange,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragStartRef = useRef<number | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || steps.length === 0) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 360;
    const height = 108;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const padL = 42;
    const padR = 14;
    const padT = 10;
    const padB = 22;
    const plotW = Math.max(1, width - padL - padR);
    const plotH = Math.max(1, height - padT - padB);

    const allVals = upper ? [...series, ...upper] : series;
    const minVal = 0;
    const maxVal = Math.max(...allVals, 1e-6) * 1.12;
    const span = maxVal - minVal || 1;

    const xFor = (i: number) =>
      padL + (steps.length === 1 ? plotW / 2 : (i / (steps.length - 1)) * plotW);
    const yFor = (v: number) => padT + plotH - ((v - minVal) / span) * plotH;

    // Horizontal gridlines & Y ticks
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#64748b";
    ctx.font = "10.5px ui-monospace, monospace";
    for (const frac of [0, 0.5, 1]) {
      const val = minVal + span * frac;
      const y = yFor(val);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(width - padR, y);
      ctx.stroke();
      ctx.fillText(spec.fmt(val), 2, y + 3);
    }

    // Active brushed range
    if (stepRange) {
      const i0 = steps.findIndex((s) => s >= stepRange[0]);
      let i1 = steps.length - 1;
      for (let i = steps.length - 1; i >= 0; i--) {
        if (steps[i] <= stepRange[1]) {
          i1 = i;
          break;
        }
      }
      if (i0 >= 0 && i1 >= i0) {
        ctx.fillStyle = "rgba(37, 99, 235, 0.12)";
        const x0 = xFor(i0) - 6;
        const x1 = xFor(i1) + 6;
        ctx.fillRect(x0, padT, Math.max(12, x1 - x0), plotH);
      }
    }

    // Upper percentile band
    if (upper && upper.length === series.length) {
      ctx.fillStyle = "rgba(37, 99, 235, 0.13)";
      ctx.beginPath();
      upper.forEach((v, i) => {
        const x = xFor(i);
        const y = yFor(v);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      for (let i = series.length - 1; i >= 0; i--) {
        ctx.lineTo(xFor(i), yFor(series[i]));
      }
      ctx.closePath();
      ctx.fill();
    }

    // Main line
    ctx.strokeStyle = spec.color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    series.forEach((v, i) => {
      const x = xFor(i);
      const y = yFor(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Points & X-axis labels
    series.forEach((v, i) => {
      const x = xFor(i);
      const y = yFor(v);
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(x, y, hoverIdx === i ? 5 : 3.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = spec.color;
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = "#64748b";
      ctx.font = "10.5px ui-monospace, monospace";
      const lbl = `${steps[i]}`;
      ctx.fillText(lbl, Math.min(width - padR - 24, Math.max(padL, x - 12)), height - 5);
    });

    // Synced hover crosshair
    if (hoverIdx !== null && hoverIdx < steps.length) {
      const hx = xFor(hoverIdx);
      ctx.strokeStyle = "rgba(15, 23, 42, 0.25)";
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, padT);
      ctx.lineTo(hx, padT + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }, [spec, steps, series, upper, stepRange, hoverIdx]);

  const idxFromClientX = (clientX: number): number => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect || steps.length <= 1) return 0;
    const rel = Math.max(0, Math.min(1, (clientX - rect.left - 42) / Math.max(1, rect.width - 56)));
    return Math.round(rel * (steps.length - 1));
  };

  const displayIdx = hoverIdx !== null && hoverIdx < series.length ? hoverIdx : series.length - 1;
  const activeVal = series[displayIdx] ?? 0;
  const firstVal = series[0] ?? 0;
  const delta = activeVal - firstVal;

  return (
    <div
      style={{
        border: "1px solid var(--border)",
        borderRadius: 8,
        padding: "10px 12px",
        background: "#fbfcfd",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 8 }}>
        <span style={{ fontSize: 12.5, fontWeight: 650, color: "var(--text)" }}>{spec.label}</span>
        <span style={{ fontFamily: "var(--mono)", fontSize: 13.5, fontWeight: 700, color: spec.color }}>
          {spec.fmt(activeVal)}
        </span>
      </div>
      <div style={{ fontSize: 11.5, color: "var(--muted)", margin: "2px 0 6px" }}>
        {spec.meaning}
      </div>
      <canvas
        ref={canvasRef}
        style={{ width: "100%", height: 108, display: "block", cursor: "crosshair" }}
        onMouseMove={(e) => onHoverIdx(idxFromClientX(e.clientX))}
        onMouseLeave={() => onHoverIdx(null)}
        onMouseDown={(e) => {
          dragStartRef.current = steps[idxFromClientX(e.clientX)] ?? null;
        }}
        onMouseUp={(e) => {
          const start = dragStartRef.current;
          dragStartRef.current = null;
          if (start === null) return;
          const end = steps[idxFromClientX(e.clientX)] ?? start;
          onSelectRange(start <= end ? [start, end] : [end, start]);
        }}
      />
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: "var(--muted)", marginTop: 2 }}>
        <span>Step {steps[displayIdx] ?? "—"}</span>
        <span>
          vs step {steps[0] ?? "—"}: {delta >= 0 ? "+" : ""}
          {spec.fmt(delta)}
        </span>
      </div>
    </div>
  );
};
