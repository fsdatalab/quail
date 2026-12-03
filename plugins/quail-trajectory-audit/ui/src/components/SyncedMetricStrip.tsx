import React, { useEffect, useRef } from "react";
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
  color: string;
  fmt: (v: number) => string;
  values: (rows: TimeseriesRow[], grpoByStep: Map<number, GrpoRow>) => number[];
  bandValues?: (rows: TimeseriesRow[]) => number[];
}

const TRACKS: TrackSpec[] = [
  {
    id: "reward",
    label: "Mean Reward",
    color: "#16a34a",
    fmt: (v) => v.toFixed(2),
    values: (rows) => rows.map((r) => r.mean_reward ?? 0),
  },
  {
    id: "tokens",
    label: "Tokens (p50 / p95)",
    color: "#2563eb",
    fmt: (v) => `${Math.round(v)}`,
    values: (rows) => rows.map((r) => r.p50_tokens ?? r.mean_tokens ?? 0),
    bandValues: (rows) => rows.map((r) => r.p95_tokens ?? r.mean_tokens ?? 0),
  },
  {
    id: "error",
    label: "Error Rate",
    color: "#dc2626",
    fmt: (v) => `${(v * 100).toFixed(1)}%`,
    values: (rows) => rows.map((r) => r.error_rate ?? 0),
  },
  {
    id: "loops",
    label: "Loop Rate",
    color: "#ea580c",
    fmt: (v) => `${(v * 100).toFixed(1)}%`,
    values: (rows) => rows.map((r) => r.loop_rate ?? 0),
  },
  {
    id: "entropy",
    label: "Mean Entropy",
    color: "#7c3aed",
    fmt: (v) => v.toFixed(2),
    values: (rows) => rows.map((r) => r.mean_entropy ?? 0),
  },
  {
    id: "grpo",
    label: "GRPO Zero-Adv",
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
  const grpoByStep = new Map(grpo.map((g) => [g.checkpoint_step, g]));
  const steps = timeseries.map((r) => r.checkpoint_step);

  return (
    <div className="card" data-testid="synced-metric-strip">
      <div className="card-header">
        <h2 className="card-title">Level 1 · Training Metrics</h2>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          {stepRange && (
            <>
              <span className="badge">
                steps {stepRange[0]}–{stepRange[1]}
              </span>
              <button className="btn-sm" onClick={() => onSelectRange(null)}>
                Reset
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
  onSelectRange: (range: [number, number] | null) => void;
}

const TrackCanvas: React.FC<TrackCanvasProps> = ({
  spec,
  steps,
  series,
  upper,
  stepRange,
  onSelectRange,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragStartRef = useRef<number | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || steps.length === 0) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 360;
    const height = 84;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const padL = 8;
    const padR = 8;
    const padT = 10;
    const padB = 18;
    const plotW = Math.max(1, width - padL - padR);
    const plotH = Math.max(1, height - padT - padB);

    const allVals = upper ? [...series, ...upper] : series;
    const minVal = Math.min(...allVals, 0);
    const maxVal = Math.max(...allVals, 1e-6);
    const span = maxVal - minVal || 1;

    const xFor = (i: number) =>
      padL + (steps.length === 1 ? plotW / 2 : (i / (steps.length - 1)) * plotW);
    const yFor = (v: number) => padT + plotH - ((v - minVal) / span) * plotH;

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
        const x0 = xFor(i0) - 4;
        const x1 = xFor(i1) + 4;
        ctx.fillRect(x0, padT, Math.max(8, x1 - x0), plotH);
      }
    }

    ctx.strokeStyle = "#e4e4e7";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(width - padR, padT + plotH);
    ctx.stroke();

    if (upper && upper.length === series.length) {
      ctx.fillStyle = "rgba(37, 99, 235, 0.12)";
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

    ctx.strokeStyle = spec.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    series.forEach((v, i) => {
      const x = xFor(i);
      const y = yFor(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = spec.color;
    series.forEach((v, i) => {
      ctx.beginPath();
      ctx.arc(xFor(i), yFor(v), 2.5, 0, Math.PI * 2);
      ctx.fill();
    });

    ctx.fillStyle = "#71717a";
    ctx.font = "10px ui-monospace, monospace";
    if (steps.length > 0) {
      ctx.fillText(String(steps[0]), padL, height - 4);
      const lastLabel = String(steps[steps.length - 1]);
      ctx.fillText(lastLabel, width - padR - lastLabel.length * 6, height - 4);
    }
  }, [spec, steps, series, upper, stepRange]);

  const stepFromPointer = (clientX: number) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect || steps.length === 0) return steps[0] ?? 0;
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const idx = Math.round(ratio * (steps.length - 1));
    return steps[idx];
  };

  const latest = series.length > 0 ? series[series.length - 1] : 0;

  return (
    <div style={{ border: "1px solid var(--border)", borderRadius: 5, padding: "6px 8px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
        <span style={{ fontSize: 11, color: "var(--muted)" }}>{spec.label}</span>
        <span style={{ fontFamily: "var(--mono)", fontSize: 12, fontWeight: 600 }}>
          {spec.fmt(latest)}
        </span>
      </div>
      <canvas
        ref={canvasRef}
        style={{ width: "100%", height: 84, display: "block", cursor: "crosshair" }}
        onMouseDown={(e) => {
          dragStartRef.current = stepFromPointer(e.clientX);
        }}
        onMouseUp={(e) => {
          const end = stepFromPointer(e.clientX);
          const start = dragStartRef.current ?? end;
          dragStartRef.current = null;
          onSelectRange([Math.min(start, end), Math.max(start, end)]);
        }}
      />
    </div>
  );
};
