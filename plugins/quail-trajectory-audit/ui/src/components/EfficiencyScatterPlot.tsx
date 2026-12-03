import React, { useEffect, useRef, useState } from "react";
import type { ScatterColumns } from "../types";

interface Props {
  points: ScatterColumns;
  stepRange: [number, number] | null;
  onSelectTrajectory: (trajectoryId: string) => void;
}

export const EfficiencyScatterPlot: React.FC<Props> = ({
  points,
  stepRange,
  onSelectTrajectory,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [xAxis, setXAxis] = useState<"total_tokens" | "num_search_calls">("total_tokens");
  const [hoverInfo, setHoverInfo] = useState<string>("");

  const count = points.trajectory_id?.length ?? 0;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || count === 0) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 540;
    const height = 220;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const xs = points[xAxis];
    let maxX = 1;
    for (let i = 0; i < count; i++) {
      if (xs[i] > maxX) maxX = xs[i];
    }

    const padL = 36;
    const padR = 12;
    const padT = 12;
    const padB = 22;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    ctx.strokeStyle = "#e4e4e7";
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(width - padR, padT + plotH);
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, padT + plotH);
    ctx.stroke();

    for (let i = 0; i < count; i++) {
      const step = points.checkpoint_step[i];
      if (stepRange && (step < stepRange[0] || step > stepRange[1])) continue;
      const x = padL + (xs[i] / maxX) * plotW;
      const jitter = ((i * 2654435761) % 100) / 1000 - 0.05;
      const yVal = Math.max(0, Math.min(1, points.reward[i] + jitter));
      const y = padT + plotH - yVal * plotH;
      if (points.error_type[i]) {
        ctx.fillStyle = "rgba(220, 38, 38, 0.72)";
      } else if (points.has_tool_loop[i] || points.max_line_rep_ratio[i] >= 0.45) {
        ctx.fillStyle = "rgba(234, 88, 12, 0.72)";
      } else if (points.reward[i] >= 0.5) {
        ctx.fillStyle = "rgba(22, 163, 74, 0.55)";
      } else {
        ctx.fillStyle = "rgba(113, 113, 122, 0.35)";
      }
      ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
    }

    ctx.fillStyle = "#71717a";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText("1.0", 6, padT + 6);
    ctx.fillText("0.0", 6, padT + plotH);
    ctx.fillText("0", padL, height - 6);
    ctx.fillText(`${maxX}`, width - padR - String(maxX).length * 6, height - 6);
  }, [points, count, xAxis, stepRange]);

  const nearestIndex = (clientX: number, clientY: number): number => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect || count === 0) return -1;
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    const xs = points[xAxis];
    let maxX = 1;
    for (let i = 0; i < count; i++) if (xs[i] > maxX) maxX = xs[i];
    const padL = 36;
    const padR = 12;
    const padT = 12;
    const padB = 22;
    const plotW = rect.width - padL - padR;
    const plotH = rect.height - padT - padB;
    let best = -1;
    let bestDist = 144;
    for (let i = 0; i < count; i++) {
      const step = points.checkpoint_step[i];
      if (stepRange && (step < stepRange[0] || step > stepRange[1])) continue;
      const px = padL + (xs[i] / maxX) * plotW;
      const py = padT + plotH - points.reward[i] * plotH;
      const d = (px - mx) ** 2 + (py - my) ** 2;
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    return best;
  };

  return (
    <div className="card" data-testid="efficiency-scatter-plot">
      <div className="card-header">
        <h2 className="card-title">Efficiency Scatter ({count.toLocaleString()} pts)</h2>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          {hoverInfo && <span className="meta-pill">{hoverInfo}</span>}
          <button
            className="btn-sm"
            onClick={() =>
              setXAxis((prev) =>
                prev === "total_tokens" ? "num_search_calls" : "total_tokens"
              )
            }
          >
            X: {xAxis === "total_tokens" ? "Tokens" : "Searches"}
          </button>
        </div>
      </div>
      <canvas
        ref={canvasRef}
        style={{ width: "100%", height: 220, display: "block", cursor: "pointer" }}
        onMouseMove={(e) => {
          const idx = nearestIndex(e.clientX, e.clientY);
          if (idx >= 0) {
            setHoverInfo(
              `${points.trajectory_id[idx]} · r=${points.reward[idx]} · ${points.total_tokens[idx]} tok`
            );
          } else {
            setHoverInfo("");
          }
        }}
        onClick={(e) => {
          const idx = nearestIndex(e.clientX, e.clientY);
          if (idx >= 0) onSelectTrajectory(points.trajectory_id[idx]);
        }}
      />
    </div>
  );
};
