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
  const [hoverIdx, setHoverIdx] = useState<number>(-1);

  const count = points.trajectory_id?.length ?? 0;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || count === 0) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 560;
    const height = 250;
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
    maxX = Math.ceil(maxX * 1.05);

    const padL = 56;
    const padR = 18;
    const padT = 18;
    const padB = 34;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    // Quadrant shading & labels
    const midX = padL + plotW * 0.5;
    const midY = padT + plotH * 0.5;
    ctx.fillStyle = "rgba(22, 163, 74, 0.04)";
    ctx.fillRect(padL, padT, plotW * 0.5, plotH * 0.5);
    ctx.fillStyle = "rgba(220, 38, 38, 0.04)";
    ctx.fillRect(midX, midY, plotW * 0.5, plotH * 0.5);

    ctx.strokeStyle = "#cbd5e1";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(midX, padT);
    ctx.lineTo(midX, padT + plotH);
    ctx.moveTo(padL, midY);
    ctx.lineTo(width - padR, midY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = "600 10.5px Inter, sans-serif";
    ctx.fillStyle = "#15803d";
    ctx.fillText("Fast Wins (ideal)", padL + 8, padT + 14);
    ctx.fillStyle = "#0369a1";
    ctx.fillText("Bloated Wins (trim prompt/search)", midX + 8, padT + 14);
    ctx.fillStyle = "#64748b";
    ctx.fillText("Short Failures / Wrong Edit", padL + 8, padT + plotH - 8);
    ctx.fillStyle = "#b91c1c";
    ctx.fillText("Runaway Failures (loops / max-iter)", midX + 8, padT + plotH - 8);

    // Axes
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(width - padR, padT + plotH);
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, padT + plotH);
    ctx.stroke();

    // Points
    for (let i = 0; i < count; i++) {
      const step = points.checkpoint_step[i];
      if (stepRange && (step < stepRange[0] || step > stepRange[1])) continue;
      const x = padL + (xs[i] / maxX) * plotW;
      const jitter = (((i * 2654435761) % 100) / 100 - 0.5) * 0.24;
      const baseY = points.reward[i] >= 0.5 ? 0.78 : 0.22;
      const yVal = Math.max(0.06, Math.min(0.94, baseY + jitter));
      const y = padT + plotH - yVal * plotH;

      let fill = "rgba(100, 116, 139, 0.72)";
      if (points.error_type[i] === "api_timeout" || points.error_type[i] === "service_unavailable") {
        fill = "rgba(124, 58, 237, 0.85)";
      } else if (points.error_type[i]) {
        fill = "rgba(220, 38, 38, 0.82)";
      } else if (points.has_tool_loop[i]) {
        fill = "rgba(217, 119, 6, 0.85)";
      } else if (points.reward[i] >= 0.5) {
        fill = "rgba(22, 163, 74, 0.78)";
      }

      const r = i === hoverIdx ? 6.5 : 4.3;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = i === hoverIdx ? "#0f172a" : "#ffffff";
      ctx.lineWidth = i === hoverIdx ? 2 : 1;
      ctx.stroke();
    }

    // Axis labels & ticks
    ctx.fillStyle = "#475569";
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText("PASS", 10, padT + plotH * 0.24);
    ctx.fillText("FAIL", 10, padT + plotH * 0.8);
    ctx.fillText("0", padL, height - 16);
    const midLabel =
      xAxis === "total_tokens" ? `${Math.round(maxX / 2000)}k` : `${Math.round(maxX / 2)}`;
    const maxLabel =
      xAxis === "total_tokens" ? `${Math.round(maxX / 1000)}k tok` : `${maxX} searches`;
    ctx.fillText(midLabel, midX - 10, height - 16);
    ctx.fillText(maxLabel, width - padR - maxLabel.length * 6.8, height - 16);
  }, [points, count, xAxis, stepRange, hoverIdx]);

  const nearestIndex = (clientX: number, clientY: number): number => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect || count === 0) return -1;
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    const xs = points[xAxis];
    let maxX = 1;
    for (let i = 0; i < count; i++) if (xs[i] > maxX) maxX = xs[i];
    maxX = Math.ceil(maxX * 1.05);
    const padL = 56;
    const padR = 18;
    const padT = 18;
    const padB = 34;
    const plotW = rect.width - padL - padR;
    const plotH = rect.height - padT - padB;
    let best = -1;
    let bestDist = 260;
    for (let i = 0; i < count; i++) {
      const step = points.checkpoint_step[i];
      if (stepRange && (step < stepRange[0] || step > stepRange[1])) continue;
      const px = padL + (xs[i] / maxX) * plotW;
      const jitter = (((i * 2654435761) % 100) / 100 - 0.5) * 0.24;
      const baseY = points.reward[i] >= 0.5 ? 0.78 : 0.22;
      const yVal = Math.max(0.06, Math.min(0.94, baseY + jitter));
      const py = padT + plotH - yVal * plotH;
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
        <div className="card-title-block">
          <h2 className="card-title">Outcome vs. Token Cost ({count.toLocaleString()} rollouts)</h2>
          <p className="card-subtitle">
            Each dot is one real GitHub issue rollout. Click any dot to open its full transcript and git diff.
          </p>
        </div>
        <button
          className="btn-sm"
          onClick={() =>
            setXAxis((prev) =>
              prev === "total_tokens" ? "num_search_calls" : "total_tokens"
            )
          }
        >
          X-Axis: {xAxis === "total_tokens" ? "Total Tokens" : "File View / Search Calls"}
        </button>
      </div>

      <div className="legend-row" style={{ marginBottom: 8 }}>
        <span><span className="legend-dot" style={{ background: "#16a34a" }} />Resolved (PASS)</span>
        <span><span className="legend-dot" style={{ background: "#64748b" }} />Submitted, Failed Eval</span>
        <span><span className="legend-dot" style={{ background: "#d97706" }} />Tool Loop</span>
        <span><span className="legend-dot" style={{ background: "#dc2626" }} />Aborted / Max-Iter</span>
        <span><span className="legend-dot" style={{ background: "#7c3aed" }} />API Timeout</span>
      </div>

      <canvas
        ref={canvasRef}
        style={{ width: "100%", height: 250, display: "block", cursor: "pointer" }}
        onMouseMove={(e) => setHoverIdx(nearestIndex(e.clientX, e.clientY))}
        onMouseLeave={() => setHoverIdx(-1)}
        onClick={(e) => {
          const idx = nearestIndex(e.clientX, e.clientY);
          if (idx >= 0) onSelectTrajectory(points.trajectory_id[idx]);
        }}
      />

      <div className="action-callout" style={{ marginTop: 8 }}>
        {hoverIdx >= 0 ? (
          <span>
            <strong>{points.task_id?.[hoverIdx] ?? points.trajectory_id[hoverIdx]}</strong> ·{" "}
            {points.reward[hoverIdx] >= 0.5 ? "PASS" : "FAIL"} ·{" "}
            {points.total_tokens[hoverIdx].toLocaleString()} tokens ·{" "}
            {points.num_search_calls[hoverIdx]} searches
            {points.error_type[hoverIdx] ? ` · ${points.error_type[hoverIdx]}` : ""} —{" "}
            <em>click dot to inspect full trace</em>
          </span>
        ) : (
          <span>
            <strong>How to read this:</strong> Focus on the bottom-right red dots first — those burned the most GPU tokens and still scored 0. Click any dot to see where it got stuck.
          </span>
        )}
      </div>
    </div>
  );
};
