import React, { useEffect, useMemo, useState } from "react";
import type { StepItem, TrajectoryRecord } from "../types";
import { StageTimelineRibbon } from "./StageTimelineRibbon";

export type ZoomPreset = "overview" | "balanced" | "full";

interface AnalyzedTurn {
  step: StepItem;
  index: number;
  structScore: number;
  queryRel: number;
  roleTag: string;
  headline: string;
  behaviorSnippet: string;
  hasError: boolean;
  isEdit: boolean;
  isTest: boolean;
  isFinish: boolean;
  hasCodeOrRaw: boolean;
  touchedFiles: string[];
  signatures: string[];
  redundancyKey: string;
  errorType: string;
}

interface CausalEdge {
  to: number;
  weight: number;
  reason: string;
}

interface Props {
  trace: TrajectoryRecord;
  flaggedStep?: number | null;
  evidenceSnippet?: string;
  activeQueryId?: string;
  jumpTargetStep?: number | null;
  onJumpHandled?: () => void;
}

function shortPath(p: string): string {
  if (!p) return "";
  const cleaned = p.replace(/^\/workspace\/[^/]+\//, "").replace(/^\/workspace\//, "");
  const parts = cleaned.split("/").filter(Boolean);
  if (parts.length <= 2) return cleaned;
  return `…/${parts.slice(-2).join("/")}`;
}

function stripCodeAndNoise(text: string): string {
  return text
    .replace(/<uploaded_files>[\s\S]*?<\/uploaded_files>/gi, "")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/`([^`]{45,})`/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function extractUserSummary(problemStatement?: string): { headline: string; preview: string; full: string } {
  const full = (problemStatement || "").trim();
  if (!full) {
    return {
      headline: "Solve repository issue",
      preview: "No user prompt text was recorded for this trajectory.",
      full: "",
    };
  }
  const issueMatch = full.match(/<issue_description>([\s\S]*?)<\/issue_description>/i);
  const core = issueMatch
    ? issueMatch[1].trim()
    : full
        .replace(/^I've uploaded a python code repository[^.]*\.\s*/i, "")
        .replace(/^Consider the following (?:issue|PR) description:\s*/i, "")
        .trim();
  const lines = core
    .split("\n")
    .map((l) => l.replace(/^#+\s*/, "").replace(/^[-*]\s*/, "").trim())
    .filter((l) => l.length > 8 && !l.startsWith("<") && !l.startsWith("```") && !l.startsWith("/workspace"));
  const cleaned = stripCodeAndNoise(core);
  const headline = (lines[0] || cleaned.slice(0, 96)).slice(0, 100);
  const rest = lines.length > 1 ? stripCodeAndNoise(lines.slice(1).join(" ")) : cleaned;
  const previewSrc = rest.length > 20 ? rest : cleaned;
  const preview = previewSrc.length > 220 ? previewSrc.slice(0, 219).trimEnd() + "…" : previewSrc;
  return { headline, preview, full };
}

function extractFilesFromText(text: string): string[] {
  const matches = text.match(/[A-Za-z0-9_/-]+\.(?:py|ts|tsx|js|rs|toml|yaml|yml|json|md)\b/g) || [];
  return Array.from(new Set(matches.map(shortPath))).slice(0, 5);
}

function extractErrorType(output: string): string {
  const m = output.match(/\b([A-Z][A-Za-z]+Error|Exception|FAILED|Timeout)\b/);
  return m ? m[1] : "";
}

function makeQueryBiasedSnippet(rawText: string, keywords: string[], maxChars = 165): string {
  const clean = stripCodeAndNoise(rawText);
  if (!clean) return "";
  if (clean.length <= maxChars) return clean;
  const sentences = clean.split(/(?<=[.!?])\s+/).filter(Boolean);
  let best = sentences[0] ?? clean.slice(0, maxChars);
  let bestScore = -1;
  for (const s of sentences) {
    const low = s.toLowerCase();
    let score = 0;
    for (const kw of keywords) {
      if (kw && low.includes(kw.toLowerCase())) score += 3;
    }
    if (/fail|error|bug|fix|test|pass|loop|stuck|verify|submit|instead|because/.test(low)) {
      score += 1;
    }
    if (score > bestScore) {
      bestScore = score;
      best = s;
    }
  }
  return best.length <= maxChars ? best : best.slice(0, maxChars - 1).trimEnd() + "…";
}

function summarizeCodeDiff(cmd: string): string {
  if (!cmd.startsWith("str_replace ") || !cmd.includes("\n--- old\n")) return "";
  const [, rest] = cmd.split("\n--- old\n");
  if (!rest) return "";
  const [oldPart, newPart] = rest.split("\n+++ new\n");
  const delLines = oldPart ? oldPart.split("\n").length : 0;
  const addLines = newPart ? newPart.split("\n").length : 0;
  return `+${addLines} / -${delLines} lines`;
}

function summarizeTestResult(output: string, isError: boolean): string {
  const match = output.match(/(\d+\s+(?:passed|failed|error|skipped)[^\n]{0,60})/i);
  if (match) return match[1].trim();
  const errLine = output
    .split("\n")
    .find((l) => /AssertionError|SyntaxError|TypeError|AttributeError|ImportError|FAILED|Error:/.test(l));
  if (errLine) return errLine.trim().slice(0, 95);
  return isError ? "Exited with error" : "Completed cleanly";
}

function queryRelevanceScore(
  queryId: string,
  turn: { isEdit: boolean; isTest: boolean; isFinish: boolean; hasError: boolean; content: string }
): number {
  const low = turn.content.toLowerCase();
  if (queryId === "passed_own_tests_failed_eval") {
    if (turn.isTest || turn.isFinish) return 0.9;
    if (/pass|verif|test|all tests|finish|submit/.test(low)) return 0.7;
    return 0.1;
  }
  if (queryId === "stuck_in_loop") {
    if (turn.hasError) return 0.85;
    if (/retry|again|same|stuck|repeat/.test(low)) return 0.65;
    return 0.1;
  }
  if (queryId === "max_iterations_exhausted") {
    if (turn.isEdit || turn.isTest) return 0.7;
    return 0.2;
  }
  if (queryId === "infra_timeout") {
    if (turn.hasError || /timeout|unavailable|connection/.test(low)) return 0.9;
    return 0.05;
  }
  return turn.isEdit || turn.isTest || turn.hasError ? 0.5 : 0.15;
}

function analyzeTurns(
  steps: StepItem[],
  flaggedStep?: number | null,
  evidenceSnippet = "",
  activeQueryId = "all"
): AnalyzedTurn[] {
  const keywords = evidenceSnippet
    .split(/\W+/)
    .filter((w) => w.length >= 4)
    .slice(0, 6);

  const raw = steps.map((step, index) => {
    const hasError = step.tool_calls.some((c) => c.is_error || (c.exit_code ?? 0) !== 0);
    let isEdit = false;
    let isTest = false;
    let isFinish = false;
    let primaryHeadline = "";
    let outcomeNote = "";
    let errorType = "";
    const fileSet = new Set<string>();
    const sigs: string[] = [];

    for (const call of step.tool_calls) {
      const f = shortPath(call.target_path);
      if (f) fileSet.add(f);
      for (const extraF of extractFilesFromText(call.command || "")) fileSet.add(extraF);
      if (call.command_signature) sigs.push(call.command_signature);
      if (call.is_error && call.output && !errorType) {
        errorType = extractErrorType(call.output);
      }

      const cmd = (call.command || "").trim();
      if (call.tool_name === "finish") {
        isFinish = true;
        primaryHeadline = "Submitted final patch";
        outcomeNote = cmd.replace(/^finish:\s*/i, "");
      } else if (call.tool_name === "str_replace_editor") {
        if (cmd.startsWith("str_replace")) {
          isEdit = true;
          const delta = summarizeCodeDiff(cmd);
          primaryHeadline = `Edited ${f || "file"}${delta ? ` (${delta})` : ""}`;
        } else if (cmd.startsWith("create")) {
          isEdit = true;
          primaryHeadline = `Created ${f || "file"}`;
        } else {
          primaryHeadline = primaryHeadline || `Read ${f || "directory"}`;
        }
      } else if (call.tool_name === "execute_bash") {
        const firstLine = cmd.split("\n")[0];
        const low = firstLine.toLowerCase();
        if (/pytest|unittest|nosetests|python -m test|tox|cargo test/.test(low)) {
          isTest = true;
          outcomeNote = summarizeTestResult(call.output || "", Boolean(call.is_error));
          primaryHeadline = `Ran tests — ${call.is_error ? "FAILED" : "PASSED"}`;
        } else {
          const shortCmd = firstLine.slice(0, 56) + (firstLine.length > 56 ? "…" : "");
          primaryHeadline = primaryHeadline || `Ran shell: ${shortCmd}`;
          if (call.is_error && call.output) outcomeNote = summarizeTestResult(call.output, true);
        }
      }
    }

    if (!primaryHeadline) {
      primaryHeadline = makeQueryBiasedSnippet(step.content || step.thinking, keywords, 80) || "Planned next step";
    }
    const proseSource = [step.content, outcomeNote, step.thinking].filter(Boolean).join(" ");
    const behaviorSnippet = makeQueryBiasedSnippet(proseSource, keywords, 160);
    const hasCodeOrRaw = step.tool_calls.some((c) => Boolean(c.command || c.output));
    const touchedFiles = Array.from(fileSet);

    const primarySig = sigs[0] || `${step.stage_hint}:${touchedFiles[0] || ""}`;
    const redundancyKey = `${primarySig}|${hasError ? `err:${errorType}` : "ok"}`;

    return {
      step,
      index,
      hasError,
      isEdit,
      isTest,
      isFinish,
      hasCodeOrRaw,
      touchedFiles,
      signatures: sigs,
      redundancyKey,
      errorType,
      headline: primaryHeadline,
      behaviorSnippet,
    };
  });

  const firstEditIdx = raw.findIndex((r) => r.isEdit);
  const lastEditIdx = (() => {
    for (let i = raw.length - 1; i >= 0; i--) if (raw[i].isEdit) return i;
    return -1;
  })();
  const lastTestIdx = (() => {
    for (let i = raw.length - 1; i >= 0; i--) if (raw[i].isTest) return i;
    return -1;
  })();
  const firstErrIdx = raw.findIndex((r) => r.hasError);

  return raw.map((r, idx) => {
    const isFlagged = flaggedStep != null && r.step.step_number === flaggedStep;
    let structScore = 0.15;
    let roleTag = "Explore";

    if (isFlagged) {
      structScore = 1.0;
      roleTag = "Flagged";
    } else if (idx === raw.length - 1 || r.isFinish) {
      structScore = 0.95;
      roleTag = r.isFinish ? "Submit" : "Final";
    } else if (idx === 0) {
      structScore = 0.9;
      roleTag = "Start";
    } else if (idx === lastTestIdx) {
      structScore = 0.88;
      roleTag = r.hasError ? "Test fail" : "Final test";
    } else if (idx === firstEditIdx) {
      structScore = 0.84;
      roleTag = "First edit";
    } else if (idx === lastEditIdx && lastEditIdx !== firstEditIdx) {
      structScore = 0.8;
      roleTag = "Last edit";
    } else if (idx === firstErrIdx) {
      structScore = 0.78;
      roleTag = "First error";
    } else if (r.isEdit) {
      structScore = 0.56;
      roleTag = "Edit";
    } else if (r.isTest) {
      structScore = 0.54;
      roleTag = r.hasError ? "Test fail" : "Test";
    } else if (r.hasError) {
      structScore = 0.52;
      roleTag = "Error";
    } else if (r.step.stage_hint === "plan" && r.step.content.length > 80) {
      structScore = 0.42;
      roleTag = "Plan";
    }

    const queryRel = queryRelevanceScore(activeQueryId, {
      isEdit: r.isEdit,
      isTest: r.isTest,
      isFinish: r.isFinish,
      hasError: r.hasError,
      content: r.step.content,
    });

    return { ...r, structScore, queryRel, roleTag };
  });
}

// Build causal graph: temporal edges (w=1.0), shared file artifact edges (w=0.35), shared error/signature edges (w=0.35)
function buildCausalGraph(turns: AnalyzedTurn[]): CausalEdge[][] {
  const n = turns.length;
  const adj: CausalEdge[][] = Array.from({ length: n }, () => []);
  const addBidirectional = (a: number, b: number, weight: number, reason: string) => {
    if (a === b) return;
    adj[a].push({ to: b, weight, reason });
    adj[b].push({ to: a, weight, reason });
  };

  for (let i = 0; i < n - 1; i++) {
    addBidirectional(i, i + 1, 1.0, "adjacent");
  }

  // Artifact edges: link edits, tests, errors, and final submission touching the same file F
  const lastByFile = new Map<string, number>();
  for (let i = 0; i < n; i++) {
    const t = turns[i];
    if (!t.isEdit && !t.isTest && !t.hasError && !t.isFinish) continue;
    for (const f of t.touchedFiles) {
      const prev = lastByFile.get(f);
      if (prev !== undefined && Math.abs(i - prev) > 1) {
        addBidirectional(prev, i, 0.35, `shared file ${f}`);
      }
      lastByFile.set(f, i);
    }
  }

  // Error/signature edges: link identical failing signatures
  const lastByErr = new Map<string, number>();
  for (let i = 0; i < n; i++) {
    const t = turns[i];
    if (!t.hasError || !t.errorType) continue;
    const prev = lastByErr.get(t.errorType);
    if (prev !== undefined && Math.abs(i - prev) > 1) {
      addBidirectional(prev, i, 0.4, `same ${t.errorType}`);
    }
    lastByErr.set(t.errorType, i);
  }

  return adj;
}

// Dijkstra multi-source shortest path from focal anchor set F
function computeGraphDistances(
  n: number,
  adj: CausalEdge[][],
  foci: number[]
): { dist: number[]; linkReason: (string | null)[] } {
  const dist = Array(n).fill(Infinity);
  const linkReason: (string | null)[] = Array(n).fill(null);
  const visited = Array(n).fill(false);

  for (const f of foci) {
    if (f >= 0 && f < n) dist[f] = 0;
  }

  for (let iter = 0; iter < n; iter++) {
    let u = -1;
    let best = Infinity;
    for (let i = 0; i < n; i++) {
      if (!visited[i] && dist[i] < best) {
        best = dist[i];
        u = i;
      }
    }
    if (u === -1 || best === Infinity) break;
    visited[u] = true;
    for (const edge of adj[u]) {
      const cand = dist[u] + edge.weight;
      if (cand < dist[edge.to]) {
        dist[edge.to] = cand;
        linkReason[edge.to] = edge.reason !== "adjacent" ? edge.reason : linkReason[u];
      }
    }
  }
  return { dist, linkReason };
}

function buildBridgeInfo(hidden: AnalyzedTurn[]) {
  const edits = hidden.filter((h) => h.isEdit).length;
  const tests = hidden.filter((h) => h.isTest).length;
  const errors = hidden.filter((h) => h.hasError).length;
  const views = Math.max(0, hidden.length - edits - tests);
  const files = Array.from(new Set(hidden.flatMap((h) => h.touchedFiles))).slice(0, 3);
  const parts: string[] = [];
  if (views > 0) parts.push(`${views} read${views === 1 ? "" : "s"}`);
  if (edits > 0) parts.push(`${edits} edit${edits === 1 ? "" : "s"}`);
  if (tests > 0) parts.push(`${tests} test${tests === 1 ? "" : "s"}`);
  const summary = parts.join(" · ") + (files.length ? ` (${files.join(", ")})` : "");
  return { summary, errors };
}

const ContextFoldedOutput: React.FC<{ text: string; isError?: boolean }> = ({ text, isError }) => {
  const [showAll, setShowAll] = useState(false);
  const lines = useMemo(() => text.split("\n"), [text]);
  const anchorIdx = useMemo(() => {
    const idx = lines.findIndex((l) =>
      /FAILED|Error:|AssertionError|Traceback|SyntaxError|passed|failed/.test(l)
    );
    return idx >= 0 ? idx : Math.max(0, lines.length - 5);
  }, [lines]);

  if (showAll || lines.length <= 10) {
    return (
      <pre className={`mono-pre ${isError ? "" : "light"}`} style={{ maxHeight: 260 }}>
        {text}
      </pre>
    );
  }
  const start = Math.max(0, anchorIdx - 2);
  const end = Math.min(lines.length, anchorIdx + 5);
  return (
    <div className="folded-log-box">
      {start > 0 && (
        <button className="folded-log-btn" onClick={() => setShowAll(true)}>
          ··· {start} lines above hidden — show full output
        </button>
      )}
      <pre className={`mono-pre ${isError ? "" : "light"}`} style={{ margin: 0, borderRadius: 0 }}>
        {lines.slice(start, end).join("\n")}
      </pre>
      {lines.length - end > 0 && (
        <button className="folded-log-btn" onClick={() => setShowAll(true)}>
          ··· {lines.length - end} lines below hidden — show full output
        </button>
      )}
    </div>
  );
};

export const FisheyeTraceView: React.FC<Props> = ({
  trace,
  flaggedStep,
  evidenceSnippet = "",
  activeQueryId = "all",
  jumpTargetStep,
  onJumpHandled,
}) => {
  const [zoom, setZoom] = useState<ZoomPreset>("overview");
  const [focusIdx, setFocusIdx] = useState<number>(0);
  const [manualReveals, setManualReveals] = useState<Set<number>>(new Set());
  const [expandedUserMsg, setExpandedUserMsg] = useState<boolean>(false);

  const turns = useMemo(
    () => analyzeTurns(trace.steps, flaggedStep, evidenceSnippet, activeQueryId),
    [trace.steps, flaggedStep, evidenceSnippet, activeQueryId]
  );

  const causalAdj = useMemo(() => buildCausalGraph(turns), [turns]);
  const userSummary = useMemo(
    () => extractUserSummary(trace.problem_statement),
    [trace.problem_statement]
  );

  const flaggedIdx = useMemo(() => {
    if (flaggedStep == null) return -1;
    return turns.findIndex((t) => t.step.step_number === flaggedStep);
  }, [turns, flaggedStep]);

  useEffect(() => {
    setManualReveals(new Set());
    setExpandedUserMsg(false);
    if (flaggedIdx >= 0) setFocusIdx(flaggedIdx);
    else setFocusIdx(Math.max(0, turns.length - 1));
  }, [trace.trajectory_id, flaggedIdx, turns.length]);

  const jumpToStepNumber = (stepNumber: number) => {
    const idx = turns.findIndex((it) => it.step.step_number === stepNumber);
    if (idx >= 0) {
      setFocusIdx(idx);
      setManualReveals((prev) => new Set(prev).add(stepNumber));
      requestAnimationFrame(() => {
        const el = document.querySelector(`[data-step="${stepNumber}"]`);
        el?.scrollIntoView({ behavior: "smooth", block: "center" });
      });
    }
  };

  useEffect(() => {
    if (jumpTargetStep != null) {
      jumpToStepNumber(jumpTargetStep);
      onJumpHandled?.();
    }
  }, [jumpTargetStep]);

  // Multi-focal set F = { clicked focus, flagged anchor }
  const { dist, linkReason } = useMemo(() => {
    const foci = [focusIdx];
    if (flaggedIdx >= 0 && flaggedIdx !== focusIdx) foci.push(flaggedIdx);
    return computeGraphDistances(turns.length, causalAdj, foci);
  }, [turns.length, causalAdj, focusIdx, flaggedIdx]);

  // Compute revisited 4-term DOI with submodular MMR redundancy folding + causal closure
  const { blocks, linkedStepNums, visibleTurnCount } = useMemo(() => {
    const threshold = zoom === "overview" ? 0.52 : zoom === "balanced" ? 0.24 : -99;
    const alpha = 0.65;
    const beta = 0.25;
    const gamma = 0.22;
    const delta = 0.55;

    const selected = new Set<number>();
    const seenRedundancy = new Map<string, number>();

    // Greedy selection in descending baseline DOI order so MMR redundancy folds repeated identical retries
    const baseScores = turns.map((t, i) => ({
      i,
      base: alpha * t.structScore + beta * t.queryRel - gamma * Math.min(dist[i], 6),
    }));
    baseScores.sort((a, b) => b.base - a.base);

    for (const entry of baseScores) {
      const t = turns[entry.i];
      const isFocus = entry.i === focusIdx;
      const isManual = manualReveals.has(t.step.step_number);
      const repCount = seenRedundancy.get(t.redundancyKey) ?? 0;
      const redundPenalty = repCount > 0 ? delta : 0;
      const finalDoi = entry.base - redundPenalty;

      if (isFocus || isManual || zoom === "full" || finalDoi >= threshold) {
        selected.add(entry.i);
        seenRedundancy.set(t.redundancyKey, repCount + 1);
      }
    }

    // Causal closure: if a test failure or submission is visible, include the most recent edit to any shared file
    for (const idx of Array.from(selected)) {
      const t = turns[idx];
      if ((t.isTest && t.hasError) || t.isFinish) {
        for (const f of t.touchedFiles) {
          for (let j = idx - 1; j >= 0; j--) {
            if (turns[j].isEdit && turns[j].touchedFiles.includes(f)) {
              selected.add(j);
              break;
            }
          }
        }
      }
    }

    // Highlight turns causally linked to the user's clicked focus via artifact/error edges
    const linked = new Set<number>();
    for (const edge of causalAdj[focusIdx] ?? []) {
      if (edge.reason !== "adjacent") {
        linked.add(turns[edge.to].step.step_number);
      }
    }

    // Build ordered stream of visible turns, folded repetition motifs, and collapsed gap bridges
    type Block =
      | {
          kind: "step";
          item: AnalyzedTurn;
          isFocus: boolean;
          causalLabel: string | null;
          foldedRepeats: AnalyzedTurn[];
        }
      | { kind: "gap"; id: string; hidden: AnalyzedTurn[] };

    const out: Block[] = [];
    let gapBuf: AnalyzedTurn[] = [];

    const flushGap = () => {
      if (gapBuf.length === 0) return;
      out.push({
        kind: "gap",
        id: `${gapBuf[0].step.step_number}-${gapBuf[gapBuf.length - 1].step.step_number}`,
        hidden: gapBuf,
      });
      gapBuf = [];
    };

    let i = 0;
    while (i < turns.length) {
      if (selected.has(i)) {
        flushGap();
        const cur = turns[i];
        // Fold consecutive hidden duplicates with the same redundancyKey right into a loop motif badge on this turn
        const foldedRepeats: AnalyzedTurn[] = [];
        let j = i + 1;
        while (
          j < turns.length &&
          !selected.has(j) &&
          turns[j].redundancyKey === cur.redundancyKey
        ) {
          foldedRepeats.push(turns[j]);
          j++;
        }
        const directEdge = (causalAdj[focusIdx] ?? []).find(
          (e) => e.to === i && e.reason !== "adjacent"
        );
        const causalLabel =
          i !== focusIdx
            ? directEdge?.reason ?? (dist[i] < 1.0 && Math.abs(i - focusIdx) > 1 ? linkReason[i] : null)
            : null;
        out.push({
          kind: "step",
          item: cur,
          isFocus: i === focusIdx,
          causalLabel,
          foldedRepeats,
        });
        i = j;
      } else {
        gapBuf.push(turns[i]);
        i++;
      }
    }
    flushGap();

    return {
      blocks: out,
      linkedStepNums: linked,
      visibleTurnCount: out.filter((b) => b.kind === "step").length,
    };
  }, [turns, causalAdj, dist, linkReason, focusIdx, zoom, manualReveals]);

  const focusedStepNum = turns[focusIdx]?.step.step_number ?? 1;

  const revealTurns = (list: AnalyzedTurn[]) => {
    setManualReveals((prev) => {
      const next = new Set(prev);
      for (const t of list) next.add(t.step.step_number);
      return next;
    });
  };

  return (
    <div data-testid="fisheye-trace-view">
      {/* Calm Fisheye Detail Controls */}
      <div className="zoom-control-bar" data-testid="fisheye-zoom-bar">
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span style={{ fontSize: 12, fontWeight: 500, color: "var(--muted)" }}>
            Detail:
          </span>
          <div className="tab-strip">
            <button
              className={`tab-btn ${zoom === "overview" ? "active" : ""}`}
              onClick={() => {
                setZoom("overview");
                setManualReveals(new Set());
              }}
            >
              Overview
            </button>
            <button
              className={`tab-btn ${zoom === "balanced" ? "active" : ""}`}
              onClick={() => {
                setZoom("balanced");
                setManualReveals(new Set());
              }}
            >
              Decisions
            </button>
            <button
              className={`tab-btn ${zoom === "full" ? "active" : ""}`}
              onClick={() => {
                setZoom("full");
                setManualReveals(new Set());
              }}
            >
              All ({turns.length})
            </button>
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <span className="meta-pill">
            Focus #{focusedStepNum} · {visibleTurnCount}/{turns.length} turns
          </span>
          {manualReveals.size > 0 && (
            <button className="btn-sm" onClick={() => setManualReveals(new Set())}>
              Re-fold
            </button>
          )}
        </div>
      </div>

      {/* Calm 3-Color Timeline */}
      <StageTimelineRibbon
        steps={trace.steps}
        activeStep={focusedStepNum}
        linkedSteps={linkedStepNums}
        onJumpStep={jumpToStepNumber}
      />

      {/* Unified Conversation Stream: USER Message #0 -> AGENT Fisheye Turns */}
      <div className="trace-stream">
        {/* Prominent User Task Message */}
        <div className="user-message-card" data-testid="user-message-card">
          <div className="fisheye-card-head">
            <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flex: 1 }}>
              <span className="speaker-pill user-pill">USER</span>
              <span className="turn-headline">{userSummary.headline}</span>
            </div>
            {userSummary.full.length > 220 && (
              <button
                className="btn-sm"
                onClick={() => setExpandedUserMsg((v) => !v)}
              >
                {expandedUserMsg ? "Collapse prompt" : "Read full prompt"}
              </button>
            )}
          </div>
          {!expandedUserMsg ? (
            <div className="fisheye-snippet">{userSummary.preview}</div>
          ) : (
            <pre className="mono-pre light" style={{ maxHeight: 280, marginTop: 8 }}>
              {userSummary.full}
            </pre>
          )}
        </div>

        {blocks.map((block) => {
          if (block.kind === "gap") {
            const info = buildBridgeInfo(block.hidden);
            const midItem = block.hidden[Math.floor(block.hidden.length / 2)];
            const keyItems = block.hidden.filter((h) => h.structScore >= 0.5);
            return (
              <div
                key={`gap-${block.id}`}
                className="trace-gap-bridge"
                data-testid="fisheye-gap-bridge"
              >
                <div className="trace-gap-info">
                  <span className="trace-gap-dots">···</span>
                  <strong>
                    {block.hidden.length} agent turn{block.hidden.length === 1 ? "" : "s"}
                  </strong>
                  <span className="trace-gap-summary">{info.summary}</span>
                  {info.errors > 0 && (
                    <span className="badge danger">{info.errors} error{info.errors === 1 ? "" : "s"}</span>
                  )}
                </div>
                <div style={{ display: "flex", gap: 6, flexShrink: 0, flexWrap: "wrap" }}>
                  {keyItems.length > 0 && keyItems.length < block.hidden.length && (
                    <button className="btn-sm" onClick={() => revealTurns(keyItems)}>
                      +{keyItems.length} key
                    </button>
                  )}
                  <button className="btn-sm" onClick={() => setFocusIdx(midItem.index)}>
                    Focus middle
                  </button>
                  <button className="btn-sm" onClick={() => revealTurns(block.hidden)}>
                    Show all {block.hidden.length}
                  </button>
                </div>
              </div>
            );
          }

          const { item, isFocus, causalLabel, foldedRepeats } = block;
          return (
            <AgentTurnCard
              key={item.step.step_id}
              item={item}
              isFocus={isFocus}
              causalLabel={causalLabel}
              foldedRepeats={foldedRepeats}
              onFocus={() => setFocusIdx(item.index)}
              onExpandRepeats={() => revealTurns(foldedRepeats)}
            />
          );
        })}
      </div>
    </div>
  );
};

const AgentTurnCard: React.FC<{
  item: AnalyzedTurn;
  isFocus: boolean;
  causalLabel: string | null;
  foldedRepeats: AnalyzedTurn[];
  onFocus: () => void;
  onExpandRepeats: () => void;
}> = ({ item, isFocus, causalLabel, foldedRepeats, onFocus, onExpandRepeats }) => {
  const [showRawCode, setShowRawCode] = useState(false);
  const [showFullProse, setShowFullProse] = useState(false);
  const { step, roleTag, headline, behaviorSnippet, hasError, hasCodeOrRaw } = item;

  useEffect(() => {
    if (!isFocus) {
      setShowRawCode(false);
      setShowFullProse(false);
    }
  }, [isFocus]);

  const roleTone = hasError || roleTag === "Flagged" ? "danger" : roleTag === "Submit" ? "ok" : "";

  return (
    <div
      data-testid="fisheye-card"
      data-step={step.step_number}
      data-focused={isFocus ? "true" : "false"}
      className={`fisheye-card ${isFocus ? "is-focus" : causalLabel ? "is-linked" : ""} ${
        hasError ? "has-error" : ""
      }`}
      onClick={() => {
        if (!isFocus) onFocus();
      }}
    >
      <div className="fisheye-card-head">
        <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flex: 1 }}>
          <span className={`speaker-pill ${isFocus ? "focus-pill" : ""}`}>
            AGENT #{step.step_number}
          </span>
          <span className={`badge ${roleTone}`}>{roleTag}</span>
          {causalLabel && (
            <span className="badge info" data-testid="causal-link-badge">
              Linked: {causalLabel}
            </span>
          )}
          <span className="turn-headline">{headline}</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
          {foldedRepeats.length > 0 && (
            <button
              className="btn-sm"
              data-testid="folded-repeat-btn"
              onClick={(e) => {
                e.stopPropagation();
                onExpandRepeats();
              }}
            >
              ↻ +{foldedRepeats.length} identical
            </button>
          )}
          {!isFocus && <span style={{ fontSize: 11, color: "var(--muted)" }}>Focus</span>}
        </div>
      </div>

      {behaviorSnippet && (
        <div className="fisheye-snippet">
          {showFullProse ? stripCodeAndNoise(step.content || step.thinking) : behaviorSnippet}
        </div>
      )}

      {isFocus && (
        <div className="fisheye-focus-footer" onClick={(e) => e.stopPropagation()}>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            {(step.content.length > 170 || step.thinking.length > 100) && (
              <button className="btn-sm" onClick={() => setShowFullProse((v) => !v)}>
                {showFullProse ? "Show 2-line preview" : "Read full reasoning"}
              </button>
            )}
            {hasCodeOrRaw && (
              <button
                className="btn-sm"
                data-testid="toggle-raw-code-btn"
                onClick={() => setShowRawCode((v) => !v)}
              >
                {showRawCode ? "Hide code & raw output ▲" : "Inspect code / raw output ▼"}
              </button>
            )}
            <span className="meta-pill">{step.tokens} tok</span>
          </div>

          {showRawCode && (
            <div style={{ marginTop: 10 }} data-testid="raw-code-panel">
              {step.tool_calls.map((call) => (
                <div key={call.tool_call_id} style={{ marginBottom: 10 }}>
                  <div style={{ fontSize: 11.5, fontWeight: 600, color: "var(--muted)", marginBottom: 4 }}>
                    {call.tool_name}
                    {call.target_path ? ` · ${shortPath(call.target_path)}` : ""}
                  </div>
                  {call.command && <ContextFoldedOutput text={call.command} isError={false} />}
                  {call.output && (
                    <div style={{ marginTop: 6 }}>
                      <ContextFoldedOutput text={call.output} isError={Boolean(call.is_error)} />
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
