import React, { useEffect, useMemo, useState } from "react";
import type { StepItem, TrajectoryRecord } from "../types";
import { StageTimelineRibbon } from "./StageTimelineRibbon";

export type ZoomPreset = "overview" | "balanced" | "full";

interface AnalyzedTurn {
  step: StepItem;
  index: number;
  roleTag: string;
  headline: string;
  behaviorSnippet: string;
  hasError: boolean;
  isEdit: boolean;
  isTest: boolean;
  isFinish: boolean;
  isTaskTracker: boolean;
  hasCodeOrRaw: boolean;
  touchedFiles: string[];
  loopKey: string;
  loopActionLabel: string;
  errorType: string;
  outputFingerprint: string;
}

interface TraceUnit {
  unitIndex: number;
  turns: AnalyzedTurn[];
  primary: AnalyzedTurn;
  isStuckLoop: boolean;
  isPreLoopTrigger: boolean;
  isFlaggedUnit: boolean;
  structScore: number;
  queryRel: number;
  roleTag: string;
  headline: string;
  behaviorSnippet: string;
  sameOutputCount: number;
  touchedFiles: string[];
  errorType: string;
  hasError: boolean;
  isEdit: boolean;
  isTest: boolean;
  isFinish: boolean;
}

interface CausalEdge {
  to: number;
  weight: number;
  reason: string;
}

interface Props {
  trace: TrajectoryRecord;
  flaggedStep?: number | null;
  findingLabel?: string;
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

function stripWorkspaceCd(cmd: string): string {
  return cmd.replace(/^cd\s+\/workspace\/[^\s;&|]+\s*&&\s*/i, "").trim();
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

function analyzeTurns(steps: StepItem[], evidenceSnippet = ""): AnalyzedTurn[] {
  const keywords = evidenceSnippet
    .split(/\W+/)
    .filter((w) => w.length >= 4)
    .slice(0, 6);

  return steps.map((step, index) => {
    const hasError = step.tool_calls.some((c) => c.is_error || (c.exit_code ?? 0) !== 0);
    let isEdit = false;
    let isTest = false;
    let isFinish = false;
    let isTaskTracker = false;
    let primaryHeadline = "";
    let outcomeNote = "";
    let errorType = "";
    let loopKey = `msg:${step.stage_hint}:${index}`;
    let loopActionLabel = "action";
    const fileSet = new Set<string>();
    const outputs: string[] = [];

    for (const call of step.tool_calls) {
      const f = shortPath(call.target_path);
      if (f) fileSet.add(f);
      for (const extraF of extractFilesFromText(call.command || "")) fileSet.add(extraF);
      if (call.output) outputs.push(call.output.trim().slice(0, 140));
      if (call.is_error && call.output && !errorType) {
        errorType = extractErrorType(call.output);
      }

      const rawCmd = (call.command || "").trim();
      const cmd = stripWorkspaceCd(rawCmd);

      if (call.tool_name === "finish") {
        isFinish = true;
        primaryHeadline = "Submitted final patch";
        outcomeNote = rawCmd.replace(/^finish:\s*/i, "");
        loopKey = "finish";
        loopActionLabel = "finish()";
      } else if (call.tool_name === "task_tracker") {
        isTaskTracker = true;
        const isView = /"command"\s*:\s*"view"/.test(rawCmd);
        const isPlan = /"command"\s*:\s*"plan"/.test(rawCmd);
        if (isView) {
          primaryHeadline = "Checked task tracker (view)";
          loopKey = "task_tracker:view";
          loopActionLabel = 'task_tracker("view")';
        } else if (isPlan) {
          primaryHeadline = "Updated task tracker plan";
          loopKey = "task_tracker:plan";
          loopActionLabel = 'task_tracker("plan")';
        } else {
          primaryHeadline = "Called task tracker";
          loopKey = `task_tracker:${rawCmd.slice(0, 40)}`;
          loopActionLabel = "task_tracker()";
        }
      } else if (call.tool_name === "str_replace_editor") {
        if (rawCmd.startsWith("str_replace")) {
          isEdit = true;
          const delta = summarizeCodeDiff(rawCmd);
          primaryHeadline = `Edited ${f || "file"}${delta ? ` (${delta})` : ""}`;
          loopKey = `edit:${f}:${hasError ? errorType : "ok"}`;
          loopActionLabel = `edit ${f || "file"}`;
        } else if (rawCmd.startsWith("create")) {
          isEdit = true;
          primaryHeadline = `Created ${f || "file"}`;
          loopKey = `create:${f}`;
          loopActionLabel = `create ${f || "file"}`;
        } else {
          primaryHeadline = primaryHeadline || `Read ${f || "directory"}`;
          const rangeMatch = rawCmd.match(/lines\s*\[[^\]]+\]/i);
          const rangeKey = rangeMatch ? rangeMatch[0] : "full";
          loopKey = hasError
            ? `view_err:${f}:${errorType || "err"}`
            : `view:${f}:${rangeKey}`;
          loopActionLabel = `read ${f || "file"}${rangeMatch ? ` ${rangeMatch[0]}` : ""}`;
        }
      } else if (call.tool_name === "execute_bash") {
        const firstLine = cmd.split("\n")[0];
        const low = firstLine.toLowerCase();
        if (/pytest|unittest|nosetests|python -m test|tox|cargo test/.test(low)) {
          isTest = true;
          outcomeNote = summarizeTestResult(call.output || "", Boolean(call.is_error));
          primaryHeadline = `Ran tests — ${call.is_error ? "FAILED" : "PASSED"}`;
          const normCmd = cmd.replace(/\s+/g, " ").slice(0, 96);
          loopKey = `test:${normCmd}:${call.is_error ? errorType || "fail" : "pass"}`;
          loopActionLabel = firstLine.slice(0, 56);
        } else {
          const shortCmd = firstLine.slice(0, 56) + (firstLine.length > 56 ? "…" : "");
          primaryHeadline = primaryHeadline || `Ran shell: ${shortCmd}`;
          const normCmd = cmd.replace(/\s+/g, " ").slice(0, 96);
          loopKey = `bash:${normCmd}:${call.is_error ? errorType || "err" : "ok"}`;
          loopActionLabel = shortCmd;
          if (call.is_error && call.output) outcomeNote = summarizeTestResult(call.output, true);
        }
      }
    }

    if (!primaryHeadline) {
      primaryHeadline = makeQueryBiasedSnippet(step.content || step.thinking, keywords, 80) || "Planned next step";
    }

    const proseSource = [step.content, outcomeNote, step.thinking].filter(Boolean).join(" ");
    const behaviorSnippet = makeQueryBiasedSnippet(proseSource, keywords, 165);
    const hasCodeOrRaw = step.tool_calls.some((c) => Boolean(c.command || c.output));
    const touchedFiles = Array.from(fileSet);

    let roleTag = "Explore";
    if (isFinish) roleTag = "Submit";
    else if (isEdit) roleTag = "Edit";
    else if (isTest) roleTag = hasError ? "Test fail" : "Test";
    else if (hasError) roleTag = "Error";
    else if (isTaskTracker) roleTag = "Tracker";
    else if (step.stage_hint === "plan") roleTag = "Plan";

    return {
      step,
      index,
      roleTag,
      headline: primaryHeadline,
      behaviorSnippet,
      hasError,
      isEdit,
      isTest,
      isFinish,
      isTaskTracker,
      hasCodeOrRaw,
      touchedFiles,
      loopKey,
      loopActionLabel,
      errorType,
      outputFingerprint: outputs.join("|"),
    };
  });
}

function queryRelevanceForUnit(
  queryKey: string,
  unit: {
    isStuckLoop: boolean;
    isPreLoopTrigger: boolean;
    isEdit: boolean;
    isTest: boolean;
    isFinish: boolean;
    hasError: boolean;
    isTaskTracker: boolean;
    isNearEnd: boolean;
  }
): number {
  if (queryKey === "stuck_in_loop") {
    if (unit.isStuckLoop) return 1.0;
    if (unit.isPreLoopTrigger) return 0.85;
    if (unit.isTaskTracker || unit.hasError) return 0.6;
    return 0.1;
  }
  if (queryKey === "passed_own_tests_failed_eval") {
    if (unit.isFinish || unit.isTest) return 0.9;
    if (unit.isEdit) return 0.65;
    return 0.1;
  }
  if (queryKey === "max_iterations_exhausted") {
    if (unit.isNearEnd || unit.isStuckLoop) return 0.9;
    if (unit.hasError || unit.isEdit) return 0.65;
    return 0.1;
  }
  if (queryKey === "infra_timeout") {
    if (unit.isNearEnd || unit.hasError) return 0.95;
    if (unit.isEdit) return 0.5;
    return 0.1;
  }
  if (queryKey === "wrong_patch") {
    if (unit.isEdit || unit.isFinish) return 0.85;
    if (unit.isTest || unit.hasError) return 0.7;
    return 0.1;
  }
  return unit.isStuckLoop || unit.isEdit || unit.isTest || unit.hasError || unit.isFinish ? 0.55 : 0.1;
}

// Stage 1: Group consecutive identical calls into first-class Episodes BEFORE DOI scoring
function buildTraceUnits(
  turns: AnalyzedTurn[],
  flaggedStep?: number | null,
  activeMode = "all"
): TraceUnit[] {
  const rawGroups: AnalyzedTurn[][] = [];
  let i = 0;
  while (i < turns.length) {
    const start = turns[i];
    let j = i + 1;
    // Never merge edits on different snippets or finish calls, DO merge identical loops/views/tests/trackers
    const mergeable = !start.isFinish && (!start.isEdit || start.hasError);
    while (mergeable && j < turns.length && turns[j].loopKey === start.loopKey) {
      j++;
    }
    rawGroups.push(turns.slice(i, j));
    i = j;
  }

  // Also detect A->B->A->B alternating loops of length >= 4 (e.g. task_tracker plan/view ping-pong)
  const unitsMeta = rawGroups.map((group, unitIndex) => {
    const primary = group[0];
    const isStuckLoop = group.length >= 3;
    const isFlaggedUnit = flaggedStep != null && group.some((g) => g.step.step_number === flaggedStep);
    const touchedFiles = Array.from(new Set(group.flatMap((g) => g.touchedFiles)));
    const hasError = group.some((g) => g.hasError);
    const errorType = group.find((g) => g.errorType)?.errorType || "";
    const sameOutputCount =
      group.length > 1 && group.every((g) => g.outputFingerprint && g.outputFingerprint === group[0].outputFingerprint)
        ? group.length
        : 0;

    return {
      unitIndex,
      turns: group,
      primary,
      isStuckLoop,
      isPreLoopTrigger: false,
      isFlaggedUnit,
      touchedFiles,
      errorType,
      hasError,
      isEdit: group.some((g) => g.isEdit),
      isTest: group.some((g) => g.isTest),
      isFinish: group.some((g) => g.isFinish),
      isTaskTracker: group.some((g) => g.isTaskTracker),
      sameOutputCount,
    };
  });

  // Mark the 1 unit immediately preceding each stuck loop so the user sees what triggered the loop
  for (let u = 1; u < unitsMeta.length; u++) {
    if (unitsMeta[u].isStuckLoop && !unitsMeta[u - 1].isStuckLoop) {
      unitsMeta[u - 1].isPreLoopTrigger = true;
    }
  }

  // Structural anchors across the whole trajectory arc (so Overview always tells the full story)
  const firstEditU = unitsMeta.findIndex((u) => u.isEdit);
  const lastEditU = (() => {
    for (let u = unitsMeta.length - 1; u >= 0; u--) if (unitsMeta[u].isEdit) return u;
    return -1;
  })();
  const firstTestU = unitsMeta.findIndex((u) => u.isTest);
  const lastTestU = (() => {
    for (let u = unitsMeta.length - 1; u >= 0; u--) if (unitsMeta[u].isTest) return u;
    return -1;
  })();
  const firstErrU = unitsMeta.findIndex((u) => u.hasError);

  // Track first edit to each distinct repo file (excluding throwaway reproduce/debug scripts when real edits exist)
  const seenEditedFiles = new Set<string>();
  const keyEditUnits = new Set<number>();
  for (const u of unitsMeta) {
    if (!u.isEdit) continue;
    for (const f of u.touchedFiles) {
      if (!seenEditedFiles.has(f)) {
        seenEditedFiles.add(f);
        if (keyEditUnits.size < 4) keyEditUnits.add(u.unitIndex);
      }
    }
  }

  return unitsMeta.map((u) => {
    const isLast = u.unitIndex === unitsMeta.length - 1;
    const isNearEnd = u.unitIndex >= unitsMeta.length - 2;
    let structScore = 0.16;
    let roleTag = u.primary.roleTag;
    let headline = u.primary.headline;
    let behaviorSnippet = u.primary.behaviorSnippet;

    if (u.isStuckLoop) {
      structScore = 1.0;
      roleTag = `Loop ×${u.turns.length}`;
      headline = `Stuck loop: repeated ${u.primary.loopActionLabel} ${u.turns.length}× in a row`;
      const sameNote =
        u.sameOutputCount > 0 ? `Identical output returned on all ${u.turns.length} calls.` : "";
      behaviorSnippet = [sameNote, u.primary.behaviorSnippet].filter(Boolean).join(" ");
    } else if (u.isFlaggedUnit) {
      structScore = 0.96;
      roleTag = u.isFinish ? "Flagged · Submit" : u.hasError ? "Flagged · Error" : "Flagged";
    } else if (u.isPreLoopTrigger) {
      structScore = 0.92;
      roleTag = "Before loop";
    } else if (isLast || u.isFinish) {
      structScore = 0.92;
      roleTag = u.isFinish ? "Submit" : "Final turn";
    } else if (u.unitIndex === lastTestU) {
      structScore = 0.88;
      roleTag = u.hasError ? "Final test fail" : "Final test";
    } else if (u.unitIndex === firstEditU) {
      structScore = 0.86;
      roleTag = "First edit";
    } else if (u.unitIndex === lastEditU && lastEditU !== firstEditU) {
      structScore = 0.84;
      roleTag = "Last edit";
    } else if (keyEditUnits.has(u.unitIndex)) {
      structScore = 0.78;
      roleTag = "Edit";
    } else if (u.unitIndex === firstErrU) {
      structScore = 0.8;
      roleTag = "First error";
    } else if (u.unitIndex === firstTestU) {
      structScore = 0.74;
      roleTag = u.hasError ? "Initial test fail" : "Initial test";
    } else if (u.isEdit) {
      structScore = 0.6;
      roleTag = "Edit";
    } else if (u.isTest) {
      structScore = 0.56;
      roleTag = u.hasError ? "Test fail" : "Test";
    } else if (u.hasError) {
      structScore = 0.54;
      roleTag = "Error";
    } else if (u.unitIndex === 0) {
      structScore = 0.5;
      roleTag = "Start";
    }

    const queryRel = queryRelevanceForUnit(activeMode, {
      isStuckLoop: u.isStuckLoop,
      isPreLoopTrigger: u.isPreLoopTrigger,
      isEdit: u.isEdit,
      isTest: u.isTest,
      isFinish: u.isFinish,
      hasError: u.hasError,
      isTaskTracker: u.isTaskTracker,
      isNearEnd,
    });

    return {
      ...u,
      structScore,
      queryRel,
      roleTag,
      headline,
      behaviorSnippet,
    };
  });
}

// Causal graph over TraceUnits: temporal edges (w=1.0), shared file artifacts (w=0.35), shared error types (w=0.40)
function buildUnitCausalGraph(units: TraceUnit[]): CausalEdge[][] {
  const n = units.length;
  const adj: CausalEdge[][] = Array.from({ length: n }, () => []);
  const addBidirectional = (a: number, b: number, weight: number, reason: string) => {
    if (a === b) return;
    adj[a].push({ to: b, weight, reason });
    adj[b].push({ to: a, weight, reason });
  };

  for (let i = 0; i < n - 1; i++) {
    addBidirectional(i, i + 1, 1.0, "adjacent");
  }

  const lastByFile = new Map<string, number>();
  for (let i = 0; i < n; i++) {
    const u = units[i];
    if (!u.isEdit && !u.isTest && !u.hasError && !u.isFinish) continue;
    for (const f of u.touchedFiles) {
      const prev = lastByFile.get(f);
      if (prev !== undefined && Math.abs(i - prev) > 1) {
        addBidirectional(prev, i, 0.35, `shared file ${f}`);
      }
      lastByFile.set(f, i);
    }
  }

  const lastByErr = new Map<string, number>();
  for (let i = 0; i < n; i++) {
    const u = units[i];
    if (!u.hasError || !u.errorType) continue;
    const prev = lastByErr.get(u.errorType);
    if (prev !== undefined && Math.abs(i - prev) > 1) {
      addBidirectional(prev, i, 0.4, `same ${u.errorType}`);
    }
    lastByErr.set(u.errorType, i);
  }

  return adj;
}

function computeUnitDistances(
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

function buildBridgeInfo(hiddenUnits: TraceUnit[]) {
  const allTurns = hiddenUnits.flatMap((u) => u.turns);
  const edits = allTurns.filter((h) => h.isEdit).length;
  const tests = allTurns.filter((h) => h.isTest).length;
  const errors = allTurns.filter((h) => h.hasError).length;
  const reads = Math.max(0, allTurns.length - edits - tests);
  const files = Array.from(new Set(allTurns.flatMap((h) => h.touchedFiles))).slice(0, 3);
  const parts: string[] = [];
  if (reads > 0) parts.push(`${reads} read${reads === 1 ? "" : "s"}`);
  if (edits > 0) parts.push(`${edits} edit${edits === 1 ? "" : "s"}`);
  if (tests > 0) parts.push(`${tests} test${tests === 1 ? "" : "s"}`);
  const summary = parts.join(" · ") + (files.length ? ` (${files.join(", ")})` : "");
  return { count: allTurns.length, summary, errors };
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
  findingLabel = "",
  evidenceSnippet = "",
  activeQueryId = "all",
  jumpTargetStep,
  onJumpHandled,
}) => {
  const [zoom, setZoom] = useState<ZoomPreset>("overview");
  const [focusUnitIdx, setFocusUnitIdx] = useState<number>(0);
  const [manualReveals, setManualReveals] = useState<Set<number>>(new Set());
  const [expandedUserMsg, setExpandedUserMsg] = useState<boolean>(false);

  const effectiveMode = activeQueryId && activeQueryId !== "all" ? activeQueryId : findingLabel || "all";

  const turns = useMemo(
    () => analyzeTurns(trace.steps, evidenceSnippet),
    [trace.steps, evidenceSnippet]
  );

  const units = useMemo(
    () => buildTraceUnits(turns, flaggedStep, effectiveMode),
    [turns, flaggedStep, effectiveMode]
  );

  const causalAdj = useMemo(() => buildUnitCausalGraph(units), [units]);
  const userSummary = useMemo(
    () => extractUserSummary(trace.problem_statement),
    [trace.problem_statement]
  );

  const loopStepNums = useMemo(() => {
    const s = new Set<number>();
    for (const u of units) {
      if (u.isStuckLoop) {
        for (const t of u.turns) s.add(t.step.step_number);
      }
    }
    return s;
  }, [units]);

  // Pick the best initial focal unit: stuck loop first when relevant, else flagged step, else final unit
  const defaultFocusUnitIdx = useMemo(() => {
    if (units.length === 0) return 0;
    const stuckUnits = units.filter((u) => u.isStuckLoop);
    if (stuckUnits.length > 0 && (findingLabel === "stuck_in_loop" || activeQueryId === "stuck_in_loop")) {
      const biggest = stuckUnits.reduce((best, cur) =>
        cur.turns.length >= best.turns.length ? cur : best
      );
      return biggest.unitIndex;
    }
    const flaggedU = units.findIndex((u) => u.isFlaggedUnit);
    if (flaggedU >= 0) return flaggedU;
    if (stuckUnits.length > 0) return stuckUnits[stuckUnits.length - 1].unitIndex;
    return units.length - 1;
  }, [units, findingLabel, activeQueryId]);

  useEffect(() => {
    setManualReveals(new Set());
    setExpandedUserMsg(false);
    setFocusUnitIdx(defaultFocusUnitIdx);
  }, [trace.trajectory_id, defaultFocusUnitIdx]);

  const jumpToStepNumber = (stepNumber: number) => {
    const uIdx = units.findIndex((u) => u.turns.some((t) => t.step.step_number === stepNumber));
    if (uIdx >= 0) {
      setFocusUnitIdx(uIdx);
      setManualReveals((prev) => new Set(prev).add(uIdx));
      requestAnimationFrame(() => {
        const anchorStep = units[uIdx].primary.step.step_number;
        const el = document.querySelector(`[data-step="${anchorStep}"]`);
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

  // Multi-focal set F = { clicked focus, flagged anchor, every stuck loop }
  const { dist, linkReason } = useMemo(() => {
    const foci = [focusUnitIdx];
    const flaggedU = units.findIndex((u) => u.isFlaggedUnit);
    if (flaggedU >= 0 && flaggedU !== focusUnitIdx) foci.push(flaggedU);
    return computeUnitDistances(units.length, causalAdj, foci);
  }, [units, causalAdj, focusUnitIdx]);

  // Storyline-preserving causal-graph DOI over TraceUnits
  const { blocks, linkedStepNums, visibleCardCount, stuckLoopCount } = useMemo(() => {
    const selected = new Set<number>();

    for (const u of units) {
      const isFocus = u.unitIndex === focusUnitIdx;
      const isManual = manualReveals.has(u.unitIndex);
      const isDirectCausalNeighbor =
        u.unitIndex !== focusUnitIdx &&
        (causalAdj[focusUnitIdx] ?? []).some((e) => e.to === u.unitIndex && e.reason !== "adjacent");

      // Score combines structural storyline importance + query relevance - graph distance penalty
      const doi = 0.72 * u.structScore + 0.28 * u.queryRel - 0.14 * Math.min(dist[u.unitIndex], 5);

      const keepOverview =
        u.isStuckLoop ||
        u.isPreLoopTrigger ||
        u.isFlaggedUnit ||
        u.structScore >= 0.74 ||
        isDirectCausalNeighbor ||
        doi >= 0.56;

      const keepBalanced = keepOverview || u.isEdit || u.isTest || u.hasError || doi >= 0.34;

      if (isFocus || isManual || zoom === "full" || (zoom === "balanced" ? keepBalanced : keepOverview)) {
        selected.add(u.unitIndex);
      }
    }

    // Causal closure: if a failing test, submission, or loop is visible, keep the most recent edit to any shared file
    for (const idx of Array.from(selected)) {
      const u = units[idx];
      if ((u.isTest && u.hasError) || u.isFinish) {
        for (const f of u.touchedFiles) {
          for (let j = idx - 1; j >= 0; j--) {
            if (units[j].isEdit && units[j].touchedFiles.includes(f)) {
              selected.add(j);
              break;
            }
          }
        }
      }
    }

    // Highlight turns causally linked to the user's clicked focus via artifact/error edges
    const linked = new Set<number>();
    for (const edge of causalAdj[focusUnitIdx] ?? []) {
      if (edge.reason !== "adjacent") {
        for (const t of units[edge.to].turns) {
          linked.add(t.step.step_number);
        }
      }
    }

    type Block =
      | {
          kind: "unit";
          unit: TraceUnit;
          isFocus: boolean;
          causalLabel: string | null;
        }
      | { kind: "gap"; id: string; hidden: TraceUnit[] };

    const out: Block[] = [];
    let gapBuf: TraceUnit[] = [];

    const flushGap = () => {
      if (gapBuf.length === 0) return;
      out.push({
        kind: "gap",
        id: `${gapBuf[0].primary.step.step_number}-${gapBuf[gapBuf.length - 1].turns[gapBuf[gapBuf.length - 1].turns.length - 1].step.step_number}`,
        hidden: gapBuf,
      });
      gapBuf = [];
    };

    for (let idx = 0; idx < units.length; idx++) {
      if (selected.has(idx)) {
        flushGap();
        const u = units[idx];
        const directEdge = (causalAdj[focusUnitIdx] ?? []).find(
          (e) => e.to === idx && e.reason !== "adjacent"
        );
        const causalLabel =
          idx !== focusUnitIdx
            ? directEdge?.reason ?? (dist[idx] < 1.0 && Math.abs(idx - focusUnitIdx) > 1 ? linkReason[idx] : null)
            : null;
        out.push({
          kind: "unit",
          unit: u,
          isFocus: idx === focusUnitIdx,
          causalLabel,
        });
      } else {
        gapBuf.push(units[idx]);
      }
    }
    flushGap();

    return {
      blocks: out,
      linkedStepNums: linked,
      visibleCardCount: out.filter((b) => b.kind === "unit").length,
      stuckLoopCount: units.filter((u) => u.isStuckLoop).length,
    };
  }, [units, causalAdj, dist, linkReason, focusUnitIdx, zoom, manualReveals]);

  const focusedStepNum = units[focusUnitIdx]?.primary.step.step_number ?? 1;

  const revealUnits = (list: TraceUnit[]) => {
    setManualReveals((prev) => {
      const next = new Set(prev);
      for (const u of list) next.add(u.unitIndex);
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
              Balanced
            </button>
            <button
              className={`tab-btn ${zoom === "full" ? "active" : ""}`}
              onClick={() => setZoom("full")}
            >
              All ({turns.length})
            </button>
          </div>
          {stuckLoopCount > 0 && (
            <span className="badge danger" data-testid="loop-summary-pill">
              {stuckLoopCount} stuck loop{stuckLoopCount === 1 ? "" : "s"} detected
            </span>
          )}
        </div>
        <span style={{ fontSize: 11.5, color: "var(--muted)" }}>
          Showing <strong>{visibleCardCount}</strong> key moments of {turns.length} turns · focus #{focusedStepNum}
        </span>
      </div>

      {/* Interactive Timeline with Focus, Loops, Errors, and Causal Links */}
      <StageTimelineRibbon
        steps={trace.steps}
        activeStep={focusedStepNum}
        linkedSteps={linkedStepNums}
        loopSteps={loopStepNums}
        onJumpStep={jumpToStepNumber}
      />

      {/* Conversation Stream: Prominent USER Message #0 followed by Episode-First Fisheye AGENT cards */}
      <div className="trace-stream">
        <div
          className="user-message-card"
          data-testid="user-message-card"
          onClick={() => setExpandedUserMsg((v) => !v)}
        >
          <div className="fisheye-card-head">
            <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flex: 1 }}>
              <span className="speaker-pill user-pill">USER</span>
              <span className="turn-headline">{userSummary.headline}</span>
            </div>
            <button
              className="btn-sm"
              onClick={(e) => {
                e.stopPropagation();
                setExpandedUserMsg((v) => !v);
              }}
            >
              {expandedUserMsg ? "Collapse prompt" : "Read full prompt"}
            </button>
          </div>
          <div className="fisheye-snippet" style={{ marginTop: 6 }}>
            {expandedUserMsg ? (
              <div className="user-prompt-full">{userSummary.full}</div>
            ) : (
              userSummary.preview
            )}
          </div>
        </div>

        {blocks.map((block) => {
          if (block.kind === "gap") {
            const info = buildBridgeInfo(block.hidden);
            const midUnit = block.hidden[Math.floor(block.hidden.length / 2)];
            const keyUnits = block.hidden.filter((h) => h.isEdit || h.isTest || h.hasError);
            return (
              <div key={block.id} className="trace-gap-bridge" data-testid="fisheye-gap-bridge">
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", minWidth: 0 }}>
                  <strong style={{ color: "var(--text)", fontSize: 12 }}>
                    {info.count} agent turn{info.count === 1 ? "" : "s"}
                  </strong>
                  <span className="trace-gap-summary">{info.summary}</span>
                  {info.errors > 0 && (
                    <span className="badge danger">{info.errors} error{info.errors === 1 ? "" : "s"}</span>
                  )}
                </div>
                <div style={{ display: "flex", gap: 6, flexShrink: 0, flexWrap: "wrap" }}>
                  {keyUnits.length > 0 && keyUnits.length < block.hidden.length && (
                    <button className="btn-sm" onClick={() => revealUnits(keyUnits)}>
                      +{keyUnits.length} key
                    </button>
                  )}
                  <button className="btn-sm" onClick={() => setFocusUnitIdx(midUnit.unitIndex)}>
                    Focus middle
                  </button>
                  <button className="btn-sm" onClick={() => revealUnits(block.hidden)}>
                    Show all {info.count}
                  </button>
                </div>
              </div>
            );
          }

          const { unit, isFocus, causalLabel } = block;
          return (
            <AgentUnitCard
              key={unit.primary.step.step_id}
              unit={unit}
              isFocus={isFocus}
              causalLabel={causalLabel}
              onFocus={() => setFocusUnitIdx(unit.unitIndex)}
            />
          );
        })}
      </div>
    </div>
  );
};

const AgentUnitCard: React.FC<{
  unit: TraceUnit;
  isFocus: boolean;
  causalLabel: string | null;
  onFocus: () => void;
}> = ({ unit, isFocus, causalLabel, onFocus }) => {
  const [showRawCode, setShowRawCode] = useState(false);
  const [showFullProse, setShowFullProse] = useState(false);
  const [expandLoopTurns, setExpandLoopTurns] = useState(false);

  const { primary, turns, roleTag, headline, behaviorSnippet, hasError, isStuckLoop } = unit;
  const firstNum = turns[0].step.step_number;
  const lastNum = turns[turns.length - 1].step.step_number;
  const isRange = turns.length > 1;
  const totalTok = turns.reduce((acc, t) => acc + t.step.tokens, 0);

  useEffect(() => {
    if (!isFocus) {
      setShowRawCode(false);
      setShowFullProse(false);
    }
  }, [isFocus]);

  const roleTone =
    isStuckLoop || hasError || roleTag.includes("Error") || roleTag.includes("fail")
      ? "danger"
      : roleTag.includes("Submit")
        ? "ok"
        : "";

  return (
    <div
      data-testid={isStuckLoop ? "stuck-loop-card" : "fisheye-card"}
      data-step={primary.step.step_number}
      data-focused={isFocus ? "true" : "false"}
      className={`fisheye-card ${isFocus ? "is-focus" : causalLabel ? "is-linked" : ""} ${
        isStuckLoop || hasError ? "has-error" : ""
      }`}
      onClick={() => {
        if (!isFocus) onFocus();
      }}
    >
      <div className="fisheye-card-head">
        <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flex: 1 }}>
          <span className={`speaker-pill ${isFocus ? "focus-pill" : ""}`}>
            {isRange ? `AGENT #${firstNum}–#${lastNum}` : `AGENT #${firstNum}`}
          </span>
          <span className={`badge ${roleTone}`}>{roleTag}</span>
          {!isStuckLoop && isRange && (
            <span className="badge">×{turns.length}</span>
          )}
          {causalLabel && (
            <span className="badge info" data-testid="causal-link-badge">
              Linked: {causalLabel}
            </span>
          )}
          <span className="turn-headline">{headline}</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
          {isRange && (
            <button
              className="btn-sm"
              data-testid="expand-loop-turns-btn"
              onClick={(e) => {
                e.stopPropagation();
                setExpandLoopTurns((v) => !v);
              }}
            >
              {expandLoopTurns
                ? `Hide ${turns.length} turns`
                : `Show all ${turns.length} ${isStuckLoop ? "loop " : ""}turns`}
            </button>
          )}
          {!isFocus && <span style={{ fontSize: 11, color: "var(--muted)" }}>Focus</span>}
        </div>
      </div>

      {behaviorSnippet && (
        <div className="fisheye-snippet">
          {showFullProse
            ? stripCodeAndNoise(primary.step.content || primary.step.thinking)
            : behaviorSnippet}
        </div>
      )}

      {expandLoopTurns && isRange && (
        <div
          style={{
            marginTop: 8,
            paddingTop: 8,
            borderTop: "1px solid var(--border-subtle)",
            display: "flex",
            flexDirection: "column",
            gap: 6,
          }}
          onClick={(e) => e.stopPropagation()}
        >
          {turns.map((t) => (
            <div
              key={t.step.step_id}
              style={{
                display: "flex",
                justifyContent: "space-between",
                gap: 8,
                fontSize: 12,
                padding: "4px 8px",
                background: "var(--surface-2)",
                borderRadius: 4,
              }}
            >
              <span style={{ color: "var(--text)" }}>
                <strong>#{t.step.step_number}</strong> · {t.headline}
              </span>
              <span style={{ color: "var(--muted)", fontFamily: "var(--mono)", fontSize: 11 }}>
                {t.step.tokens} tok
              </span>
            </div>
          ))}
        </div>
      )}

      {isFocus && (
        <div className="fisheye-focus-footer" onClick={(e) => e.stopPropagation()}>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            {(primary.step.content.length > 170 || primary.step.thinking.length > 100) && (
              <button className="btn-sm" onClick={() => setShowFullProse((v) => !v)}>
                {showFullProse ? "Show 2-line preview" : "Read full reasoning"}
              </button>
            )}
            {primary.hasCodeOrRaw && (
              <button
                className="btn-sm"
                data-testid="toggle-raw-code-btn"
                onClick={() => setShowRawCode((v) => !v)}
              >
                {showRawCode ? "Hide code & raw output ▲" : "Inspect code / raw output ▼"}
              </button>
            )}
            <span className="meta-pill">{totalTok} tok</span>
          </div>

          {showRawCode && (
            <div style={{ marginTop: 10 }} data-testid="raw-code-panel">
              {primary.step.tool_calls.map((call) => (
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
