import React, { useEffect, useMemo, useState } from "react";
import type { StepItem, TrajectoryRecord } from "../types";
import { StageTimelineRibbon } from "./StageTimelineRibbon";

export type ZoomPreset = "overview" | "balanced" | "full";
type ActionPolarity = "inspect" | "mutate" | "verify" | "plan" | "respond";

interface ParsedStep {
  step: StepItem;
  index: number;
  polarity: ActionPolarity;
  intentText: string;
  isSilent: boolean;
  isFillerIntent: boolean;
  isPivotIntent: boolean;
  actionHeadline: string;
  outcomeNote: string;
  hasError: boolean;
  isEdit: boolean;
  isScratchEdit: boolean;
  isTest: boolean;
  isFinish: boolean;
  hasCodeOrRaw: boolean;
  touchedFiles: string[];
  repoFiles: string[];
  loopKey: string;
  loopActionLabel: string;
  errorType: string;
  outputFingerprint: string;
}

interface ChildActionUnit {
  childIndex: number;
  steps: ParsedStep[];
  primary: ParsedStep;
  isStuckLoop: boolean;
  hasError: boolean;
  isFlagged: boolean;
  sameOutputCount: number;
  headline: string;
  note: string;
}

interface GoalNode {
  goalIndex: number;
  polarity: ActionPolarity;
  polarityLabel: string;
  title: string;
  intentSummary: string;
  steps: ParsedStep[];
  children: ChildActionUnit[];
  startStepNum: number;
  endStepNum: number;
  hasStuckLoop: boolean;
  maxLoopCount: number;
  errorCount: number;
  editCount: number;
  testCount: number;
  readCount: number;
  isFinishGoal: boolean;
  isFlaggedGoal: boolean;
  repoFiles: string[];
  allFiles: string[];
  totalTokens: number;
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

function isScratchFile(path: string): boolean {
  const base = path.split("/").pop()?.toLowerCase() ?? "";
  return (
    !path.includes("/") &&
    /^(reproduce|debug|verify|understand|simple_|final_|exact_|comprehensive_|test_.*disambig|test_path|test_sentinel|test_pyarrow)/.test(
      base
    )
  );
}

function stripWorkspaceCd(cmd: string): string {
  return cmd.replace(/^cd\s+\/workspace\/[^\s;&|]+\s*&&\s*/i, "").trim();
}

function stripCodeAndNoise(text: string): string {
  return text
    .replace(/<uploaded_files>[\s\S]*?<\/uploaded_files>/gi, "")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/^\s*#{1,4}\s*(?:Phase\s+\d+\.?|\d+\.\d+(?:-\d+\.\d+)?\s*)?/gm, "")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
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

function firstSentence(text: string, maxChars = 115): string {
  const clean = stripCodeAndNoise(text);
  if (!clean) return "";
  const m = clean.match(/^(.{18,}?[.!?])(?:\s|$)/);
  const candidate = m ? m[1] : clean;
  return candidate.length <= maxChars ? candidate : candidate.slice(0, maxChars - 1).trimEnd() + "…";
}

function isContinuationFiller(intent: string): boolean {
  if (!intent) return true;
  if (intent.length < 75 && /^(let me |let's |now let me |now,? let's |let me also |let's continue |let's check |let me check |let me look |let me see |let me find )/i.test(intent)) {
    return true;
  }
  return false;
}

function isStrongPivot(intent: string): boolean {
  if (!intent || intent.length < 35) return false;
  return /\b(found the issue|found it|i see (?:several|the) issue|still (?:having|the same) error|wait,|aha!|getting overly complex|step back|not right|however,|instead|problem fixed|requirements verification|final summary|final review)\b/i.test(
    intent
  );
}

function parseSteps(steps: StepItem[]): ParsedStep[] {
  return steps.map((step, index) => {
    const rawIntent = (step.content || step.thinking || "").trim();
    const intentText = stripCodeAndNoise(rawIntent);
    const isSilent = intentText.length < 4;
    const hasError = step.tool_calls.some((c) => c.is_error || (c.exit_code ?? 0) !== 0);

    let polarity: ActionPolarity = "plan";
    let isEdit = false;
    let isScratchEdit = false;
    let isTest = false;
    let isFinish = false;
    let actionHeadline = "";
    let outcomeNote = "";
    let errorType = "";
    let loopKey = `msg:${step.stage_hint}:${index}`;
    let loopActionLabel = "action";
    const fileSet = new Set<string>();
    const repoFileSet = new Set<string>();
    const outputs: string[] = [];

    for (const call of step.tool_calls) {
      const f = shortPath(call.target_path);
      if (f) {
        fileSet.add(f);
        if (!isScratchFile(f)) repoFileSet.add(f);
      }
      for (const extraF of extractFilesFromText(call.command || "")) {
        fileSet.add(extraF);
        if (!isScratchFile(extraF)) repoFileSet.add(extraF);
      }
      if (call.output) outputs.push(call.output.trim().slice(0, 140));
      if (call.is_error && call.output && !errorType) {
        errorType = extractErrorType(call.output);
      }

      const rawCmd = (call.command || "").trim();
      const cmd = stripWorkspaceCd(rawCmd);

      if (call.tool_name === "finish") {
        isFinish = true;
        polarity = "respond";
        actionHeadline = "Submitted final patch";
        outcomeNote = rawCmd.replace(/^finish:\s*/i, "").slice(0, 160);
        loopKey = "finish";
        loopActionLabel = "finish()";
      } else if (call.tool_name === "task_tracker") {
        polarity = "plan";
        const isView = /"command"\s*:\s*"view"/.test(rawCmd);
        const isPlan = /"command"\s*:\s*"plan"/.test(rawCmd);
        if (isView) {
          actionHeadline = 'Called task_tracker("view")';
          loopKey = "task_tracker:view";
          loopActionLabel = 'task_tracker("view")';
        } else if (isPlan) {
          actionHeadline = 'Updated task_tracker("plan")';
          loopKey = "task_tracker:plan";
          loopActionLabel = 'task_tracker("plan")';
        } else {
          actionHeadline = "Called task_tracker";
          loopKey = `task_tracker:${rawCmd.slice(0, 40)}`;
          loopActionLabel = "task_tracker()";
        }
      } else if (call.tool_name === "str_replace_editor") {
        if (rawCmd.startsWith("str_replace")) {
          isEdit = true;
          isScratchEdit = Boolean(f && isScratchFile(f));
          polarity = isScratchEdit ? "verify" : "mutate";
          const delta = summarizeCodeDiff(rawCmd);
          actionHeadline = `Edited ${f || "file"}${delta ? ` (${delta})` : ""}`;
          loopKey = `edit:${f}:${hasError ? errorType : "ok"}`;
          loopActionLabel = `edit ${f || "file"}`;
        } else if (rawCmd.startsWith("create")) {
          isEdit = true;
          isScratchEdit = Boolean(f && isScratchFile(f));
          polarity = isScratchEdit ? "verify" : "mutate";
          actionHeadline = `Created ${f || "file"}`;
          loopKey = `create:${f}`;
          loopActionLabel = `create ${f || "file"}`;
        } else {
          polarity = "inspect";
          actionHeadline = actionHeadline || `Read ${f || "directory"}`;
          const rangeMatch = rawCmd.match(/lines\s*\[[^\]]+\]/i);
          const rangeKey = rangeMatch ? rangeMatch[0] : "full";
          loopKey = hasError ? `view_err:${f}:${errorType || "err"}` : `view:${f}:${rangeKey}`;
          loopActionLabel = `read ${f || "file"}${rangeMatch ? ` ${rangeMatch[0]}` : ""}`;
        }
      } else if (call.tool_name === "execute_bash") {
        const firstLine = cmd.split("\n")[0];
        const low = firstLine.toLowerCase();
        if (/pytest|unittest|nosetests|python -m test|tox|cargo test/.test(low)) {
          isTest = true;
          polarity = "verify";
          outcomeNote = summarizeTestResult(call.output || "", Boolean(call.is_error));
          actionHeadline = `Ran tests — ${call.is_error ? "FAILED" : "PASSED"}`;
          const normCmd = cmd.replace(/\s+/g, " ").slice(0, 96);
          loopKey = `test:${normCmd}:${call.is_error ? errorType || "fail" : "pass"}`;
          loopActionLabel = firstLine.slice(0, 56);
        } else if (/^(?:grep|rg|find|ls|pwd|cat|head|tail|git\s+(?:log|show|status|diff))\b/.test(low)) {
          polarity = "inspect";
          const shortCmd = firstLine.slice(0, 56) + (firstLine.length > 56 ? "…" : "");
          actionHeadline = actionHeadline || `Searched: ${shortCmd}`;
          const normCmd = cmd.replace(/\s+/g, " ").slice(0, 96);
          loopKey = `bash:${normCmd}:${call.is_error ? errorType || "err" : "ok"}`;
          loopActionLabel = shortCmd;
          if (call.is_error && call.output) outcomeNote = summarizeTestResult(call.output, true);
        } else if (/^python3?\s+/.test(low)) {
          polarity = "verify";
          const shortCmd = firstLine.slice(0, 56) + (firstLine.length > 56 ? "…" : "");
          actionHeadline = `Ran ${shortCmd}`;
          const normCmd = cmd.replace(/\s+/g, " ").slice(0, 96);
          loopKey = `py:${normCmd}:${call.is_error ? errorType || "err" : "ok"}`;
          loopActionLabel = shortCmd;
          if (call.is_error && call.output) outcomeNote = summarizeTestResult(call.output, true);
        } else {
          polarity = "mutate";
          const shortCmd = firstLine.slice(0, 56) + (firstLine.length > 56 ? "…" : "");
          actionHeadline = actionHeadline || `Ran shell: ${shortCmd}`;
          const normCmd = cmd.replace(/\s+/g, " ").slice(0, 96);
          loopKey = `bash:${normCmd}:${call.is_error ? errorType || "err" : "ok"}`;
          loopActionLabel = shortCmd;
          if (call.is_error && call.output) outcomeNote = summarizeTestResult(call.output, true);
        }
      } else {
        // Domain-agnostic fallback for any non-coding agent (APIs, web, terminal, DB tools)
        const name = call.tool_name.toLowerCase();
        if (/get|list|search|find|read|check|verify|lookup|fetch|view/.test(name)) {
          polarity = "inspect";
        } else if (/create|update|write|delete|patch|post|put|submit|book|cancel|refund/.test(name)) {
          polarity = "mutate";
        } else {
          polarity = "verify";
        }
        actionHeadline = `${call.tool_name}(${cmd.slice(0, 48)})`;
        loopKey = `${name}:${cmd.replace(/\s+/g, " ").slice(0, 72)}:${hasError ? "err" : "ok"}`;
        loopActionLabel = `${call.tool_name}()`;
      }
    }

    if (!actionHeadline) {
      actionHeadline = firstSentence(intentText, 85) || "Agent reasoning";
    }

    const hasCodeOrRaw = step.tool_calls.some((c) => Boolean(c.command || c.output));

    return {
      step,
      index,
      polarity,
      intentText,
      isSilent,
      isFillerIntent: isContinuationFiller(intentText),
      isPivotIntent: isStrongPivot(intentText),
      actionHeadline,
      outcomeNote,
      hasError,
      isEdit,
      isScratchEdit,
      isTest,
      isFinish,
      hasCodeOrRaw,
      touchedFiles: Array.from(fileSet),
      repoFiles: Array.from(repoFileSet),
      loopKey,
      loopActionLabel,
      errorType,
      outputFingerprint: outputs.join("|"),
    };
  });
}

function polarityToLabel(p: ActionPolarity, hasLoop: boolean, hasEdit: boolean): string {
  if (hasLoop) return "Stuck loop";
  if (p === "respond") return "Submit";
  if (p === "mutate" || hasEdit) return "Edit & fix";
  if (p === "verify") return "Test & verify";
  if (p === "inspect") return "Explore";
  return "Plan";
}

function buildChildUnits(steps: ParsedStep[], flaggedStep?: number | null): ChildActionUnit[] {
  const groups: ParsedStep[][] = [];
  let i = 0;
  while (i < steps.length) {
    const start = steps[i];
    let j = i + 1;
    const mergeable = !start.isFinish && (!start.isEdit || start.hasError);
    while (mergeable && j < steps.length && steps[j].loopKey === start.loopKey) {
      j++;
    }
    groups.push(steps.slice(i, j));
    i = j;
  }

  return groups.map((grp, childIndex) => {
    const primary = grp[0];
    const isStuckLoop = grp.length >= 3;
    const hasError = grp.some((s) => s.hasError);
    const isFlagged = flaggedStep != null && grp.some((s) => s.step.step_number === flaggedStep);
    const sameOutputCount =
      grp.length > 1 && grp.every((s) => s.outputFingerprint && s.outputFingerprint === grp[0].outputFingerprint)
        ? grp.length
        : 0;

    const headline = isStuckLoop
      ? `Repeated ${primary.loopActionLabel} ${grp.length}× in a row`
      : primary.actionHeadline;

    const noteParts: string[] = [];
    if (isStuckLoop && sameOutputCount > 0) {
      noteParts.push(`Identical output returned on all ${grp.length} calls.`);
    }
    if (primary.outcomeNote) noteParts.push(primary.outcomeNote);
    else if (primary.intentText && primary.intentText !== primary.actionHeadline) {
      noteParts.push(firstSentence(primary.intentText, 130));
    }

    return {
      childIndex,
      steps: grp,
      primary,
      isStuckLoop,
      hasError,
      isFlagged,
      sameOutputCount,
      headline,
      note: noteParts.join(" "),
    };
  });
}

// Universal Depth-2 Goal Segmentation: groups turns by agent intent + coarse polarity (Explore -> Mutate -> Verify -> Submit)
function buildUniversalGoalTree(steps: ParsedStep[], flaggedStep?: number | null): GoalNode[] {
  if (steps.length === 0) return [];

  const buckets: { polarity: ActionPolarity; steps: ParsedStep[] }[] = [];
  let current: { polarity: ActionPolarity; steps: ParsedStep[] } | null = null;

  for (let i = 0; i < steps.length; i++) {
    const s = steps[i];
    if (!current) {
      current = { polarity: s.polarity, steps: [s] };
      continue;
    }

    const prev = current.steps[current.steps.length - 1];
    const curLen = current.steps.length;

    // 1. Silent tool calls ALWAYS belong to the parent Goal whose intent triggered them
    if (s.isSilent) {
      current.steps.push(s);
      if (s.isEdit && !s.isScratchEdit) current.polarity = "mutate";
      continue;
    }

    // 2. Final submission opens its own crisp closing Goal
    if (s.isFinish) {
      buckets.push(current);
      current = { polarity: "respond", steps: [s] };
      continue;
    }

    // 3. Consecutive identical calls (stuck loop in progress) stay inside the parent Goal
    if (s.loopKey === prev.loopKey) {
      current.steps.push(s);
      continue;
    }

    // 4. Switching between Explore (inspect), Code Edit (mutate), and Verification (verify) starts a new Goal
    const realPolarityShift =
      (current.polarity === "inspect" && s.polarity === "mutate") ||
      (current.polarity === "mutate" && s.polarity === "verify" && curLen >= 2) ||
      (current.polarity === "verify" && s.polarity === "mutate") ||
      (current.polarity === "inspect" && s.polarity === "verify" && curLen >= 3) ||
      (current.polarity === "verify" && s.polarity === "inspect" && curLen >= 3) ||
      (current.polarity !== "plan" && s.polarity === "plan" && s.step.tool_calls.some((c) => c.tool_name === "task_tracker"));

    // 5. Substantive reasoning pivot after >= 3 steps in the current Goal starts a new Goal
    const substantivePivot = s.isPivotIntent && !s.isFillerIntent && curLen >= 3;

    if (realPolarityShift || substantivePivot) {
      buckets.push(current);
      current = { polarity: s.polarity, steps: [s] };
    } else {
      current.steps.push(s);
      if (current.polarity === "plan" && s.polarity !== "plan") {
        current.polarity = s.polarity;
      }
    }
  }
  if (current) buckets.push(current);

  // Merge tiny 1-step preamble/plan buckets into their following Goal so we don't produce noisy 1-turn slivers
  const merged: { polarity: ActionPolarity; steps: ParsedStep[] }[] = [];
  for (let b = 0; b < buckets.length; b++) {
    const cur = buckets[b];
    const next = buckets[b + 1];
    if (
      cur.steps.length === 1 &&
      cur.steps[0].step.tool_calls.length === 0 &&
      !cur.steps[0].isFinish &&
      next &&
      !next.steps[0].isFinish
    ) {
      next.steps = [...cur.steps, ...next.steps];
      continue;
    }
    merged.push(cur);
  }

  return merged.map((b, goalIndex) => {
    const children = buildChildUnits(b.steps, flaggedStep);
    const hasStuckLoop = children.some((c) => c.isStuckLoop);
    const maxLoopCount = children.reduce((m, c) => (c.isStuckLoop ? Math.max(m, c.steps.length) : m), 0);
    const errorCount = b.steps.filter((s) => s.hasError).length;
    const editCount = b.steps.filter((s) => s.isEdit && !s.isScratchEdit).length;
    const testCount = b.steps.filter((s) => s.isTest).length;
    const readCount = b.steps.filter((s) => s.polarity === "inspect").length;
    const isFinishGoal = b.steps.some((s) => s.isFinish);
    const isFlaggedGoal = flaggedStep != null && b.steps.some((s) => s.step.step_number === flaggedStep);
    const repoFiles = Array.from(new Set(b.steps.flatMap((s) => s.repoFiles)));
    const allFiles = Array.from(new Set(b.steps.flatMap((s) => s.touchedFiles)));
    const totalTokens = b.steps.reduce((acc, s) => acc + s.step.tokens, 0);

    // Choose the most informative human-readable Goal title from the agent's own intent messages
    const intentCandidates = b.steps.filter((s) => !s.isSilent && s.intentText.length >= 16);
    const pivotMsg = intentCandidates.find((s) => s.isPivotIntent) ?? intentCandidates.find((s) => !s.isFillerIntent) ?? intentCandidates[0];
    let title = pivotMsg ? firstSentence(pivotMsg.intentText, 110) : "";
    if (!title) {
      const loopChild = children.find((c) => c.isStuckLoop);
      if (loopChild) title = loopChild.headline;
      else if (editCount > 0) title = `Edited ${repoFiles.slice(0, 2).join(", ") || "code"}`;
      else if (testCount > 0) title = `Ran verification tests (${testCount}×)`;
      else title = b.steps[0].actionHeadline;
    }

    // Build a concise 1–2 line intent arc (opening intent -> closing reaction if distinct)
    const lastIntentStep = [...intentCandidates].reverse().find((s) => s !== pivotMsg && s.intentText.length >= 20);
    const openingPart = pivotMsg ? firstSentence(pivotMsg.intentText, 160) : "";
    const closingPart = lastIntentStep ? firstSentence(lastIntentStep.intentText, 120) : "";
    const intentSummary =
      closingPart && closingPart !== openingPart
        ? `${openingPart} → ${closingPart}`
        : openingPart || children.map((c) => c.headline).slice(0, 2).join(" · ");

    return {
      goalIndex,
      polarity: b.polarity,
      polarityLabel: polarityToLabel(b.polarity, hasStuckLoop, editCount > 0),
      title,
      intentSummary,
      steps: b.steps,
      children,
      startStepNum: b.steps[0].step.step_number,
      endStepNum: b.steps[b.steps.length - 1].step.step_number,
      hasStuckLoop,
      maxLoopCount,
      errorCount,
      editCount,
      testCount,
      readCount,
      isFinishGoal,
      isFlaggedGoal,
      repoFiles,
      allFiles,
      totalTokens,
    };
  });
}

// Furnas (1986) Tree DOI: DOI_tree(x | y) = -d_tree(x, y) - d_tree(x, root)
// Root (depth 0) -> UserTurn (depth 1) -> GoalNode (depth 2) -> ChildActionUnit (depth 3)
function furnasGoalChildDoi(goalIdx: number, focusGoalIdx: number): number {
  // Focused goal's children have d(child, focusChild) <= 2 and depth 3 -> DOI in {-3, -5}
  // Sibling goal's children go up to UserTurn (depth 1) and back down -> d = 4, depth = 3 -> DOI = -7
  return goalIdx === focusGoalIdx ? -3 : -7;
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
  activeQueryId = "all",
  jumpTargetStep,
  onJumpHandled,
}) => {
  const [zoom, setZoom] = useState<ZoomPreset>("overview");
  const [focusGoalIdx, setFocusGoalIdx] = useState<number>(0);
  const [focusChildIdx, setFocusChildIdx] = useState<number>(0);
  const [expandedUserMsg, setExpandedUserMsg] = useState<boolean>(false);

  const parsedSteps = useMemo(() => parseSteps(trace.steps), [trace.steps]);
  const goals = useMemo(
    () => buildUniversalGoalTree(parsedSteps, flaggedStep),
    [parsedSteps, flaggedStep]
  );
  const userSummary = useMemo(
    () => extractUserSummary(trace.problem_statement),
    [trace.problem_statement]
  );

  const loopStepNums = useMemo(() => {
    const s = new Set<number>();
    for (const g of goals) {
      for (const c of g.children) {
        if (c.isStuckLoop) {
          for (const st of c.steps) s.add(st.step.step_number);
        }
      }
    }
    return s;
  }, [goals]);

  const stuckLoopCount = useMemo(
    () => goals.reduce((acc, g) => acc + g.children.filter((c) => c.isStuckLoop).length, 0),
    [goals]
  );

  // Pick initial focus (Goal, Child): stuck loop first when relevant, else flagged Goal, else final Goal
  const defaultFocus = useMemo(() => {
    if (goals.length === 0) return { goalIdx: 0, childIdx: 0 };
    const loopGoals = goals.filter((g) => g.hasStuckLoop);
    if (loopGoals.length > 0 && (findingLabel === "stuck_in_loop" || activeQueryId === "stuck_in_loop")) {
      const targetG = loopGoals[loopGoals.length - 1];
      const targetC = targetG.children.find((c) => c.isStuckLoop)?.childIndex ?? 0;
      return { goalIdx: targetG.goalIndex, childIdx: targetC };
    }
    const flaggedG = goals.find((g) => g.isFlaggedGoal);
    if (flaggedG) {
      const targetC = flaggedG.children.find((c) => c.isFlagged)?.childIndex ?? 0;
      return { goalIdx: flaggedG.goalIndex, childIdx: targetC };
    }
    if (loopGoals.length > 0) {
      const targetG = loopGoals[loopGoals.length - 1];
      const targetC = targetG.children.find((c) => c.isStuckLoop)?.childIndex ?? 0;
      return { goalIdx: targetG.goalIndex, childIdx: targetC };
    }
    const lastG = goals[goals.length - 1];
    return { goalIdx: lastG.goalIndex, childIdx: Math.max(0, lastG.children.length - 1) };
  }, [goals, findingLabel, activeQueryId]);

  useEffect(() => {
    setExpandedUserMsg(false);
    setFocusGoalIdx(defaultFocus.goalIdx);
    setFocusChildIdx(defaultFocus.childIdx);
  }, [trace.trajectory_id, defaultFocus]);

  const jumpToStepNumber = (stepNumber: number) => {
    for (const g of goals) {
      for (const c of g.children) {
        if (c.steps.some((st) => st.step.step_number === stepNumber)) {
          setFocusGoalIdx(g.goalIndex);
          setFocusChildIdx(c.childIndex);
          requestAnimationFrame(() => {
            const el = document.querySelector(`[data-goal="${g.goalIndex}"]`);
            el?.scrollIntoView({ behavior: "smooth", block: "center" });
          });
          return;
        }
      }
    }
  };

  useEffect(() => {
    if (jumpTargetStep != null) {
      jumpToStepNumber(jumpTargetStep);
      onJumpHandled?.();
    }
  }, [jumpTargetStep]);

  // Cross-branch overlay: link up to 3 sibling Goals that edited or hit an error on a shared repo file
  const { sharedFileByGoal, linkedStepNums } = useMemo(() => {
    const focused = goals[focusGoalIdx];
    const map = new Map<number, string>();
    const linked = new Set<number>();
    if (!focused || focused.repoFiles.length === 0) {
      return { sharedFileByGoal: map, linkedStepNums: linked };
    }
    const focusSet = new Set(focused.repoFiles);
    const matches: { goal: GoalNode; file: string }[] = [];
    for (const g of goals) {
      if (g.goalIndex === focusGoalIdx) continue;
      if (g.editCount === 0 && g.errorCount === 0) continue;
      const common = g.repoFiles.find((f) => focusSet.has(f));
      if (common) matches.push({ goal: g, file: common });
    }
    for (const m of matches.slice(0, 3)) {
      map.set(m.goal.goalIndex, m.file);
      for (const st of m.goal.steps) linked.add(st.step.step_number);
    }
    return { sharedFileByGoal: map, linkedStepNums: linked };
  }, [goals, focusGoalIdx]);

  const focusedStepNum =
    goals[focusGoalIdx]?.children[focusChildIdx]?.primary.step.step_number ??
    goals[focusGoalIdx]?.startStepNum ??
    1;

  return (
    <div data-testid="fisheye-trace-view">
      {/* Calm Tree-DOI Controls */}
      <div className="zoom-control-bar" data-testid="fisheye-zoom-bar">
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span style={{ fontSize: 12, fontWeight: 500, color: "var(--muted)" }}>
            Tree depth:
          </span>
          <div className="tab-strip">
            <button
              className={`tab-btn ${zoom === "overview" ? "active" : ""}`}
              onClick={() => setZoom("overview")}
            >
              Focus branch
            </button>
            <button
              className={`tab-btn ${zoom === "balanced" ? "active" : ""}`}
              onClick={() => setZoom("balanced")}
            >
              Anomalies &amp; edits
            </button>
            <button
              className={`tab-btn ${zoom === "full" ? "active" : ""}`}
              onClick={() => setZoom("full")}
            >
              Expand all ({parsedSteps.length})
            </button>
          </div>
          {stuckLoopCount > 0 && (
            <span className="badge danger" data-testid="loop-summary-pill">
              {stuckLoopCount} stuck loop{stuckLoopCount === 1 ? "" : "s"}
            </span>
          )}
        </div>
        <span style={{ fontSize: 11.5, color: "var(--muted)" }}>
          <strong>{goals.length}</strong> goals · {parsedSteps.length} turns · focus #{focusedStepNum}
        </span>
      </div>

      {/* Interactive Timeline */}
      <StageTimelineRibbon
        steps={trace.steps}
        activeStep={focusedStepNum}
        linkedSteps={linkedStepNums}
        loopSteps={loopStepNums}
        onJumpStep={jumpToStepNumber}
      />

      {/* Depth 1: Prominent USER Message Root */}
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

        {/* Depth 2: Universal Goal Nodes under the User Turn (Furnas Tree DOI) */}
        <div className="goal-tree-branch" data-testid="goal-tree-branch">
          {goals.map((goal) => {
            const isFocusGoal = goal.goalIndex === focusGoalIdx;
            const childDoi = furnasGoalChildDoi(goal.goalIndex, focusGoalIdx);
            const showChildren =
              zoom === "full" ||
              childDoi >= -5 ||
              (zoom === "balanced" && (goal.hasStuckLoop || goal.errorCount > 0 || goal.editCount > 0));
            const sharedFile = sharedFileByGoal.get(goal.goalIndex) ?? null;

            return (
              <GoalBranchCard
                key={goal.goalIndex}
                goal={goal}
                isFocusGoal={isFocusGoal}
                focusChildIdx={isFocusGoal ? focusChildIdx : -1}
                showChildren={showChildren}
                sharedFile={sharedFile}
                onSelectGoal={() => {
                  setFocusGoalIdx(goal.goalIndex);
                  const preferredChild =
                    goal.children.find((c) => c.isStuckLoop || c.isFlagged || c.hasError)?.childIndex ?? 0;
                  setFocusChildIdx(preferredChild);
                }}
                onSelectChild={(cIdx) => {
                  setFocusGoalIdx(goal.goalIndex);
                  setFocusChildIdx(cIdx);
                }}
              />
            );
          })}
        </div>
      </div>
    </div>
  );
};

const GoalBranchCard: React.FC<{
  goal: GoalNode;
  isFocusGoal: boolean;
  focusChildIdx: number;
  showChildren: boolean;
  sharedFile: string | null;
  onSelectGoal: () => void;
  onSelectChild: (childIndex: number) => void;
}> = ({
  goal,
  isFocusGoal,
  focusChildIdx,
  showChildren,
  sharedFile,
  onSelectGoal,
  onSelectChild,
}) => {
  const hasAnomaly = goal.hasStuckLoop || goal.errorCount > 0;
  const stepSpan =
    goal.startStepNum === goal.endStepNum
      ? `#${goal.startStepNum}`
      : `#${goal.startStepNum}–#${goal.endStepNum}`;
  const roleTone = goal.hasStuckLoop
    ? "danger"
    : goal.isFinishGoal
      ? "ok"
      : "";

  const summaryBits: string[] = [];
  if (goal.readCount > 0) summaryBits.push(`${goal.readCount} read${goal.readCount === 1 ? "" : "s"}`);
  if (goal.editCount > 0) summaryBits.push(`${goal.editCount} edit${goal.editCount === 1 ? "" : "s"}`);
  if (goal.testCount > 0) summaryBits.push(`${goal.testCount} test${goal.testCount === 1 ? "" : "s"}`);
  if (summaryBits.length === 0) {
    summaryBits.push(`${goal.steps.length} turn${goal.steps.length === 1 ? "" : "s"}`);
  }

  return (
    <div
      data-testid={goal.hasStuckLoop ? "stuck-loop-goal" : "goal-card"}
      data-goal={goal.goalIndex}
      data-focused={isFocusGoal ? "true" : "false"}
      className={`goal-card ${isFocusGoal ? "is-focus" : sharedFile ? "is-linked" : ""} ${
        hasAnomaly ? "has-anomaly" : ""
      }`}
      onClick={() => {
        if (!isFocusGoal) onSelectGoal();
      }}
    >
      <div className="fisheye-card-head">
        <div style={{ display: "flex", alignItems: "center", gap: 7, minWidth: 0, flex: 1 }}>
          <span className={`speaker-pill ${isFocusGoal ? "focus-pill" : ""}`}>
            GOAL {goal.goalIndex + 1} · {stepSpan}
          </span>
          <span className={`badge ${roleTone}`}>{goal.polarityLabel}</span>
          {goal.hasStuckLoop && (
            <span className="badge danger" data-testid="goal-loop-badge">
              Loop ×{goal.maxLoopCount}
            </span>
          )}
          {!goal.hasStuckLoop && goal.errorCount > 0 && (
            <span className="badge danger">
              {goal.errorCount} error{goal.errorCount === 1 ? "" : "s"}
            </span>
          )}
          {sharedFile && (
            <span className="badge info" data-testid="causal-link-badge">
              Same file: {sharedFile}
            </span>
          )}
        </div>
        <span style={{ fontSize: 11, color: "var(--muted)", flexShrink: 0 }}>
          {showChildren ? `${goal.children.length} steps open` : `Expand ${goal.steps.length} turns`}
        </span>
      </div>

      <div className="turn-headline" style={{ marginTop: 6, whiteSpace: isFocusGoal ? "normal" : "nowrap" }}>
        {goal.title}
      </div>

      {goal.intentSummary && goal.intentSummary !== goal.title && (
        <div className="fisheye-snippet">{goal.intentSummary}</div>
      )}

      {!showChildren && (
        <div className="goal-summary-row">
          <span>{summaryBits.join(" · ")}</span>
          {goal.repoFiles.length > 0 && (
            <span>· {goal.repoFiles.slice(0, 3).join(", ")}</span>
          )}
          <span>· {goal.totalTokens} tok</span>
        </div>
      )}

      {/* Depth 3: Child Tool Calls & Compressed Loop Units */}
      {showChildren && (
        <div className="goal-children" onClick={(e) => e.stopPropagation()}>
          {goal.children.map((child) => (
            <ChildActionRow
              key={child.primary.step.step_id}
              child={child}
              isFocus={isFocusGoal && child.childIndex === focusChildIdx}
              onFocus={() => onSelectChild(child.childIndex)}
            />
          ))}
        </div>
      )}
    </div>
  );
};

const ChildActionRow: React.FC<{
  child: ChildActionUnit;
  isFocus: boolean;
  onFocus: () => void;
}> = ({ child, isFocus, onFocus }) => {
  const [showRawCode, setShowRawCode] = useState(false);
  const [showFullProse, setShowFullProse] = useState(false);
  const [expandLoopTurns, setExpandLoopTurns] = useState(false);

  const { primary, steps, isStuckLoop, hasError, headline, note } = child;
  const firstNum = steps[0].step.step_number;
  const lastNum = steps[steps.length - 1].step.step_number;
  const isRange = steps.length > 1;
  const totalTok = steps.reduce((acc, s) => acc + s.step.tokens, 0);

  useEffect(() => {
    if (!isFocus) {
      setShowRawCode(false);
      setShowFullProse(false);
    }
  }, [isFocus]);

  return (
    <div
      data-testid={isStuckLoop ? "stuck-loop-card" : "child-action-card"}
      data-step={primary.step.step_number}
      data-focused={isFocus ? "true" : "false"}
      className={`child-action-card ${isFocus ? "is-focus" : ""} ${isStuckLoop || hasError ? "has-error" : ""}`}
      onClick={() => {
        if (!isFocus) onFocus();
      }}
    >
      <div className="fisheye-card-head">
        <div style={{ display: "flex", alignItems: "center", gap: 7, minWidth: 0, flex: 1 }}>
          <span className={`turn-num-pill ${isFocus ? "focus-pill" : ""}`}>
            {isRange ? `#${firstNum}–#${lastNum}` : `#${firstNum}`}
          </span>
          {isStuckLoop && <span className="badge danger">Loop ×{steps.length}</span>}
          {!isStuckLoop && isRange && <span className="badge">×{steps.length}</span>}
          {!isStuckLoop && hasError && <span className="badge danger">Error</span>}
          {primary.isFinish && <span className="badge ok">Submit</span>}
          <span style={{ fontSize: 12.5, fontWeight: 600, color: "var(--text)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: isFocus ? "normal" : "nowrap" }}>
            {headline}
          </span>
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
                ? `Hide ${steps.length} calls`
                : `Show all ${steps.length} ${isStuckLoop ? "loop " : ""}calls`}
            </button>
          )}
          <span style={{ fontSize: 11, color: "var(--muted)", fontFamily: "var(--mono)" }}>
            {totalTok} tok
          </span>
        </div>
      </div>

      {note && (
        <div className="fisheye-snippet" style={{ marginTop: 4 }}>
          {showFullProse ? primary.intentText : note}
        </div>
      )}

      {expandLoopTurns && isRange && (
        <div
          style={{
            marginTop: 7,
            paddingTop: 7,
            borderTop: "1px solid var(--border-subtle)",
            display: "flex",
            flexDirection: "column",
            gap: 4,
          }}
          onClick={(e) => e.stopPropagation()}
        >
          {steps.map((s) => (
            <div
              key={s.step.step_id}
              style={{
                display: "flex",
                justifyContent: "space-between",
                gap: 8,
                fontSize: 11.5,
                padding: "3px 7px",
                background: "var(--surface)",
                border: "1px solid var(--border)",
                borderRadius: 4,
              }}
            >
              <span style={{ color: "var(--text)" }}>
                <strong>#{s.step.step_number}</strong> · {s.actionHeadline}
              </span>
              <span style={{ color: "var(--muted)", fontFamily: "var(--mono)" }}>
                {s.step.tokens} tok
              </span>
            </div>
          ))}
        </div>
      )}

      {/* Depth 4: Raw Code / Diffs / Output (Hidden by Default) */}
      {isFocus && (
        <div className="fisheye-focus-footer" onClick={(e) => e.stopPropagation()}>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            {primary.intentText.length > 140 && (
              <button className="btn-sm" onClick={() => setShowFullProse((v) => !v)}>
                {showFullProse ? "Show short summary" : "Read full reasoning"}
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
