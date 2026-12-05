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
  subline: string;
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

function formatTok(n: number): string {
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`;
}

function shortPath(p: string): string {
  if (!p) return "";
  let cleaned = p
    .replace(/^\/workspace\/[^/]+\//, "")
    .replace(/^\/workspace\//, "")
    .replace(/^\/?app\//, "")
    .replace(/^[^/]*__[^/]*\//, "")
    .replace(/^\d+(?:\.\d+)*\//, "")
    .replace(/^\.\//, "");
  const parts = cleaned.split("/").filter(Boolean);
  if (parts.length <= 2) return parts.join("/");
  return parts.slice(-2).join("/");
}

function isScratchFile(path: string): boolean {
  const base = path.split("/").pop()?.toLowerCase() ?? "";
  return (
    !path.includes("/") &&
    /^(reproduce|debug|verify|understand|simple_|final_|exact_|comprehensive_|edge_case_|original_issue_|test_.*disambig|test_path|test_sentinel|test_pyarrow)/.test(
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

function stripCheerleading(text: string): string {
  let out = text.trim();
  for (let i = 0; i < 3; i++) {
    const next = out
      .replace(
        /^(?:Perfect|Excellent|Great|Good|Fantastic|Awesome|Wonderful|Nice|Aha|Right|Okay|OK|Sure|Yes|Now|So|Alright)[!,.:]?\s+/i,
        ""
      )
      .replace(/^(?:Final Summary|Summary of Changes Made|Problem Analysis|Problem Explanation|Requirements Verification)\s*[:\-–—]?\s*/i, "")
      .trim();
    if (next === out || next.length < 16) break;
    out = next;
  }
  return out ? out.charAt(0).toUpperCase() + out.slice(1) : text;
}

function wordTruncate(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  const cut = text.slice(0, maxChars - 1);
  const lastSpace = cut.lastIndexOf(" ");
  return (lastSpace > maxChars * 0.6 ? cut.slice(0, lastSpace) : cut).trimEnd() + "…";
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
    .map((l) => stripCodeAndNoise(l.replace(/^#+\s*/, "").replace(/^[-*]\s*/, "")))
    .filter((l) => l.length > 8 && !l.startsWith("<") && !l.startsWith("```") && !l.startsWith("/workspace"));
  const cleaned = stripCodeAndNoise(core);
  const firstSentMatch = cleaned.match(/^(.{20,130}?[.!?])(?:\s|$)/);
  const rawHeadline = lines.length > 1 && lines[0].length <= 120 ? lines[0] : firstSentMatch ? firstSentMatch[1] : lines[0] || cleaned;
  const headline = wordTruncate(rawHeadline, 112);
  let rest = "";
  if (lines.length > 1 && lines[0].length <= 120) {
    rest = stripCodeAndNoise(lines.slice(1).join(" "));
  } else if (firstSentMatch) {
    rest = cleaned.slice(firstSentMatch[1].length).trim();
  }
  const preview = rest.length > 12 ? wordTruncate(rest, 240) : "";
  return { headline, preview, full };
}

function extractFilesFromText(text: string): string[] {
  const cleaned = text.replace(/\/workspace\/[^/\s]+\//g, "");
  const matches = cleaned.match(/\b[A-Za-z_][A-Za-z0-9_/-]*\.(?:py|ts|tsx|js|rs|toml|yaml|yml|json|md)\b/g) || [];
  return Array.from(new Set(matches.map(shortPath).filter(Boolean))).slice(0, 5);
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
  return `+${addLines} / -${delLines}`;
}

function summarizeTestResult(output: string, isError: boolean): string {
  const match = output.match(/(\d+\s+(?:passed|failed|error|skipped)[^\n]{0,60})/i);
  if (match) return match[1].trim();
  const errLine = output
    .split("\n")
    .find((l) => /AssertionError|SyntaxError|TypeError|AttributeError|ImportError|FAILED|Error:/.test(l));
  if (errLine) return errLine.trim().slice(0, 95);
  return isError ? "Exited with error" : "";
}

function firstSentence(text: string, maxChars = 108): string {
  const clean = stripCheerleading(stripCodeAndNoise(text));
  if (!clean) return "";
  const m = clean.match(/^(.{18,}?[.!?])(?:\s|$)/);
  const candidate = m ? m[1] : clean;
  return candidate.length <= maxChars ? candidate : candidate.slice(0, maxChars - 1).trimEnd() + "…";
}

function isContinuationFiller(intent: string): boolean {
  if (!intent) return true;
  if (
    intent.length < 75 &&
    /^(let me |let's |now let me |now,? let's |let me also |let's continue |let's check |let me check |let me look |let me see |let me find )/i.test(
      intent
    )
  ) {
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
        actionHeadline = "Declared task complete";
        outcomeNote = stripCheerleading(stripCodeAndNoise(rawCmd.replace(/^finish:\s*/i, ""))).slice(0, 180);
        loopKey = "finish";
        loopActionLabel = "finish()";
      } else if (call.tool_name === "wait_poll") {
        polarity = "plan";
        actionHeadline = "Wait for running command";
        loopKey = "wait_poll:terminal";
        loopActionLabel = "wait for terminal";
      } else if (call.tool_name === "task_tracker") {
        polarity = "plan";
        const isView = /"command"\s*:\s*"view"/.test(rawCmd);
        const isPlan = /"command"\s*:\s*"plan"/.test(rawCmd);
        if (isView) {
          actionHeadline = 'task_tracker("view")';
          loopKey = "task_tracker:view";
          loopActionLabel = 'task_tracker("view")';
        } else if (isPlan) {
          actionHeadline = 'task_tracker("plan")';
          loopKey = "task_tracker:plan";
          loopActionLabel = 'task_tracker("plan")';
        } else {
          actionHeadline = "task_tracker()";
          loopKey = `task_tracker:${rawCmd.slice(0, 40)}`;
          loopActionLabel = "task_tracker()";
        }
      } else if (call.tool_name === "str_replace_editor") {
        if (rawCmd.startsWith("str_replace")) {
          isEdit = true;
          isScratchEdit = Boolean(f && isScratchFile(f));
          polarity = isScratchEdit ? "verify" : "mutate";
          const delta = summarizeCodeDiff(rawCmd);
          actionHeadline = `Edit ${f || "file"}${delta ? ` (${delta})` : ""}`;
          loopKey = `edit:${f}:${hasError ? errorType : "ok"}`;
          loopActionLabel = `edit ${f || "file"}`;
        } else if (rawCmd.startsWith("create")) {
          isEdit = true;
          isScratchEdit = Boolean(f && isScratchFile(f));
          polarity = isScratchEdit ? "verify" : "mutate";
          actionHeadline = `Create ${f || "file"}`;
          loopKey = `create:${f}`;
          loopActionLabel = `create ${f || "file"}`;
        } else {
          polarity = "inspect";
          const rangeMatch = rawCmd.match(/lines\s*\[[^\]]+\]/i);
          actionHeadline = actionHeadline || `Read ${f || "directory"}${rangeMatch ? ` ${rangeMatch[0]}` : ""}`;
          const rangeKey = rangeMatch ? rangeMatch[0] : "full";
          loopKey = hasError ? `view_err:${f}:${errorType || "err"}` : `view:${f}:${rangeKey}`;
          loopActionLabel = `read ${f || "file"}${rangeMatch ? ` ${rangeMatch[0]}` : ""}`;
        }
      } else if (call.tool_name === "execute_bash") {
        const firstLine = cmd.split("\n")[0];
        const low = firstLine.toLowerCase();
        const fullLow = cmd.toLowerCase();
        if (/pytest|unittest|nosetests|python -m test|tox|cargo test|test_outputs|rscript/.test(fullLow)) {
          isTest = true;
          polarity = "verify";
          outcomeNote = summarizeTestResult(call.output || "", Boolean(call.is_error));
          const shortTest = firstLine.replace(/^python3?\s+-m\s+/, "").slice(0, 56);
          actionHeadline = `${shortTest} — ${call.is_error ? "FAILED" : "PASSED"}`;
          const normCmd = cmd.replace(/\s+/g, " ").slice(0, 96);
          loopKey = `test:${normCmd}:${call.is_error ? errorType || "fail" : "pass"}`;
          loopActionLabel = shortTest;
        } else if (/(?:<<|cat\s+>|tee\s+|sed\s+-i|git\s+(?:cherry-pick|commit|merge|checkout|add)|apt-get|pip\s+install|write_text\()/.test(fullLow)) {
          isEdit = true;
          polarity = "mutate";
          const shortCmd = firstLine.slice(0, 58) + (firstLine.length > 58 ? "…" : "");
          actionHeadline = shortCmd;
          const normCmd = cmd.replace(/\s+/g, " ").slice(0, 96);
          loopKey = `bash:${normCmd}:${call.is_error ? errorType || "err" : "ok"}`;
          loopActionLabel = shortCmd;
          if (call.is_error && call.output) outcomeNote = summarizeTestResult(call.output, true);
        } else if (/^(?:grep|rg|find|ls|pwd|cat|head|tail|xxd|strings|which|git\s+(?:log|reflog|show|status|diff|branch))\b/.test(low)) {
          polarity = "inspect";
          const shortCmd = firstLine.slice(0, 58) + (firstLine.length > 58 ? "…" : "");
          actionHeadline = actionHeadline || shortCmd;
          const normCmd = cmd.replace(/\s+/g, " ").slice(0, 96);
          loopKey = `bash:${normCmd}:${call.is_error ? errorType || "err" : "ok"}`;
          loopActionLabel = shortCmd;
          if (call.is_error && call.output) outcomeNote = summarizeTestResult(call.output, true);
        } else if (/^python3?\s+/.test(low)) {
          polarity = "verify";
          const shortCmd = firstLine.slice(0, 58) + (firstLine.length > 58 ? "…" : "");
          actionHeadline = shortCmd;
          const normCmd = cmd.replace(/\s+/g, " ").slice(0, 96);
          loopKey = `py:${normCmd}:${call.is_error ? errorType || "err" : "ok"}`;
          loopActionLabel = shortCmd;
          if (call.is_error && call.output) outcomeNote = summarizeTestResult(call.output, true);
        } else {
          polarity = "mutate";
          const shortCmd = firstLine.slice(0, 58) + (firstLine.length > 58 ? "…" : "");
          actionHeadline = actionHeadline || shortCmd;
          const normCmd = cmd.replace(/\s+/g, " ").slice(0, 96);
          loopKey = `bash:${normCmd}:${call.is_error ? errorType || "err" : "ok"}`;
          loopActionLabel = shortCmd;
          if (call.is_error && call.output) outcomeNote = summarizeTestResult(call.output, true);
        }
      } else {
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
  if (hasLoop) return "Loop";
  if (p === "respond") return "Submit";
  if (p === "mutate" || hasEdit) return "Edit";
  if (p === "verify") return "Test";
  if (p === "inspect") return "Read";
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
      noteParts.push(`Identical output on all ${grp.length} calls.`);
    }
    if (primary.outcomeNote) {
      noteParts.push(primary.outcomeNote);
    } else if (primary.intentText && primary.intentText !== primary.actionHeadline) {
      const cleaned = firstSentence(primary.intentText, 125);
      if (cleaned && cleaned !== headline) noteParts.push(cleaned);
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

    if (s.isSilent) {
      current.steps.push(s);
      if (s.isEdit && !s.isScratchEdit) current.polarity = "mutate";
      continue;
    }

    if (s.isFinish) {
      if (current.polarity === "respond") {
        current.steps.push(s);
      } else {
        buckets.push(current);
        current = { polarity: "respond", steps: [s] };
      }
      continue;
    }

    if (s.loopKey === prev.loopKey) {
      current.steps.push(s);
      continue;
    }

    const realPolarityShift =
      (current.polarity === "inspect" && s.polarity === "mutate") ||
      (current.polarity === "mutate" && s.polarity === "verify" && curLen >= 2) ||
      (current.polarity === "verify" && s.polarity === "mutate") ||
      (current.polarity === "inspect" && s.polarity === "verify" && curLen >= 3) ||
      (current.polarity === "verify" && s.polarity === "inspect" && curLen >= 3) ||
      (current.polarity !== "plan" &&
        s.polarity === "plan" &&
        s.step.tool_calls.some((c) => c.tool_name === "task_tracker"));

    const substantivePivot = s.isPivotIntent && !s.isFillerIntent && curLen >= 3;
    const longBurstSplit = curLen >= 8 && s.polarity !== "plan" && prev.polarity !== s.polarity;

    if (realPolarityShift || substantivePivot || longBurstSplit) {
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
    const totalTokens = b.steps.reduce((acc, s) => acc + s.step.tokens, 0);

    // Choose a concrete, non-cheerleading title
    const intentCandidates = b.steps.filter((s) => !s.isSilent && s.intentText.length >= 16);
    const pivotMsg =
      intentCandidates.find((s) => s.isPivotIntent) ??
      intentCandidates.find((s) => !s.isFillerIntent) ??
      intentCandidates[0];
    let title = pivotMsg ? firstSentence(pivotMsg.intentText, 108) : "";
    const isEmptyCheer =
      !title ||
      /^(everything is working|all tests are passing|the fix is working|the implementation is working|all existing tests)/i.test(
        title
      );
    if (isEmptyCheer) {
      const loopChild = children.find((c) => c.isStuckLoop);
      if (loopChild) title = loopChild.headline;
      else if (editCount > 0) title = `Edit ${repoFiles.slice(0, 2).join(", ") || "code"}`;
      else if (testCount > 0) title = `Run tests (${repoFiles.slice(0, 2).join(", ") || `${testCount}×`})`;
      else if (readCount > 0 && repoFiles.length > 0) title = `Inspect ${repoFiles.slice(0, 3).join(", ")}`;
      else title = b.steps[0].actionHeadline;
    }

    // Secondary line ONLY when a distinct closing outcome exists (never repeat title!)
    const lastIntentStep = [...intentCandidates].reverse().find((s) => s !== pivotMsg && s.intentText.length >= 24);
    const closingPart = lastIntentStep ? firstSentence(lastIntentStep.intentText, 115) : "";
    const subline =
      closingPart && closingPart.slice(0, 28).toLowerCase() !== title.slice(0, 28).toLowerCase()
        ? closingPart
        : "";

    return {
      goalIndex,
      polarity: b.polarity,
      polarityLabel: polarityToLabel(b.polarity, hasStuckLoop, editCount > 0),
      title,
      subline,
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
      totalTokens,
    };
  });
}

// Furnas (1986) Tree DOI: DOI_tree(x | y) = -d_tree(x, y) - d_tree(x, root)
function furnasGoalChildDoi(goalIdx: number, focusGoalIdx: number): number {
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
    <div className="trace-document" data-testid="fisheye-trace-view">
      {/* Razor-thin timeline + inline depth controls (zero extra box!) */}
      <div className="timeline-wrap">
        <div className="timeline-meta" data-testid="fisheye-zoom-bar">
          <div className="timeline-controls">
            <button
              className={`btn-ghost ${zoom === "overview" ? "active" : ""}`}
              onClick={() => setZoom("overview")}
            >
              Focus branch
            </button>
            <button
              className={`btn-ghost ${zoom === "balanced" ? "active" : ""}`}
              onClick={() => setZoom("balanced")}
            >
              Edits &amp; errors
            </button>
            <button
              className={`btn-ghost ${zoom === "full" ? "active" : ""}`}
              onClick={() => setZoom("full")}
            >
              Expand all ({parsedSteps.length})
            </button>
          </div>
          <div className="timeline-legend">
            <span>
              <span className="legend-dot" style={{ background: "#2563eb" }} />
              Focus #{focusedStepNum}
            </span>
            <span>
              <span className="legend-dot" style={{ background: "#dc2626" }} />
              Loop / Error
            </span>
            <span>
              <span className="legend-dot" style={{ background: "#93c5fd" }} />
              Same file
            </span>
          </div>
        </div>
        <StageTimelineRibbon
          steps={trace.steps}
          activeStep={focusedStepNum}
          linkedSteps={linkedStepNums}
          loopSteps={loopStepNums}
          onJumpStep={jumpToStepNumber}
        />
      </div>

      {/* Depth 1: Flat Editorial USER Prompt */}
      <section
        className="user-section"
        data-testid="user-message-card"
        onClick={() => setExpandedUserMsg((v) => !v)}
      >
        <div className="user-section-head">
          <div style={{ minWidth: 0 }}>
            <span className="speaker-label">USER</span>
            <span className="user-title">{userSummary.headline}</span>
          </div>
          <button
            className="text-link-btn muted"
            onClick={(e) => {
              e.stopPropagation();
              setExpandedUserMsg((v) => !v);
            }}
          >
            {expandedUserMsg ? "Collapse" : "Full prompt"}
          </button>
        </div>
        {expandedUserMsg ? (
          <div className="user-prompt-full" onClick={(e) => e.stopPropagation()}>
            {userSummary.full}
          </div>
        ) : (
          userSummary.preview && <div className="user-preview">{userSummary.preview}</div>
        )}
      </section>

      {/* Depth 2: Flat Hairline Goal Outline (Furnas Tree DOI) */}
      <div className="goal-outline" data-testid="goal-tree-branch">
        {goals.map((goal) => {
          const isFocusGoal = goal.goalIndex === focusGoalIdx;
          const childDoi = furnasGoalChildDoi(goal.goalIndex, focusGoalIdx);
          const showChildren =
            zoom === "full" ||
            childDoi >= -5 ||
            (zoom === "balanced" && (goal.hasStuckLoop || goal.errorCount > 0 || goal.editCount > 0));
          const sharedFile = sharedFileByGoal.get(goal.goalIndex) ?? null;

          return (
            <GoalOutlineItem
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
  );
};

const GoalOutlineItem: React.FC<{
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

  const summaryBits: string[] = [];
  if (goal.readCount > 0) summaryBits.push(`${goal.readCount} read${goal.readCount === 1 ? "" : "s"}`);
  if (goal.editCount > 0) summaryBits.push(`${goal.editCount} edit${goal.editCount === 1 ? "" : "s"}`);
  if (goal.testCount > 0) summaryBits.push(`${goal.testCount} test${goal.testCount === 1 ? "" : "s"}`);
  if (summaryBits.length === 0) summaryBits.push(`${goal.steps.length}t`);

  return (
    <div
      data-testid={goal.hasStuckLoop ? "stuck-loop-goal" : "goal-card"}
      data-goal={goal.goalIndex}
      data-focused={isFocusGoal ? "true" : "false"}
      className={`goal-item ${isFocusGoal ? "is-focus" : sharedFile ? "is-linked" : ""} ${
        hasAnomaly ? "has-anomaly" : ""
      }`}
      onClick={() => {
        if (!isFocusGoal) onSelectGoal();
      }}
    >
      <div className="goal-row">
        <div className="goal-row-main">
          <span className="goal-chevron">{showChildren ? "▾" : "▸"}</span>
          <span className="goal-range">{stepSpan}</span>
          <span className="goal-title">{goal.title}</span>
        </div>
        <div className="goal-meta-right">
          {goal.hasStuckLoop && (
            <span className="status-text danger" data-testid="goal-loop-badge">
              Loop ×{goal.maxLoopCount}
            </span>
          )}
          {!goal.hasStuckLoop && goal.errorCount > 0 && (
            <span className="status-text danger">
              {goal.errorCount} err
            </span>
          )}
          {goal.isFinishGoal && <span className="status-text ok">Submit</span>}
          {sharedFile && (
            <span className="status-text accent" data-testid="causal-link-badge">
              {sharedFile}
            </span>
          )}
          <span>{summaryBits.join(" · ")}</span>
          <span>{formatTok(goal.totalTokens)} tok</span>
        </div>
      </div>

      {/* Collapsed Goal shows concise files or outcome subline without ever duplicating the title */}
      {!showChildren && (goal.subline || goal.repoFiles.length > 0) && (
        <div className="goal-subline">
          {goal.subline || goal.repoFiles.slice(0, 3).join(", ")}
        </div>
      )}

      {/* Depth 3: Flat Indented Child Timeline (collapse single-child leaf cleanly without duplicating #step) */}
      {showChildren && (
        <div className="child-list" onClick={(e) => e.stopPropagation()}>
          {goal.children.map((child) => (
            <ChildTimelineRow
              key={child.primary.step.step_id}
              child={child}
              goalTitle={goal.title}
              isSingleChild={goal.children.length === 1}
              isFocus={isFocusGoal && child.childIndex === focusChildIdx}
              onFocus={() => onSelectChild(child.childIndex)}
            />
          ))}
        </div>
      )}
    </div>
  );
};

const ChildTimelineRow: React.FC<{
  child: ChildActionUnit;
  goalTitle: string;
  isSingleChild: boolean;
  isFocus: boolean;
  onFocus: () => void;
}> = ({ child, goalTitle, isSingleChild, isFocus, onFocus }) => {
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

  // Avoid echoing the parent Goal title verbatim (e.g. "I successfully..." vs "I have successfully...")
  const norm = (s: string) => s.toLowerCase().replace(/\b(i have|i've|i)\b/g, "").replace(/[^a-z0-9]/g, "").slice(0, 26);
  const distinctNote = note && norm(note) !== norm(goalTitle) ? note : "";

  if (isSingleChild && !isRange) {
    return (
      <div
        data-testid={isStuckLoop ? "stuck-loop-card" : "child-action-card"}
        data-step={primary.step.step_number}
        data-focused={isFocus ? "true" : "false"}
        style={{ padding: "2px 0 2px 4px" }}
      >
        {(showFullProse ? primary.intentText : distinctNote) && (
          <div style={{ fontSize: 12.5, color: "var(--text-secondary)", lineHeight: 1.5, marginBottom: 6 }}>
            {showFullProse ? primary.intentText : distinctNote}
          </div>
        )}
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <span style={{ fontSize: 11.5, color: "var(--muted)", fontFamily: "var(--mono)" }}>
            {headline}
          </span>
          {primary.intentText.length > 130 && (
            <button className="text-link-btn muted" onClick={() => setShowFullProse((v) => !v)}>
              {showFullProse ? "Less reasoning" : "Full reasoning"}
            </button>
          )}
          {primary.hasCodeOrRaw && (
            <button
              className="text-link-btn"
              data-testid="toggle-raw-code-btn"
              onClick={() => setShowRawCode((v) => !v)}
            >
              {showRawCode ? "Hide code & output" : "Inspect code & output"}
            </button>
          )}
        </div>
        {showRawCode && (
          <div style={{ marginTop: 8 }} data-testid="raw-code-panel">
            {primary.step.tool_calls.map((call) => (
              <div key={call.tool_call_id} style={{ marginBottom: 10 }}>
                <div style={{ fontSize: 11, fontWeight: 600, color: "var(--muted)", marginBottom: 4 }}>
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
    );
  }

  return (
    <div
      data-testid={isStuckLoop ? "stuck-loop-card" : "child-action-card"}
      data-step={primary.step.step_number}
      data-focused={isFocus ? "true" : "false"}
      className={`child-row ${isFocus ? "is-focus" : ""} ${isStuckLoop || hasError ? "is-error" : ""}`}
      onClick={() => {
        if (!isFocus) onFocus();
      }}
    >
      <div className="child-row-top">
        <div className="child-row-left">
          <span className="child-step-num">
            {isRange ? `#${firstNum}–#${lastNum}` : `#${firstNum}`}
          </span>
          {isStuckLoop && <span className="status-text danger">Loop ×{steps.length}</span>}
          {!isStuckLoop && hasError && <span className="status-text danger">ERR</span>}
          {primary.isFinish && <span className="status-text ok">SUBMIT</span>}
          <span className="child-headline">{headline}</span>
        </div>
        <span style={{ fontSize: 11, color: "var(--faint)", fontFamily: "var(--mono)", flexShrink: 0 }}>
          {formatTok(totalTok)} tok
        </span>
      </div>

      {(showFullProse ? primary.intentText : distinctNote) && (
        <div className="child-note">
          {showFullProse ? primary.intentText : distinctNote}
        </div>
      )}

      {(isFocus || isRange) && (
        <div className="child-actions-bar" onClick={(e) => e.stopPropagation()}>
          {isRange && (
            <button
              className="text-link-btn"
              data-testid="expand-loop-turns-btn"
              onClick={() => setExpandLoopTurns((v) => !v)}
            >
              {expandLoopTurns
                ? `Hide ${steps.length} calls`
                : `Show all ${steps.length} ${isStuckLoop ? "loop " : ""}calls`}
            </button>
          )}
          {isFocus && primary.intentText.length > 130 && (
            <button className="text-link-btn muted" onClick={() => setShowFullProse((v) => !v)}>
              {showFullProse ? "Less reasoning" : "Full reasoning"}
            </button>
          )}
          {isFocus && primary.hasCodeOrRaw && (
            <button
              className="text-link-btn"
              data-testid="toggle-raw-code-btn"
              onClick={() => setShowRawCode((v) => !v)}
            >
              {showRawCode ? "Hide code & output" : "Inspect code & output"}
            </button>
          )}
        </div>
      )}

      {expandLoopTurns && isRange && (
        <div className="loop-sublist" onClick={(e) => e.stopPropagation()}>
          {steps.map((s) => (
            <div key={s.step.step_id} className="loop-subitem">
              <span>
                <strong style={{ fontFamily: "var(--mono)" }}>#{s.step.step_number}</strong> · {s.actionHeadline}
              </span>
              <span style={{ fontFamily: "var(--mono)", color: "var(--faint)" }}>
                {formatTok(s.step.tokens)} tok
              </span>
            </div>
          ))}
        </div>
      )}

      {isFocus && showRawCode && (
        <div className="raw-payload" data-testid="raw-code-panel" onClick={(e) => e.stopPropagation()}>
          {primary.step.tool_calls.map((call) => (
            <div key={call.tool_call_id} style={{ marginBottom: 10 }}>
              <div style={{ fontSize: 11, fontWeight: 600, color: "var(--muted)", marginBottom: 4 }}>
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
  );
};
