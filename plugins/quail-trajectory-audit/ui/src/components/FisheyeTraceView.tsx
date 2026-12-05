import React, { useEffect, useMemo, useState } from "react";
import type { StepItem, TrajectoryRecord } from "../types";
import { StageTimelineRibbon } from "./StageTimelineRibbon";

type EventKind = "loop" | "error" | "edit" | "test" | "script" | "submit" | "read";

interface ParsedStep {
  step: StepItem;
  index: number;
  isWaitPoll: boolean;
  isFinish: boolean;
  kind: EventKind;
  headline: string;
  secondaryNote: string;
  errorLine: string;
  hasError: boolean;
  hasCodeOrRaw: boolean;
  artifacts: string[];
  loopKey: string;
  loopActionLabel: string;
  outputFingerprint: string;
}

interface EventUnit {
  eventIndex: number;
  steps: ParsedStep[];
  waitSteps: ParsedStep[];
  primary: ParsedStep;
  kind: EventKind;
  isLoop: boolean;
  hasError: boolean;
  isFlagged: boolean;
  sameOutputCount: number;
  startStepNum: number;
  endStepNum: number;
  headline: string;
  secondaryNote: string;
  errorLine: string;
  artifacts: string[];
  totalTokens: number;
  api: number;
  combinedOutputs: Array<{ stepNum: number; toolName: string; command: string; output: string; isError: boolean }>;
}

interface ScoredEvent {
  unit: EventUnit;
  sharedArtifact: string | null;
  doi: number;
  tier: "focus" | "story" | "compact" | "folded";
}

interface VerdictInfo {
  passed: boolean;
  summary: string;
  failedTests: string[];
  assertionLine: string;
  targetArtifacts: string[];
  isVerifierReport: boolean;
}

interface Props {
  trace: TrajectoryRecord;
  flaggedStep?: number | null;
  findingLabel?: string;
  evidenceSnippet?: string;
  activeQueryId?: string;
  jumpTargetStep?: number | null;
  onJumpHandled?: () => void;
  onOpenVerifier?: () => void;
}

function formatTok(n: number): string {
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`;
}

function shortPath(p: string): string {
  if (!p) return "";
  const cleaned = p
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
    base === "test_outputs.py" ||
    (!path.includes("/") &&
      /^(reproduce|debug|verify|understand|simple_|final_|exact_|comprehensive_|edge_case_|original_issue_)/.test(
        base
      ))
  );
}

function stripWorkspaceCd(cmd: string): string {
  return cmd.replace(/^cd\s+\/workspace\/[^\s;&|]+\s*&&\s*/i, "").trim();
}

function stripCodeAndNoise(text: string): string {
  return text
    .replace(/<uploaded_files>[\s\S]*?<\/uploaded_files>/gi, "")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/^\s*#{1,4}\s*/gm, "")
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
      .replace(/^(?:Analysis|Plan|Final Summary|Summary of Changes Made)\s*[:\-–—]?\s*/i, "")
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

function firstSentence(text: string, maxChars = 112): string {
  const clean = stripCheerleading(stripCodeAndNoise(text));
  if (!clean) return "";
  const m = clean.match(/^(.{18,}?[.!?])(?:\s|$)/);
  const candidate = m ? m[1] : clean;
  return wordTruncate(candidate, maxChars);
}

function extractFilesFromText(text: string): string[] {
  const cleaned = text.replace(/\/workspace\/[^/\s]+\//g, "");
  const matches =
    cleaned.match(
      /(?:\/app\/[A-Za-z0-9_./-]+|\b[A-Za-z_][A-Za-z0-9_/-]*\.(?:py|r|R|sh|c|cpp|h|rs|js|ts|tsx|html|sql|json|yaml|yml|toml|md|csv|db|txt|fasta|vim|ml)\b)/g
    ) || [];
  return Array.from(
    new Set(
      matches
        .map(shortPath)
        .filter((f) => Boolean(f) && !isScratchFile(f) && !f.endsWith(".pyc"))
    )
  ).slice(0, 5);
}

function extractUserSummary(problemStatement?: string): { headline: string; preview: string; full: string } {
  const full = (problemStatement || "").trim();
  if (!full) return { headline: "Solve task", preview: "", full: "" };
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
  const rawHeadline =
    lines.length > 1 && lines[0].length <= 120
      ? lines[0]
      : firstSentMatch
        ? firstSentMatch[1]
        : lines[0] || cleaned;
  const headline = wordTruncate(rawHeadline, 114);
  let rest = "";
  if (lines.length > 1 && lines[0].length <= 120) {
    rest = stripCodeAndNoise(lines.slice(1).join(" "));
  } else if (firstSentMatch) {
    rest = cleaned.slice(firstSentMatch[1].length).trim();
  }
  const preview = rest.length > 12 ? wordTruncate(rest, 220) : "";
  return { headline, preview, full };
}

function extractVerdict(trace: TrajectoryRecord, findingLabel: string): VerdictInfo {
  const passed = trace.reward >= 0.5;
  const patch = (trace.model_patch || "").trim();
  const isVerifierReport = patch.startsWith("--- Terminal-Bench");
  const failedTests: string[] = [];
  let assertionLine = "";
  const artifactSet = new Set<string>();
  let summary = passed ? "All verifier checks passed" : findingLabel.replace(/_/g, " ") || "Failed evaluation";

  if (isVerifierReport) {
    const lines = patch.split("\n");
    const hdr = lines[0]?.replace(/^---\s*|\s*---$/g, "").trim();
    if (hdr) summary = hdr.replace(/^Terminal-Bench 2\.1 Verifier \(CTRF\):\s*/i, "Verifier: ");
    const eLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith("@@ Target files:")) {
        const files = line
          .replace(/^@@ Target files:\s*/i, "")
          .split(",")
          .map((s) => shortPath(s.trim()))
          .filter(Boolean);
        for (const f of files) artifactSet.add(f);
        continue;
      }
      if (line.startsWith("- FAIL ")) {
        const rawName = line.replace(/^- FAIL\s+/, "").trim();
        failedTests.push(rawName.replace(/^test_outputs\.py::/, ""));
      }
      if (line.startsWith("-   ")) {
        const inner = line.replace(/^-\s+/, "").trim();
        if (inner.startsWith("E ")) {
          eLines.push(inner.replace(/^E\s+/, "").trim());
        } else if (!assertionLine && inner.startsWith("> ") && /assert /i.test(inner)) {
          assertionLine = inner.replace(/^>\s+/, "").trim();
        }
        for (const f of extractFilesFromText(inner)) artifactSet.add(f);
      }
    }
    if (eLines.length > 0) {
      assertionLine = wordTruncate(eLines.slice(0, 2).join(" · "), 140);
    } else if (!assertionLine) {
      const msgLine = lines.find((l) => l.startsWith("@@ ") && !l.startsWith("@@ Target files:"));
      if (msgLine) assertionLine = wordTruncate(msgLine.replace(/^@@\s+/, "").trim(), 130);
    }
  } else if (patch) {
    const diffMatches = patch.match(/^diff --git a\/\S+ b\/(\S+)/gm) || [];
    for (const dm of diffMatches) {
      const m = dm.match(/b\/(\S+)/);
      if (m) artifactSet.add(shortPath(m[1]));
    }
    if (!passed && findingLabel === "passed_own_tests_failed_eval") {
      summary = "Agent tests passed, ground-truth eval failed";
    } else if (!passed && findingLabel === "stuck_in_loop") {
      summary = "Aborted: stuck in repeated tool loop";
    }
  }

  return {
    passed,
    summary,
    failedTests: failedTests.slice(0, 4),
    assertionLine,
    targetArtifacts: Array.from(artifactSet).slice(0, 4),
    isVerifierReport,
  };
}

function summarizeErrorOutput(output: string): string {
  const lines = output.split("\n").map((l) => l.trim()).filter(Boolean);
  const hit = lines.find((l) =>
    /CONFLICT|AssertionError|SyntaxError|TypeError|AttributeError|ImportError|ModuleNotFoundError|fatal:|FAILED|No such file|command not found|Permission denied|Error:/i.test(
      l
    )
  );
  if (hit) return wordTruncate(hit, 115);
  return "";
}

function summarizeCodeDiff(cmd: string): string {
  if (!cmd.startsWith("str_replace ") || !cmd.includes("\n--- old\n")) return "";
  const [, rest] = cmd.split("\n--- old\n");
  if (!rest) return "";
  const [oldPart, newPart] = rest.split("\n+++ new\n");
  const delLines = oldPart ? oldPart.split("\n").length : 0;
  const addLines = newPart ? newPart.split("\n").length : 0;
  return `+${addLines}/-${delLines}`;
}

function classifyBashStep(
  cmd: string,
  output: string,
  isError: boolean,
  intentSentence: string,
  callStageHint: string
): {
  kind: EventKind;
  headline: string;
  secondaryNote: string;
  errorLine: string;
  loopKey: string;
  loopLabel: string;
} {
  const lines = cmd.split("\n").map((l) => l.trim()).filter(Boolean);
  const fullLow = cmd.toLowerCase();
  const firstLine = lines[0] || cmd;
  const firstLow = firstLine.toLowerCase();
  const normKey = cmd.replace(/\s+/g, " ").slice(0, 88);
  const errorLine = isError || /CONFLICT/i.test(output) ? summarizeErrorOutput(output) : "";
  const hasConflict = /CONFLICT/i.test(output);

  // Detect opaque inline scripts (python3 - <<'PY', heredoc scripts, C-c + script)
  const isInlineScript =
    /python3?\s+(?:-\s*<<|-c\b)|<<\s*['"]?(?:PY|EOF|SCRIPT|R|BASH)/i.test(cmd) ||
    lines.length >= 6;
    const writesFileInScript =
      callStageHint === "execute" ||
      /(?:open\([^)]+,\s*['"][wa]|write_text\(|write_bytes\(|cat\s+>\s*\/|tee\s+\/|sed\s+-i|>\s*\/app\/)/i.test(
        cmd
      );
  const isValidationScript =
    /pytest|unittest|test_outputs|validation|validate|verify|check/i.test(intentSentence + " " + firstLine);

  // 1. Explicit test commands
  if (/^(?:python3?\s+-m\s+)?(?:pytest|unittest|nosetests|tox|cargo test|rscript)\b/.test(firstLow)) {
    const shortCmd = wordTruncate(firstLine.replace(/^python3?\s+-m\s+/, ""), 68);
    const outMatch = output.match(/(\d+\s+(?:passed|failed|error|skipped)[^\n]{0,55})/i);
    return {
      kind: isError ? "error" : "test",
      headline: `${shortCmd} — ${isError ? "FAILED" : "PASSED"}`,
      secondaryNote: outMatch ? outMatch[1].trim() : intentSentence,
      errorLine,
      loopKey: `test:${normKey}:${isError ? "err" : "ok"}`,
      loopLabel: shortCmd,
    };
  }

  // 2. Inline Python / shell scripts -> lead with human intent (NOT opaque "python3 - <<'PY'")
  if (isInlineScript) {
    const kind: EventKind =
      hasConflict || isError
        ? "error"
        : writesFileInScript
          ? "edit"
          : isValidationScript
            ? "test"
            : "script";
    const headline =
      intentSentence && intentSentence.length >= 16
        ? intentSentence
        : wordTruncate(firstLine, 72);
    return {
      kind,
      headline,
      secondaryNote: "",
      errorLine,
      loopKey: `script:${normKey}:${isError ? "err" : "ok"}`,
      loopLabel: wordTruncate(headline, 48),
    };
  }

  // 3. Explicit Ctrl+C interrupt
  if (/^(?:c-c|ctrl\+c)$/i.test(firstLine) && lines.length <= 2) {
    return {
      kind: "script",
      headline: intentSentence || "Interrupt running command (Ctrl+C)",
      secondaryNote: "",
      errorLine,
      loopKey: "ctrl_c",
      loopLabel: "Ctrl+C",
    };
  }

  // 4. Explicit git/file mutations
  const mutLine = lines.find((l) =>
    /(?:git\s+(?:cherry-pick|commit|merge|checkout|reset|rebase|add)|cat\s+>|sed\s+-i|apt-get|pip\s+install|make\b|gcc\b|g\+\+\b|cargo\s+build|mv\s+|cp\s+|rm\s+)/i.test(
      l
    )
  );
  if (mutLine) {
    const base = wordTruncate(mutLine, 68);
    return {
      kind: isError || hasConflict ? "error" : "edit",
      headline: hasConflict ? `${base} — CONFLICT` : base,
      secondaryNote: intentSentence,
      errorLine,
      loopKey: `mut:${normKey}:${isError ? "err" : "ok"}`,
      loopLabel: wordTruncate(mutLine, 48),
    };
  }

  // 5. Pure read / inspection commands
  if (
    /^(?:grep|rg|find|ls|pwd|cat|head|tail|sed\s+-n|xxd|strings|which|file|stat|wc|git\s+(?:log|reflog|show|status|diff|branch))\b/.test(
      firstLow
    )
  ) {
    const headline =
      lines.length > 2 && intentSentence
        ? intentSentence
        : lines.length > 1
          ? `${wordTruncate(firstLine, 54)} (+${lines.length - 1})`
          : wordTruncate(firstLine, 72);
    return {
      kind: isError ? "error" : "read",
      headline,
      secondaryNote: headline === intentSentence ? "" : intentSentence,
      errorLine,
      loopKey: `read:${normKey}:${isError ? "err" : "ok"}`,
      loopLabel: wordTruncate(firstLine, 48),
    };
  }

  return {
    kind: isError ? "error" : "script",
    headline: intentSentence || wordTruncate(firstLine, 72),
    secondaryNote: intentSentence ? "" : wordTruncate(firstLine, 72),
    errorLine,
    loopKey: `bash:${normKey}:${isError ? "err" : "ok"}`,
    loopLabel: wordTruncate(firstLine, 48),
  };
}

function parseSteps(steps: StepItem[]): ParsedStep[] {
  return steps.map((step, index) => {
    const rawIntent = (step.content || step.thinking || "").trim();
    const intentSentence = firstSentence(rawIntent, 110);
    const hasError = step.tool_calls.some((c) => c.is_error || (c.exit_code ?? 0) !== 0);

    let isWaitPoll = false;
    let isFinish = false;
    let kind: EventKind = "read";
    let headline = "";
    let secondaryNote = "";
    let errorLine = "";
    let loopKey = `step:${index}`;
    let loopActionLabel = "step";
    const artifactSet = new Set<string>();
    const outputs: string[] = [];
    for (const f of extractFilesFromText(step.content || "")) artifactSet.add(f);

    for (const call of step.tool_calls) {
      const target = shortPath(call.target_path);
      if (target && !isScratchFile(target)) artifactSet.add(target);
      for (const f of extractFilesFromText(call.command || "")) artifactSet.add(f);
      if (call.output) outputs.push(call.output.trim().slice(0, 140));
      const primaryFile = target || Array.from(artifactSet)[0] || "";
      const rawCmd = (call.command || "").trim();
      const cmd = stripWorkspaceCd(rawCmd);

      if (call.tool_name === "finish") {
        isFinish = true;
        kind = "submit";
        const msg = firstSentence(rawCmd.replace(/^finish:\s*/i, ""), 115);
        headline = msg || intentSentence || "Declared task complete";
        secondaryNote = "";
        loopKey = "finish";
        loopActionLabel = "finish";
      } else if (call.tool_name === "wait_poll") {
        isWaitPoll = true;
        kind = "read";
        headline = "Wait for running command";
        errorLine = hasError ? summarizeErrorOutput(call.output || "") : "";
        loopKey = "wait_poll";
        loopActionLabel = "wait";
      } else if (call.tool_name === "task_tracker") {
        kind = "read";
        const isView = /"command"\s*:\s*"view"/.test(rawCmd);
        headline = isView ? 'task_tracker("view")' : "task_tracker()";
        loopKey = isView ? "task_tracker:view" : `task_tracker:${rawCmd.slice(0, 32)}`;
        loopActionLabel = headline;
      } else if (call.tool_name === "str_replace_editor") {
        if (rawCmd.startsWith("str_replace")) {
          const delta = summarizeCodeDiff(rawCmd);
          kind = hasError ? "error" : "edit";
          headline = `Edit ${primaryFile || "file"}${delta ? ` (${delta})` : ""}`;
          secondaryNote = intentSentence;
          errorLine = hasError ? summarizeErrorOutput(call.output || "") : "";
          loopKey = `edit:${primaryFile}:${hasError ? "err" : "ok"}`;
          loopActionLabel = `edit ${primaryFile || "file"}`;
        } else if (rawCmd.startsWith("create")) {
          kind = hasError ? "error" : "edit";
          headline = `Create ${primaryFile || "file"}`;
          secondaryNote = intentSentence;
          errorLine = hasError ? summarizeErrorOutput(call.output || "") : "";
          loopKey = `create:${primaryFile}`;
          loopActionLabel = `create ${primaryFile || "file"}`;
        } else {
          const rangeMatch = rawCmd.match(/lines\s*\[[^\]]+\]/i);
          kind = hasError ? "error" : "read";
          headline = `Read ${primaryFile || "directory"}${rangeMatch ? ` ${rangeMatch[0]}` : ""}`;
          secondaryNote = intentSentence;
          errorLine = hasError ? summarizeErrorOutput(call.output || "") : "";
          loopKey = `view:${primaryFile}:${rangeMatch ? rangeMatch[0] : "full"}`;
          loopActionLabel = headline;
        }
      } else if (call.tool_name === "execute_bash") {
        const res = classifyBashStep(
          cmd,
          call.output || "",
          Boolean(call.is_error),
          intentSentence,
          call.stage_hint || ""
        );
        kind = res.kind;
        headline = res.headline;
        secondaryNote = res.secondaryNote;
        errorLine = res.errorLine;
        loopKey = res.loopKey;
        loopActionLabel = res.loopLabel;
      } else {
        kind = hasError ? "error" : "script";
        headline = `${call.tool_name}(${wordTruncate(cmd, 52)})`;
        secondaryNote = intentSentence;
        errorLine = hasError ? summarizeErrorOutput(call.output || "") : "";
        loopKey = `${call.tool_name}:${cmd.slice(0, 60)}`;
        loopActionLabel = `${call.tool_name}()`;
      }
    }

    if (!headline) {
      headline = intentSentence || "Agent reasoning";
      kind = "read";
    }

    return {
      step,
      index,
      isWaitPoll,
      isFinish,
      kind,
      headline,
      secondaryNote,
      errorLine,
      hasError,
      hasCodeOrRaw: step.tool_calls.some((c) => Boolean(c.command || c.output)),
      artifacts: Array.from(artifactSet).slice(0, 4),
      loopKey,
      loopActionLabel,
      outputFingerprint: outputs.join("|"),
    };
  });
}

function buildEventUnits(
  parsed: ParsedStep[],
  verdictArtifacts: Set<string>,
  flaggedStep?: number | null
): EventUnit[] {
  // 1. Fold wait_poll turns directly into the preceding command (they are stdout arrivals, not new actions!)
  const attached: Array<{ core: ParsedStep; waits: ParsedStep[] }> = [];
  for (const s of parsed) {
    if (s.isWaitPoll && attached.length > 0 && !attached[attached.length - 1].core.isFinish) {
      attached[attached.length - 1].waits.push(s);
    } else {
      attached.push({ core: s, waits: [] });
    }
  }

  // 2. Compress consecutive identical real actions (e.g. task_tracker("view") x5, Ctrl+C x3, duplicate finish)
  const grouped: Array<{ cores: ParsedStep[]; waits: ParsedStep[] }> = [];
  let i = 0;
  while (i < attached.length) {
    const start = attached[i];
    const cores = [start.core];
    const waits = [...start.waits];
    let j = i + 1;
    const mergeable =
      start.core.isFinish ||
      start.core.loopKey === "ctrl_c" ||
      start.core.loopKey.startsWith("task_tracker:") ||
      start.core.kind === "read" ||
      start.core.hasError;
    while (mergeable && j < attached.length && attached[j].core.loopKey === start.core.loopKey) {
      cores.push(attached[j].core);
      waits.push(...attached[j].waits);
      j++;
    }
    grouped.push({ cores, waits });
    i = j;
  }

  return grouped.map((grp, eventIndex) => {
    const primary = grp.cores[0];
    const allSteps = [...grp.cores, ...grp.waits].sort((a, b) => a.step.step_number - b.step.step_number);
    const isLoop = !primary.isFinish && !primary.isWaitPoll && grp.cores.length >= 3;
    const hasError = primary.hasError || grp.cores.some((s) => s.hasError);
    const isFlagged = flaggedStep != null && allSteps.some((s) => s.step.step_number === flaggedStep);
    const sameOutputCount =
      grp.cores.length > 1 &&
      grp.cores.every((s) => s.outputFingerprint && s.outputFingerprint === grp.cores[0].outputFingerprint)
        ? grp.cores.length
        : 0;
    const artifacts = Array.from(new Set(allSteps.flatMap((s) => s.artifacts)));
    const touchesVerdict = artifacts.some((a) => verdictArtifacts.has(a));
    const kind: EventKind = isLoop ? "loop" : primary.kind;

    // Furnas A-Priori Importance API(x)
    let api = 2.0;
    if (kind === "loop") api = 8.5;
    else if (kind === "error") api = 7.5;
    else if (kind === "submit") api = 7.0;
    else if (kind === "edit") api = 6.5;
    else if (kind === "test") api = 6.0;
    else if (kind === "script") api = 5.0;
    if (isFlagged) api += 1.5;
    if (touchesVerdict) api += 1.5;

    const headline = isLoop
      ? `Repeated ${primary.loopActionLabel} ${grp.cores.length}×`
      : primary.headline;

    const errorLine =
      primary.errorLine ||
      grp.cores.find((s) => s.errorLine)?.errorLine ||
      grp.waits.find((s) => s.errorLine)?.errorLine ||
      "";

    const combinedOutputs: EventUnit["combinedOutputs"] = [];
    for (const call of primary.step.tool_calls) {
      combinedOutputs.push({
        stepNum: primary.step.step_number,
        toolName: call.tool_name,
        command: call.command || "",
        output: call.output || "",
        isError: Boolean(call.is_error),
      });
    }
    // Attach the final non-empty output received during subsequent wait_poll turns
    const lastWaitOut = [...grp.waits]
      .reverse()
      .flatMap((w) => w.step.tool_calls.map((c) => ({ stepNum: w.step.step_number, call: c })))
      .find((x) => x.call.output && x.call.output.trim().length > 0);
    if (lastWaitOut) {
      combinedOutputs.push({
        stepNum: lastWaitOut.stepNum,
        toolName: `output after ${grp.waits.length} wait${grp.waits.length === 1 ? "" : "s"}`,
        command: "",
        output: lastWaitOut.call.output || "",
        isError: Boolean(lastWaitOut.call.is_error),
      });
    }

    return {
      eventIndex,
      steps: allSteps,
      waitSteps: grp.waits,
      primary,
      kind,
      isLoop,
      hasError,
      isFlagged,
      sameOutputCount,
      startStepNum: allSteps[0].step.step_number,
      endStepNum: allSteps[allSteps.length - 1].step.step_number,
      headline,
      secondaryNote: primary.secondaryNote,
      errorLine,
      artifacts,
      totalTokens: allSteps.reduce((acc, s) => acc + s.step.tokens, 0),
      api,
      combinedOutputs,
    };
  });
}

const ContextFoldedOutput: React.FC<{ text: string; isError?: boolean }> = ({ text, isError }) => {
  const [showAll, setShowAll] = useState(false);
  const lines = useMemo(() => text.split("\n"), [text]);
  const anchorIdx = useMemo(() => {
    const idx = lines.findIndex((l) =>
      /CONFLICT|FAILED|Error:|AssertionError|Traceback|SyntaxError|fatal:|passed|failed/i.test(l)
    );
    return idx >= 0 ? idx : Math.max(0, lines.length - 5);
  }, [lines]);

  if (showAll || lines.length <= 9) {
    return (
      <pre className={`mono-pre ${isError ? "" : "light"}`} style={{ maxHeight: 240 }}>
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
      <pre className={`mono-pre ${isError ? "" : "light"}`} style={{ margin: 0 }}>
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
  onOpenVerifier,
}) => {
  // Continuous Furnas DOI threshold τ (default keeps the full action story clear while folding distant read bursts)
  const [doiCutoff, setDoiCutoff] = useState<number>(1.5);
  const [focusIdx, setFocusIdx] = useState<number>(0);
  const [expandedUserMsg, setExpandedUserMsg] = useState<boolean>(false);

  const userSummary = useMemo(
    () => extractUserSummary(trace.problem_statement),
    [trace.problem_statement]
  );
  const verdict = useMemo(
    () => extractVerdict(trace, findingLabel),
    [trace, findingLabel]
  );
  const verdictArtifactSet = useMemo(() => new Set(verdict.targetArtifacts), [verdict.targetArtifacts]);

  const parsedSteps = useMemo(() => parseSteps(trace.steps), [trace.steps]);
  const events = useMemo(
    () => buildEventUnits(parsedSteps, verdictArtifactSet, flaggedStep),
    [parsedSteps, verdictArtifactSet, flaggedStep]
  );

  // Pick decisive initial focus y without ever focusing on a wait_poll
  const defaultFocusIdx = useMemo(() => {
    if (events.length === 0) return 0;
    const loops = events.filter((e) => e.isLoop);
    if (loops.length > 0 && (findingLabel === "stuck_in_loop" || activeQueryId === "stuck_in_loop")) {
      return loops[loops.length - 1].eventIndex;
    }
    const verdictErr = [...events]
      .reverse()
      .find((e) => e.hasError && e.artifacts.some((a) => verdictArtifactSet.has(a)));
    if (verdictErr) return verdictErr.eventIndex;
    const verdictEdit = [...events]
      .reverse()
      .find((e) => e.kind === "edit" && e.artifacts.some((a) => verdictArtifactSet.has(a)));
    if (verdictEdit) return verdictEdit.eventIndex;
    if (loops.length > 0) return loops[loops.length - 1].eventIndex;
    const lastErr = [...events].reverse().find((e) => e.hasError);
    if (lastErr) return lastErr.eventIndex;
    const lastEdit = [...events].reverse().find((e) => e.kind === "edit");
    if (lastEdit) return lastEdit.eventIndex;
    return events.length - 1;
  }, [events, findingLabel, activeQueryId, verdictArtifactSet]);

  useEffect(() => {
    setExpandedUserMsg(false);
    setFocusIdx(defaultFocusIdx);
  }, [trace.trajectory_id, defaultFocusIdx]);

  const jumpToStepNumber = (stepNumber: number) => {
    const match = events.find((e) => e.steps.some((s) => s.step.step_number === stepNumber));
    if (match) {
      setFocusIdx(match.eventIndex);
      requestAnimationFrame(() => {
        const el = document.querySelector(`[data-event="${match.eventIndex}"]`);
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

  // Furnas DOI(x | y) = API(x) - min(D_time(x, y), D_causal(x, y))
  const scoredEvents: ScoredEvent[] = useMemo(() => {
    const focusEvent = events[focusIdx];
    const focusArtifacts = new Set(focusEvent?.artifacts ?? []);

    return events.map((unit) => {
      if (unit.eventIndex === focusIdx) {
        return { unit, sharedArtifact: null, doi: unit.api, tier: "focus" };
      }

      const delta = Math.abs(unit.eventIndex - focusIdx);
      const dTime = Math.min(7.0, 1.4 * Math.log2(1 + delta));
      const sharedFocus = unit.artifacts.find((a) => focusArtifacts.has(a)) ?? null;
      const sharedVerdict = unit.artifacts.find((a) => verdictArtifactSet.has(a)) ?? null;
      const sharedArtifact = sharedVerdict ?? sharedFocus;
      const dCausal = sharedArtifact ? 1.5 : Infinity;
      const distance = Math.min(dTime, dCausal);
      const doi = Number((unit.api - distance).toFixed(1));

      let tier: ScoredEvent["tier"];
      if (doiCutoff <= -5.5) {
        tier = "story";
      } else if (doi >= doiCutoff + 1.5) {
        tier = "story";
      } else if (doi >= doiCutoff) {
        tier = "compact";
      } else {
        tier = "folded";
      }

      return { unit, sharedArtifact, doi, tier };
    });
  }, [events, focusIdx, doiCutoff, verdictArtifactSet]);

  const displayItems = useMemo(() => {
    const out: Array<{ type: "event"; item: ScoredEvent } | { type: "gap"; items: ScoredEvent[] }> = [];
    for (const se of scoredEvents) {
      if (se.tier === "folded") {
        const last = out[out.length - 1];
        if (last && last.type === "gap") last.items.push(se);
        else out.push({ type: "gap", items: [se] });
      } else {
        out.push({ type: "event", item: se });
      }
    }
    return out;
  }, [scoredEvents]);

  const { loopStepNums, linkedStepNums, foldedStepNums } = useMemo(() => {
    const loops = new Set<number>();
    const linked = new Set<number>();
    const folded = new Set<number>();
    for (const se of scoredEvents) {
      for (const st of se.unit.steps) {
        if (se.unit.isLoop) loops.add(st.step.step_number);
        if (se.sharedArtifact && se.tier !== "focus") linked.add(st.step.step_number);
        if (se.tier === "folded") folded.add(st.step.step_number);
      }
    }
    return { loopStepNums: loops, linkedStepNums: linked, foldedStepNums: folded };
  }, [scoredEvents]);

  const focusedStepNum = events[focusIdx]?.startStepNum ?? 1;
  const visibleEventCount = scoredEvents.filter((s) => s.tier !== "folded").length;

  return (
    <div className="trace-document" data-testid="fisheye-trace-view">
      {/* Fisheye Detail Controls + Timeline Ribbon */}
      <div className="timeline-wrap">
        <div className="timeline-meta" data-testid="fisheye-zoom-bar">
          <div className="fisheye-slider-bar">
            <button
              className={`btn-ghost ${doiCutoff >= 4.0 ? "active" : ""}`}
              onClick={() => setDoiCutoff(4.5)}
            >
              Key steps
            </button>
            <input
              type="range"
              className="doi-range"
              min={-6}
              max={5}
              step={0.5}
              value={-doiCutoff}
              onChange={(e) => setDoiCutoff(-Number(e.target.value))}
              aria-label="Detail level"
              title="Slide right to reveal more intermediate steps"
            />
            <button
              className={`btn-ghost ${doiCutoff <= -5.0 ? "active" : ""}`}
              onClick={() => setDoiCutoff(-6.0)}
            >
              All ({events.length})
            </button>
            <span className="fisheye-count">
              {visibleEventCount}/{events.length} actions · {trace.steps.length} turns
            </span>
          </div>

          <div className="timeline-legend">
            <span>
              <span className="legend-dot" style={{ background: "#2563eb" }} />
              Focus #{focusedStepNum}
            </span>
            <span>
              <span className="legend-dot" style={{ background: "#dc2626" }} />
              Error / Loop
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
          foldedSteps={foldedStepNums}
          onJumpStep={jumpToStepNumber}
        />
      </div>

      {/* Pinned Anchor 1: TASK */}
      <section
        className="user-section"
        data-testid="user-message-card"
        onClick={() => setExpandedUserMsg((v) => !v)}
      >
        <div className="user-section-head">
          <div style={{ minWidth: 0 }}>
            <span className="speaker-label">TASK</span>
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

      {/* Pinned Anchor 2: VERDICT */}
      <section
        className={`verdict-section ${verdict.passed ? "is-pass" : "is-fail"}`}
        data-testid="verdict-anchor"
      >
        <div className="verdict-head">
          <div className="verdict-main">
            <span className={`speaker-label ${verdict.passed ? "ok-ink" : "danger-ink"}`}>
              {verdict.passed ? "PASS" : "VERDICT"}
            </span>
            <span className="verdict-summary">{verdict.summary}</span>
            {verdict.failedTests.length > 0 && (
              <span className="verdict-tests">{verdict.failedTests.join(", ")}</span>
            )}
          </div>
          <div className="verdict-right">
            {verdict.targetArtifacts.map((file) => (
              <button
                key={file}
                className="text-link-btn"
                title={`Focus last action touching ${file}`}
                onClick={() => {
                  const target = [...events]
                    .reverse()
                    .find((e) => e.artifacts.includes(file));
                  if (target) setFocusIdx(target.eventIndex);
                }}
              >
                {file}
              </button>
            ))}
            {onOpenVerifier && trace.model_patch && (
              <button className="text-link-btn muted" onClick={onOpenVerifier}>
                {verdict.isVerifierReport ? "Full verifier →" : "Git diff →"}
              </button>
            )}
          </div>
        </div>
        {verdict.assertionLine && !verdict.passed && (
          <div className="verdict-assertion">{verdict.assertionLine}</div>
        )}
      </section>

      {/* Clean Chronological Story Spine with Furnas Fisheye Magnification */}
      <div className="fisheye-spine" data-testid="goal-tree-branch">
        {displayItems.map((entry, idx) => {
          if (entry.type === "gap") {
            const first = entry.items[0].unit;
            const last = entry.items[entry.items.length - 1].unit;
            const stepSpan =
              first.startStepNum === last.endStepNum
                ? `#${first.startStepNum}`
                : `#${first.startStepNum}–#${last.endStepNum}`;
            const numActions = entry.items.length;
            const totalTok = entry.items.reduce((acc, s) => acc + s.unit.totalTokens, 0);
            const sampleFiles = Array.from(
              new Set(entry.items.flatMap((s) => s.unit.artifacts))
            ).slice(0, 3);
            const midTarget = entry.items[Math.floor(entry.items.length / 2)].unit.eventIndex;

            return (
              <button
                key={`gap-${idx}`}
                className="fisheye-gap"
                data-testid="fisheye-gap"
                onClick={() => setFocusIdx(midTarget)}
              >
                <span className="gap-range">{stepSpan}</span>
                <span className="gap-label">
                  ··· {numActions} intermediate step{numActions === 1 ? "" : "s"} folded
                  {sampleFiles.length > 0 ? ` (${sampleFiles.join(", ")})` : ""} — click to focus
                </span>
                <span className="gap-meta">{formatTok(totalTok)} tok</span>
              </button>
            );
          }

          const se = entry.item;
          return (
            <FisheyeEventRow
              key={se.unit.primary.step.step_id}
              scored={se}
              onFocus={() => setFocusIdx(se.unit.eventIndex)}
            />
          );
        })}
      </div>
    </div>
  );
};

const KIND_LABELS: Record<EventKind, string> = {
  loop: "LOOP",
  error: "ERROR",
  edit: "EDIT",
  test: "TEST",
  script: "RUN",
  submit: "SUBMIT",
  read: "READ",
};

const FisheyeEventRow: React.FC<{
  scored: ScoredEvent;
  onFocus: () => void;
}> = ({ scored, onFocus }) => {
  const { unit, tier, sharedArtifact } = scored;
  const isFocus = tier === "focus";
  const isCompact = tier === "compact";

  const [showRaw, setShowRaw] = useState(false);
  const [showFullBelief, setShowFullBelief] = useState(false);
  const [expandCalls, setExpandCalls] = useState(false);

  useEffect(() => {
    setShowRaw(false);
    setShowFullBelief(false);
  }, [isFocus]);

  const stepSpan =
    unit.startStepNum === unit.endStepNum
      ? `#${unit.startStepNum}`
      : `#${unit.startStepNum}–#${unit.endStepNum}`;
  const kindTone =
    unit.kind === "loop" || unit.kind === "error"
      ? "danger"
      : unit.kind === "submit"
        ? "ok"
        : unit.kind === "edit" || unit.kind === "test"
          ? "ink"
          : "muted";

  const distinctNote =
    unit.secondaryNote &&
    unit.secondaryNote.slice(0, 26).toLowerCase() !== unit.headline.slice(0, 26).toLowerCase()
      ? unit.secondaryNote
      : "";

  const waitNote =
    unit.waitSteps.length > 0
      ? `waited ${unit.waitSteps.length}×`
      : "";

  return (
    <div
      data-testid={unit.isLoop ? "stuck-loop-card" : "fisheye-event"}
      data-event={unit.eventIndex}
      data-step={unit.startStepNum}
      data-focused={isFocus ? "true" : "false"}
      data-tier={tier}
      className={`event-row tier-${tier} ${
        unit.isLoop || unit.hasError ? "is-error" : sharedArtifact ? "is-linked" : ""
      }`}
      onClick={() => {
        if (!isFocus) onFocus();
      }}
    >
      <div className="event-top">
        <div className="event-left">
          <span className="event-step">{stepSpan}</span>
          <span className={`event-kind ${kindTone}`}>
            {unit.isLoop ? `LOOP ×${unit.steps.length}` : KIND_LABELS[unit.kind]}
          </span>
          <span className="event-story-title">{unit.headline}</span>
        </div>
        <div className="event-right">
          {waitNote && <span className="event-muted-meta">{waitNote}</span>}
          {sharedArtifact && (
            <span className="status-text accent" title={`Touches ${sharedArtifact}`}>
              {sharedArtifact}
            </span>
          )}
          <span className="event-tok">{formatTok(unit.totalTokens)} tok</span>
        </div>
      </div>

      {/* Show error line directly on any error row so failures jump out immediately */}
      {unit.errorLine && !isCompact && (
        <div className="event-outcome danger-ink">{unit.errorLine}</div>
      )}

      {/* Only the focused row expands with reasoning + code/output inspection controls */}
      {isFocus && (
        <>
          {(showFullBelief ? unit.primary.step.content || unit.primary.step.thinking : distinctNote) && (
            <div className="event-belief">
              {showFullBelief ? unit.primary.step.content || unit.primary.step.thinking : distinctNote}
            </div>
          )}

          <div className="event-actions" onClick={(e) => e.stopPropagation()}>
            {unit.combinedOutputs.length > 0 && (
              <button
                className="text-link-btn"
                data-testid="toggle-raw-code-btn"
                onClick={() => setShowRaw((v) => !v)}
              >
                {showRaw ? "Hide command & output" : "Inspect command & output"}
              </button>
            )}
            {(unit.primary.step.content.length > 110 || unit.primary.step.thinking.length > 40) && (
              <button className="text-link-btn muted" onClick={() => setShowFullBelief((v) => !v)}>
                {showFullBelief ? "Less reasoning" : "Full reasoning"}
              </button>
            )}
            {unit.steps.length > 1 && (
              <button
                className="text-link-btn muted"
                data-testid="expand-loop-turns-btn"
                onClick={() => setExpandCalls((v) => !v)}
              >
                {expandCalls ? `Hide ${unit.steps.length} turns` : `Show ${unit.steps.length} turns`}
              </button>
            )}
          </div>

          {expandCalls && unit.steps.length > 1 && (
            <div className="loop-sublist" onClick={(e) => e.stopPropagation()}>
              {unit.steps.map((s) => (
                <div key={s.step.step_id} className="loop-subitem">
                  <span>
                    <strong style={{ fontFamily: "var(--mono)" }}>#{s.step.step_number}</strong> · {s.headline}
                  </span>
                  <span style={{ fontFamily: "var(--mono)", color: "var(--faint)" }}>
                    {formatTok(s.step.tokens)} tok
                  </span>
                </div>
              ))}
            </div>
          )}

          {showRaw && (
            <div className="raw-payload" data-testid="raw-code-panel" onClick={(e) => e.stopPropagation()}>
              {unit.combinedOutputs.map((entry, idx) => (
                <div key={`${entry.stepNum}-${idx}`} style={{ marginBottom: 8 }}>
                  {entry.command && <ContextFoldedOutput text={entry.command} isError={false} />}
                  {entry.output && (
                    <div style={{ marginTop: entry.command ? 6 : 0 }}>
                      {!entry.command && (
                        <div style={{ fontSize: 11, color: "var(--muted)", marginBottom: 3, fontFamily: "var(--mono)" }}>
                          #{entry.stepNum} · {entry.toolName}
                        </div>
                      )}
                      <ContextFoldedOutput text={entry.output} isError={entry.isError} />
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
};
