import React, { useEffect, useMemo, useState } from "react";
import type { StepItem, TrajectoryRecord } from "../types";
import { StageTimelineRibbon } from "./StageTimelineRibbon";

type EventKind = "loop" | "error" | "mutate" | "verify" | "submit" | "read" | "wait";

interface ParsedStep {
  step: StepItem;
  index: number;
  kind: EventKind;
  factHeadline: string;
  outcomeNote: string;
  agentBelief: string;
  hasError: boolean;
  isFinish: boolean;
  hasCodeOrRaw: boolean;
  artifacts: string[];
  loopKey: string;
  loopActionLabel: string;
  outputFingerprint: string;
}

interface EventUnit {
  eventIndex: number;
  steps: ParsedStep[];
  primary: ParsedStep;
  kind: EventKind;
  isLoop: boolean;
  hasError: boolean;
  isFlagged: boolean;
  sameOutputCount: number;
  startStepNum: number;
  endStepNum: number;
  factHeadline: string;
  outcomeNote: string;
  agentBelief: string;
  artifacts: string[];
  totalTokens: number;
  api: number;
  apiReason: string;
}

interface ScoredEvent {
  unit: EventUnit;
  distance: number;
  distReason: string;
  sharedArtifact: string | null;
  touchesVerdictArtifact: boolean;
  doi: number;
  tier: "focus" | "expanded" | "compact" | "folded";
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

function firstSentence(text: string, maxChars = 116): string {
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
      /(?:\/app\/[A-Za-z0-9_./-]+|\b[A-Za-z_][A-Za-z0-9_/-]*\.(?:py|r|R|sh|c|cpp|h|rs|js|ts|tsx|html|sql|json|yaml|yml|toml|md|csv|db|txt|ml)\b)/g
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
  if (!full) {
    return {
      headline: "Solve task",
      preview: "",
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
    for (const line of lines) {
      if (line.startsWith("- FAIL ")) {
        const rawName = line.replace(/^- FAIL\s+/, "").trim();
        failedTests.push(rawName.replace(/^test_outputs\.py::/, ""));
        const aboutMatch = rawName.match(/test_([a-z0-9_]+)/i);
        if (aboutMatch) {
          const hint = aboutMatch[1].replace(/_file$|_exists$|_valid$|_completeness$/, "");
          if (hint && hint.length >= 3) {
            // Hints are matched against trace artifacts below if needed
          }
        }
      } else if (!assertionLine && line.startsWith("-   ") && /\b(assert |AssertionError|Error:|FAILED)/.test(line)) {
        assertionLine = line.replace(/^-\s+/, "").trim().slice(0, 120);
      }
      if (line.startsWith("-   ")) {
        for (const f of extractFilesFromText(line)) artifactSet.add(f);
      }
    }
    if (!assertionLine) {
      const msgLine = lines.find((l) => l.startsWith("@@ "));
      if (msgLine) assertionLine = msgLine.replace(/^@@\s+/, "").trim().slice(0, 120);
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
  if (hit) return wordTruncate(hit, 110);
  const testMatch = output.match(/(\d+\s+(?:passed|failed|error|skipped)[^\n]{0,60})/i);
  if (testMatch) return testMatch[1].trim();
  return "Exited with error";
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

function summarizeBashFact(cmd: string, output: string, isError: boolean, primaryFile: string): {
  kind: EventKind;
  headline: string;
  outcome: string;
  loopKey: string;
  loopLabel: string;
} {
  const lines = cmd.split("\n").map((l) => l.trim()).filter(Boolean);
  const fullLow = cmd.toLowerCase();
  const firstLine = lines[0] || cmd;
  const firstLow = firstLine.toLowerCase();
  const normKey = cmd.replace(/\s+/g, " ").slice(0, 88);

  if (/pytest|unittest|nosetests|python3?\s+-m\s+test|tox|cargo test|test_outputs|rscript/.test(fullLow)) {
    const testCmd =
      lines.find((l) => /pytest|unittest|test_outputs|rscript|cargo test/i.test(l)) || firstLine;
    const shortCmd = wordTruncate(testCmd.replace(/^python3?\s+-m\s+/, ""), 66);
    const outMatch = output.match(/(\d+\s+(?:passed|failed|error|skipped)[^\n]{0,55})/i);
    return {
      kind: isError ? "error" : "verify",
      headline: `${shortCmd} — ${isError ? "FAILED" : "PASSED"}`,
      outcome: isError ? summarizeErrorOutput(output) : outMatch ? outMatch[1].trim() : "",
      loopKey: `test:${normKey}:${isError ? "err" : "ok"}`,
      loopLabel: shortCmd,
    };
  }

  // Detect concrete mutations inside multi-command bash batches (e.g. git cherry-pick, heredoc write, apt-get)
  const mutationLine = lines.find((l) =>
    /(?:git\s+(?:cherry-pick|commit|merge|checkout|reset|rebase|add)|cat\s+>|<<|tee\s+|sed\s+-i|apt-get|pip\s+install|make\b|gcc\b|g\+\+\b|cargo\s+build|write_text\(|mv\s+|cp\s+|rm\s+)/i.test(
      l
    )
  );
  if (mutationLine) {
    let headline = wordTruncate(mutationLine, 70);
    if (/<<|cat\s+>|write_text\(|tee\s+/i.test(mutationLine) && primaryFile) {
      headline = `Write ${primaryFile}`;
    } else if (lines.length > 1) {
      headline = `${wordTruncate(mutationLine, 60)} (+${lines.length - 1} cmd)`;
    }
    const hasConflict = /CONFLICT/i.test(output);
    return {
      kind: isError || hasConflict ? "error" : "mutate",
      headline: hasConflict ? `${headline} — CONFLICT` : headline,
      outcome: isError || hasConflict ? summarizeErrorOutput(output) : "",
      loopKey: `mut:${normKey}:${isError ? "err" : "ok"}`,
      loopLabel: wordTruncate(mutationLine, 48),
    };
  }

  if (/^(?:c-c|ctrl\+c)$/i.test(firstLine)) {
    return {
      kind: "wait",
      headline: "Interrupt running command (Ctrl+C)",
      outcome: isError ? summarizeErrorOutput(output) : "",
      loopKey: "ctrl_c",
      loopLabel: "Ctrl+C",
    };
  }

  if (/^(?:grep|rg|find|ls|pwd|cat|head|tail|sed\s+-n|xxd|strings|which|file|stat|wc|git\s+(?:log|reflog|show|status|diff|branch))\b/.test(firstLow)) {
    const shortCmd =
      lines.length > 1 ? `${wordTruncate(firstLine, 54)} (+${lines.length - 1} cmd)` : wordTruncate(firstLine, 70);
    return {
      kind: isError ? "error" : "read",
      headline: shortCmd,
      outcome: isError ? summarizeErrorOutput(output) : "",
      loopKey: `read:${normKey}:${isError ? "err" : "ok"}`,
      loopLabel: wordTruncate(firstLine, 48),
    };
  }

  const shortCmd =
    lines.length > 1 ? `${wordTruncate(firstLine, 54)} (+${lines.length - 1} cmd)` : wordTruncate(firstLine, 70);
  return {
    kind: isError ? "error" : /^python3?\s+/.test(firstLow) ? "verify" : "mutate",
    headline: shortCmd,
    outcome: isError ? summarizeErrorOutput(output) : "",
    loopKey: `bash:${normKey}:${isError ? "err" : "ok"}`,
    loopLabel: wordTruncate(firstLine, 48),
  };
}

function parseSteps(steps: StepItem[]): ParsedStep[] {
  return steps.map((step, index) => {
    const rawIntent = (step.content || step.thinking || "").trim();
    const agentBelief = firstSentence(rawIntent, 128);
    const hasError = step.tool_calls.some((c) => c.is_error || (c.exit_code ?? 0) !== 0);

    let kind: EventKind = "read";
    let factHeadline = "";
    let outcomeNote = "";
    let isFinish = false;
    let loopKey = `step:${index}`;
    let loopActionLabel = "step";
    const artifactSet = new Set<string>();
    const outputs: string[] = [];

    for (const call of step.tool_calls) {
      const target = shortPath(call.target_path);
      if (target && !isScratchFile(target)) artifactSet.add(target);
      for (const f of extractFilesFromText(call.command || "")) artifactSet.add(f);
      if (call.output) {
        outputs.push(call.output.trim().slice(0, 140));
        for (const f of extractFilesFromText(call.output.slice(0, 600))) artifactSet.add(f);
      }
      const primaryFile = target || Array.from(artifactSet)[0] || "";
      const rawCmd = (call.command || "").trim();
      const cmd = stripWorkspaceCd(rawCmd);

      if (call.tool_name === "finish") {
        isFinish = true;
        kind = "submit";
        factHeadline = "Declared task complete";
        outcomeNote = firstSentence(rawCmd.replace(/^finish:\s*/i, ""), 140);
        loopKey = "finish";
        loopActionLabel = "finish";
      } else if (call.tool_name === "wait_poll") {
        kind = hasError ? "error" : "wait";
        factHeadline = "Wait for terminal output";
        outcomeNote = hasError ? summarizeErrorOutput(call.output || "") : "";
        loopKey = "wait_poll";
        loopActionLabel = "wait for terminal";
      } else if (call.tool_name === "task_tracker") {
        kind = "wait";
        const isView = /"command"\s*:\s*"view"/.test(rawCmd);
        factHeadline = isView ? 'task_tracker("view")' : "task_tracker()";
        loopKey = isView ? "task_tracker:view" : `task_tracker:${rawCmd.slice(0, 32)}`;
        loopActionLabel = factHeadline;
      } else if (call.tool_name === "str_replace_editor") {
        if (rawCmd.startsWith("str_replace")) {
          const delta = summarizeCodeDiff(rawCmd);
          kind = hasError ? "error" : "mutate";
          factHeadline = `Edit ${primaryFile || "file"}${delta ? ` (${delta})` : ""}`;
          outcomeNote = hasError ? summarizeErrorOutput(call.output || "") : "";
          loopKey = `edit:${primaryFile}:${hasError ? "err" : "ok"}`;
          loopActionLabel = `edit ${primaryFile || "file"}`;
        } else if (rawCmd.startsWith("create")) {
          kind = hasError ? "error" : "mutate";
          factHeadline = `Create ${primaryFile || "file"}`;
          outcomeNote = hasError ? summarizeErrorOutput(call.output || "") : "";
          loopKey = `create:${primaryFile}`;
          loopActionLabel = `create ${primaryFile || "file"}`;
        } else {
          const rangeMatch = rawCmd.match(/lines\s*\[[^\]]+\]/i);
          kind = hasError ? "error" : "read";
          factHeadline = `Read ${primaryFile || "directory"}${rangeMatch ? ` ${rangeMatch[0]}` : ""}`;
          outcomeNote = hasError ? summarizeErrorOutput(call.output || "") : "";
          loopKey = `view:${primaryFile}:${rangeMatch ? rangeMatch[0] : "full"}`;
          loopActionLabel = factHeadline;
        }
      } else if (call.tool_name === "execute_bash") {
        const res = summarizeBashFact(cmd, call.output || "", Boolean(call.is_error), primaryFile);
        kind = res.kind;
        factHeadline = res.headline;
        outcomeNote = res.outcome;
        loopKey = res.loopKey;
        loopActionLabel = res.loopLabel;
      } else {
        kind = hasError ? "error" : "mutate";
        factHeadline = `${call.tool_name}(${wordTruncate(cmd, 52)})`;
        outcomeNote = hasError ? summarizeErrorOutput(call.output || "") : "";
        loopKey = `${call.tool_name}:${cmd.slice(0, 60)}`;
        loopActionLabel = `${call.tool_name}()`;
      }
    }

    if (!factHeadline) {
      factHeadline = agentBelief || "Agent reasoning";
      kind = "read";
    }

    return {
      step,
      index,
      kind,
      factHeadline,
      outcomeNote,
      agentBelief,
      hasError,
      isFinish,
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
  const groups: ParsedStep[][] = [];
  let i = 0;
  while (i < parsed.length) {
    const start = parsed[i];
    let j = i + 1;
    // Compress consecutive identical calls (waits, loops, duplicate finish confirmations)
    const mergeable = start.isFinish || start.kind === "wait" || start.kind === "read" || start.hasError;
    while (mergeable && j < parsed.length && parsed[j].loopKey === start.loopKey) {
      j++;
    }
    groups.push(parsed.slice(i, j));
    i = j;
  }

  return groups.map((grp, eventIndex) => {
    const primary = grp[0];
    const isLoop = !primary.isFinish && grp.length >= 3;
    const hasError = grp.some((s) => s.hasError);
    const isFlagged = flaggedStep != null && grp.some((s) => s.step.step_number === flaggedStep);
    const sameOutputCount =
      grp.length > 1 && grp.every((s) => s.outputFingerprint && s.outputFingerprint === grp[0].outputFingerprint)
        ? grp.length
        : 0;
    const artifacts = Array.from(new Set(grp.flatMap((s) => s.artifacts)));
    const touchesVerdict = artifacts.some((a) => verdictArtifacts.has(a));
    const kind: EventKind = isLoop ? "loop" : primary.kind;

    // Concrete Furnas A-Priori Importance API(x)
    let api = 2.0;
    let apiReason = "read";
    if (kind === "loop") {
      api = 8.5;
      apiReason = `loop ×${grp.length}`;
    } else if (kind === "error") {
      api = 7.5;
      apiReason = "error";
    } else if (kind === "submit") {
      api = 7.0;
      apiReason = "submit";
    } else if (kind === "mutate") {
      api = 6.5;
      apiReason = "mutation";
    } else if (kind === "verify") {
      api = 6.0;
      apiReason = "test";
    } else if (kind === "wait") {
      api = 1.0;
      apiReason = "wait";
    }
    if (isFlagged) {
      api += 2.0;
      apiReason = `${apiReason} + flagged`;
    }
    if (touchesVerdict) {
      api += 1.5;
      apiReason = `${apiReason} + verdict file`;
    }

    const factHeadline = isLoop
      ? `Repeated ${primary.loopActionLabel} ${grp.length}×`
      : primary.isFinish && grp.length > 1
        ? "Declared task complete"
        : primary.factHeadline;

    const lastBelief = [...grp].reverse().find((s) => s.agentBelief)?.agentBelief || primary.agentBelief;
    const outcomeNote = isLoop && sameOutputCount > 0
      ? `Identical output on all ${grp.length} calls.${primary.outcomeNote ? ` ${primary.outcomeNote}` : ""}`
      : primary.outcomeNote;

    return {
      eventIndex,
      steps: grp,
      primary,
      kind,
      isLoop,
      hasError,
      isFlagged,
      sameOutputCount,
      startStepNum: grp[0].step.step_number,
      endStepNum: grp[grp.length - 1].step.step_number,
      factHeadline,
      outcomeNote,
      agentBelief: primary.isFinish ? lastBelief : primary.agentBelief,
      artifacts,
      totalTokens: grp.reduce((acc, s) => acc + s.step.tokens, 0),
      api,
      apiReason,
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
  // Continuous Furnas DOI threshold τ (higher = stricter skeleton, lower = show more context)
  const [doiCutoff, setDoiCutoff] = useState<number>(2.5);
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

  // Pick highest-signal initial focus y (loop when auditing loops -> decisive error/mutation on verdict artifact -> flagged -> loop -> error -> submit)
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
    const verdictMut = [...events]
      .reverse()
      .find((e) => e.kind === "mutate" && e.artifacts.some((a) => verdictArtifactSet.has(a)));
    if (verdictMut) return verdictMut.eventIndex;
    const flagged = events.find((e) => e.isFlagged);
    if (flagged) return flagged.eventIndex;
    if (loops.length > 0) return loops[loops.length - 1].eventIndex;
    const lastErr = [...events].reverse().find((e) => e.hasError);
    if (lastErr) return lastErr.eventIndex;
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

  // Compute true Furnas DOI(x | y) = API(x) - min(D_time(x, y), D_causal(x, y))
  const scoredEvents: ScoredEvent[] = useMemo(() => {
    const focusEvent = events[focusIdx];
    const focusArtifacts = new Set(focusEvent?.artifacts ?? []);

    return events.map((unit) => {
      if (unit.eventIndex === focusIdx) {
        return {
          unit,
          distance: 0,
          distReason: "focus",
          sharedArtifact: null,
          touchesVerdictArtifact: unit.artifacts.some((a) => verdictArtifactSet.has(a)),
          doi: unit.api,
          tier: "focus",
        };
      }

      const delta = Math.abs(unit.eventIndex - focusIdx);
      const dTime = Math.min(8.0, 1.6 * Math.log2(1 + delta));
      const sharedFocusFile = unit.artifacts.find((a) => focusArtifacts.has(a)) ?? null;
      const sharedVerdictFile = unit.artifacts.find((a) => verdictArtifactSet.has(a)) ?? null;
      const sharedArtifact = sharedFocusFile ?? sharedVerdictFile;
      const dCausal = sharedArtifact ? 1.5 : Infinity;

      const useCausal = dCausal < dTime;
      const distance = Number((useCausal ? dCausal : dTime).toFixed(1));
      const distReason = useCausal
        ? `same file (${sharedArtifact})`
        : delta === 1
          ? "adjacent"
          : `${delta} away`;

      const doi = Number((unit.api - distance).toFixed(1));
      let tier: ScoredEvent["tier"];
      if (doiCutoff <= -6.0) {
        tier = doi >= 2.0 ? "expanded" : "compact";
      } else if (doi >= doiCutoff + 2.0) {
        tier = "expanded";
      } else if (doi >= doiCutoff) {
        tier = "compact";
      } else {
        tier = "folded";
      }

      return {
        unit,
        distance,
        distReason,
        sharedArtifact,
        touchesVerdictArtifact: Boolean(sharedVerdictFile),
        doi,
        tier,
      };
    });
  }, [events, focusIdx, doiCutoff, verdictArtifactSet]);

  // Group contiguous folded events into fisheye gap bands
  const displayItems = useMemo(() => {
    const out: Array<{ type: "event"; item: ScoredEvent } | { type: "gap"; items: ScoredEvent[] }> = [];
    for (const se of scoredEvents) {
      if (se.tier === "folded") {
        const last = out[out.length - 1];
        if (last && last.type === "gap") {
          last.items.push(se);
        } else {
          out.push({ type: "gap", items: [se] });
        }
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
            <span className="fisheye-label">DOI cutoff</span>
            <button
              className={`btn-ghost ${doiCutoff >= 4.5 ? "active" : ""}`}
              onClick={() => setDoiCutoff(5.0)}
            >
              Skeleton
            </button>
            <input
              type="range"
              className="doi-range"
              min={-7}
              max={6}
              step={0.5}
              value={-doiCutoff}
              onChange={(e) => setDoiCutoff(-Number(e.target.value))}
              aria-label="Fisheye detail level"
              title="Slide right to lower DOI cutoff and reveal more context"
            />
            <button
              className={`btn-ghost ${doiCutoff <= -5.5 ? "active" : ""}`}
              onClick={() => setDoiCutoff(-7.0)}
            >
              All ({events.length})
            </button>
            <span className="fisheye-count">
              showing {visibleEventCount}/{events.length} events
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
            <span>
              <span className="legend-dot" style={{ background: "#475569" }} />
              Mutation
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

      {/* Pinned Anchor 1 (API = ∞): USER Task Prompt */}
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

      {/* Pinned Anchor 2 (API = ∞): Ground-Truth Verdict & Failing Artifact */}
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
              <span className="verdict-tests">
                {verdict.failedTests.join(", ")}
              </span>
            )}
          </div>
          <div className="verdict-right">
            {verdict.targetArtifacts.map((file) => (
              <button
                key={file}
                className="text-link-btn"
                title={`Jump to last edit or error touching ${file}`}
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

      {/* Continuous Furnas Fisheye Spine: DOI(x | y) = API(x) - D(x, y) */}
      <div className="fisheye-spine" data-testid="goal-tree-branch">
        {displayItems.map((entry, idx) => {
          if (entry.type === "gap") {
            const first = entry.items[0].unit;
            const last = entry.items[entry.items.length - 1].unit;
            const stepSpan =
              first.startStepNum === last.endStepNum
                ? `#${first.startStepNum}`
                : `#${first.startStepNum}–#${last.endStepNum}`;
            const numSteps = entry.items.reduce((acc, s) => acc + s.unit.steps.length, 0);
            const reads = entry.items.filter((s) => s.unit.kind === "read").reduce((a, s) => a + s.unit.steps.length, 0);
            const waits = entry.items.filter((s) => s.unit.kind === "wait").reduce((a, s) => a + s.unit.steps.length, 0);
            const other = numSteps - reads - waits;
            const parts: string[] = [];
            if (reads > 0) parts.push(`${reads} read${reads === 1 ? "" : "s"}`);
            if (waits > 0) parts.push(`${waits} wait${waits === 1 ? "" : "s"}`);
            if (other > 0) parts.push(`${other} other`);
            const totalTok = entry.items.reduce((acc, s) => acc + s.unit.totalTokens, 0);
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
                  ··· {numSteps} turn{numSteps === 1 ? "" : "s"} folded ({parts.join(", ")}) — click to focus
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
  mutate: "EDIT",
  verify: "TEST",
  submit: "SUBMIT",
  read: "READ",
  wait: "WAIT",
};

const FisheyeEventRow: React.FC<{
  scored: ScoredEvent;
  onFocus: () => void;
}> = ({ scored, onFocus }) => {
  const { unit, tier, doi, distance, distReason, sharedArtifact } = scored;
  const isFocus = tier === "focus";
  const isCompact = tier === "compact";

  const [showRaw, setShowRaw] = useState(isFocus);
  const [showFullBelief, setShowFullBelief] = useState(false);
  const [expandLoop, setExpandLoop] = useState(false);

  useEffect(() => {
    setShowRaw(isFocus);
    if (!isFocus) {
      setShowFullBelief(false);
    }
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
        : unit.kind === "mutate" || unit.kind === "verify"
          ? "ink"
          : "muted";
  const doiFormula = `DOI ${doi.toFixed(1)} = API ${unit.api.toFixed(1)} (${unit.apiReason}) − D ${distance.toFixed(1)} (${distReason})`;

  const distinctBelief =
    unit.agentBelief &&
    unit.agentBelief.slice(0, 26).toLowerCase() !== unit.factHeadline.slice(0, 26).toLowerCase()
      ? unit.agentBelief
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
          <span className="event-fact">{unit.factHeadline}</span>
        </div>
        <div className="event-right">
          {sharedArtifact && !isFocus && (
            <span className="status-text accent" title={`Causal match on ${sharedArtifact}`}>
              {sharedArtifact}
            </span>
          )}
          <span className="doi-readout" title={doiFormula}>
            DOI {doi >= 0 ? `+${doi.toFixed(1)}` : doi.toFixed(1)}
          </span>
          <span className="event-tok">{formatTok(unit.totalTokens)} tok</span>
        </div>
      </div>

      {/* Expanded & Focus tiers show ground-truth outcome + secondary agent belief */}
      {!isCompact && (
        <>
          {unit.outcomeNote && (
            <div className={`event-outcome ${unit.hasError || unit.isLoop ? "danger-ink" : ""}`}>
              {unit.outcomeNote}
            </div>
          )}

          {(showFullBelief ? unit.primary.step.content || unit.primary.step.thinking : distinctBelief) && (
            <div className="event-belief">
              {showFullBelief ? unit.primary.step.content || unit.primary.step.thinking : distinctBelief}
            </div>
          )}

          <div className="event-actions" onClick={(e) => e.stopPropagation()}>
            {unit.steps.length > 1 && (
              <button
                className="text-link-btn"
                data-testid="expand-loop-turns-btn"
                onClick={() => setExpandLoop((v) => !v)}
              >
                {expandLoop ? `Hide ${unit.steps.length} calls` : `Show all ${unit.steps.length} calls`}
              </button>
            )}
            {unit.primary.hasCodeOrRaw && (
              <button
                className="text-link-btn"
                data-testid="toggle-raw-code-btn"
                onClick={() => setShowRaw((v) => !v)}
              >
                {showRaw ? "Hide command & output" : "Inspect command & output"}
              </button>
            )}
            {(unit.primary.step.content.length > 130 || unit.primary.step.thinking.length > 40) && (
              <button className="text-link-btn muted" onClick={() => setShowFullBelief((v) => !v)}>
                {showFullBelief ? "Less reasoning" : "Agent reasoning"}
              </button>
            )}
            {isFocus && (
              <span className="doi-explain">
                API {unit.api.toFixed(1)} ({unit.apiReason}) · D 0.0
              </span>
            )}
          </div>

          {expandLoop && unit.steps.length > 1 && (
            <div className="loop-sublist" onClick={(e) => e.stopPropagation()}>
              {unit.steps.map((s) => (
                <div key={s.step.step_id} className="loop-subitem">
                  <span>
                    <strong style={{ fontFamily: "var(--mono)" }}>#{s.step.step_number}</strong> · {s.factHeadline}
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
              {unit.primary.step.tool_calls.map((call) => (
                <div key={call.tool_call_id} style={{ marginBottom: 8 }}>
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
        </>
      )}
    </div>
  );
};
