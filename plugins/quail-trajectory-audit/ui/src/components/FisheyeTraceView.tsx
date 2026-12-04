import React, { useEffect, useMemo, useState } from "react";
import type { StepItem, ToolCallItem, TrajectoryRecord } from "../types";
import { StageTimelineRibbon } from "./StageTimelineRibbon";

export type ZoomPreset = "overview" | "balanced" | "full";

interface BehavioralStep {
  step: StepItem;
  index: number;
  api: number;
  roleTag: string;
  headline: string;
  behaviorSnippet: string;
  hasError: boolean;
  isEdit: boolean;
  isTest: boolean;
  isFinish: boolean;
  isLoopTrigger: boolean;
  repeatCount: number;
  hasCodeOrRaw: boolean;
  touchedFiles: string[];
  codeChangeSummary: string;
}

interface Props {
  trace: TrajectoryRecord;
  flaggedStep?: number | null;
  evidenceSnippet?: string;
  queryHint?: string;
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

function stripCodeFences(text: string): string {
  return text
    .replace(/```[\s\S]*?```/g, " [code omitted] ")
    .replace(/`([^`]{40,})`/g, " [snippet] ")
    .replace(/\s+/g, " ")
    .trim();
}

function makeQueryBiasedSnippet(
  rawText: string,
  keywords: string[],
  maxChars = 155
): string {
  const clean = stripCodeFences(rawText);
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
    if (/fail|error|bug|fix|test|pass|loop|stuck|issue|verify|submit|because|instead/.test(low)) {
      score += 1;
    }
    if (score > bestScore) {
      bestScore = score;
      best = s;
    }
  }
  if (best.length <= maxChars) return best;
  return best.slice(0, maxChars - 1).trimEnd() + "…";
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
  return isError ? "Command exited with error" : "Completed cleanly";
}

function analyzeTrajectory(
  steps: StepItem[],
  flaggedStep?: number | null,
  evidenceSnippet = ""
): BehavioralStep[] {
  const keywords = evidenceSnippet
    .split(/\W+/)
    .filter((w) => w.length >= 4)
    .slice(0, 6);

  // Track exact repeated tool signatures to surface repetitive loops
  const sigCount = new Map<string, number>();

  const raw = steps.map((step, index) => {
    const hasError = step.tool_calls.some((c) => c.is_error || (c.exit_code ?? 0) !== 0);
    let isEdit = false;
    let isTest = false;
    let isFinish = false;
    let isLoopTrigger = false;
    let maxRep = 1;
    let codeChangeSummary = "";
    const touchedFiles: string[] = [];
    let primaryHeadline = "";
    let outcomeNote = "";

    for (const call of step.tool_calls) {
      const f = shortPath(call.target_path);
      if (f) touchedFiles.push(f);
      const n = (sigCount.get(call.command_signature) ?? 0) + 1;
      sigCount.set(call.command_signature, n);
      if (n > maxRep) maxRep = n;
      if (n >= 3) isLoopTrigger = true;

      const cmd = (call.command || "").trim();
      if (call.tool_name === "finish") {
        isFinish = true;
        primaryHeadline = "Submitted final answer & finished";
        outcomeNote = cmd.replace(/^finish:\s*/i, "");
      } else if (call.tool_name === "str_replace_editor") {
        if (cmd.startsWith("str_replace")) {
          isEdit = true;
          codeChangeSummary = summarizeCodeDiff(cmd);
          primaryHeadline = `Edited ${f || "source file"}${codeChangeSummary ? ` (${codeChangeSummary})` : ""}`;
        } else if (cmd.startsWith("create")) {
          isEdit = true;
          primaryHeadline = `Created new file ${f || "file"}`;
        } else {
          primaryHeadline = primaryHeadline || `Inspected ${f || "workspace"}`;
        }
      } else if (call.tool_name === "execute_bash") {
        const firstLine = cmd.split("\n")[0];
        const low = firstLine.toLowerCase();
        if (/pytest|unittest|nosetests|python -m test|tox|cargo test/.test(low)) {
          isTest = true;
          const res = summarizeTestResult(call.output || "", Boolean(call.is_error));
          primaryHeadline = `Ran test suite — ${call.is_error ? "FAILED" : "PASSED"}`;
          outcomeNote = res;
        } else {
          const shortCmd = firstLine.slice(0, 56) + (firstLine.length > 56 ? "…" : "");
          primaryHeadline = primaryHeadline || `Ran shell command: ${shortCmd}`;
          if (call.is_error && call.output) {
            outcomeNote = summarizeTestResult(call.output, true);
          }
        }
      }
    }

    if (isLoopTrigger) {
      primaryHeadline = `Repeated identical action (${maxRep}×) — ${primaryHeadline || "stuck in loop"}`;
    }
    if (!primaryHeadline) {
      primaryHeadline = makeQueryBiasedSnippet(step.content || step.thinking, keywords, 80) || "Planned next step";
    }

    const proseSource = [step.content, outcomeNote, step.thinking].filter(Boolean).join(" ");
    const behaviorSnippet = makeQueryBiasedSnippet(proseSource, keywords, 165);
    const hasCodeOrRaw = step.tool_calls.some((c) => Boolean(c.command || c.output));

    return {
      step,
      index,
      hasError,
      isEdit,
      isTest,
      isFinish,
      isLoopTrigger,
      repeatCount: maxRep,
      hasCodeOrRaw,
      touchedFiles: Array.from(new Set(touchedFiles)),
      codeChangeSummary,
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
    let api = 0.2;
    let roleTag = "Explore";

    if (isFlagged) {
      api = 1.0;
      roleTag = "Flagged evidence";
    } else if (r.isLoopTrigger && r.repeatCount === 3) {
      api = 0.98;
      roleTag = "Loop starts";
    } else if (idx === raw.length - 1 || r.isFinish) {
      api = 0.96;
      roleTag = r.isFinish ? "Submission" : "Final turn";
    } else if (idx === 0) {
      api = 0.92;
      roleTag = "Opening plan";
    } else if (idx === lastTestIdx) {
      api = 0.9;
      roleTag = r.hasError ? "Failing test" : "Final test";
    } else if (idx === firstEditIdx) {
      api = 0.88;
      roleTag = "First edit";
    } else if (idx === lastEditIdx && lastEditIdx !== firstEditIdx) {
      api = 0.85;
      roleTag = "Final edit";
    } else if (idx === firstErrIdx) {
      api = 0.84;
      roleTag = "First error";
    } else if (r.isLoopTrigger) {
      api = 0.62;
      roleTag = `Repeat ${r.repeatCount}×`;
    } else if (r.isEdit) {
      api = 0.6;
      roleTag = "Edit";
    } else if (r.isTest) {
      api = 0.58;
      roleTag = r.hasError ? "Failed test" : "Test run";
    } else if (r.hasError) {
      api = 0.56;
      roleTag = "Error";
    } else if (r.step.stage_hint === "plan" && r.step.content.length > 80) {
      api = 0.48;
      roleTag = "Reasoning";
    }

    return { ...r, api, roleTag };
  });
}

function buildBridgeInfo(hidden: BehavioralStep[]) {
  const edits = hidden.filter((h) => h.isEdit).length;
  const tests = hidden.filter((h) => h.isTest).length;
  const errors = hidden.filter((h) => h.hasError).length;
  const loops = hidden.filter((h) => h.isLoopTrigger).length;
  const views = Math.max(0, hidden.length - edits - tests);
  const files = Array.from(new Set(hidden.flatMap((h) => h.touchedFiles))).slice(0, 3);

  const parts: string[] = [];
  if (views > 0) parts.push(`${views} file/repo read${views === 1 ? "" : "s"}`);
  if (edits > 0) parts.push(`${edits} edit${edits === 1 ? "" : "s"}`);
  if (tests > 0) parts.push(`${tests} test run${tests === 1 ? "" : "s"}`);
  const summary = parts.join(" · ") + (files.length ? ` (${files.join(", ")})` : "");
  return { summary, errors, loops, edits, tests };
}

function highlightKeywords(text: string, snippet: string): React.ReactNode {
  if (!text) return null;
  const tokens = Array.from(
    new Set(
      [
        ...snippet.split(/\W+/).filter((w) => w.length >= 5),
        "AssertionError",
        "FAILED",
        "PASSED",
        "Timeout",
        "StuckInLoop",
      ].slice(0, 8)
    )
  );
  if (tokens.length === 0) return text;
  const escaped = tokens.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const re = new RegExp(`(${escaped.join("|")})`, "gi");
  const parts = text.split(re);
  return parts.map((part, i) =>
    re.test(part) ? (
      <mark key={i} className="evidence-span">
        {part}
      </mark>
    ) : (
      <React.Fragment key={i}>{part}</React.Fragment>
    )
  );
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
      <pre className={`mono-pre ${isError ? "" : "light"}`} style={{ maxHeight: 280 }}>
        {text}
      </pre>
    );
  }

  const start = Math.max(0, anchorIdx - 2);
  const end = Math.min(lines.length, anchorIdx + 5);
  const above = start;
  const below = lines.length - end;

  return (
    <div className="folded-log-box">
      {above > 0 && (
        <button className="folded-log-btn" onClick={() => setShowAll(true)}>
          ··· {above} lines above hidden — click to show full output
        </button>
      )}
      <pre className={`mono-pre ${isError ? "" : "light"}`} style={{ margin: 0, borderRadius: 0 }}>
        {lines.slice(start, end).join("\n")}
      </pre>
      {below > 0 && (
        <button className="folded-log-btn" onClick={() => setShowAll(true)}>
          ··· {below} lines below hidden — click to show full output
        </button>
      )}
    </div>
  );
};

export const FisheyeTraceView: React.FC<Props> = ({
  trace,
  flaggedStep,
  evidenceSnippet = "",
  jumpTargetStep,
  onJumpHandled,
}) => {
  const [zoom, setZoom] = useState<ZoomPreset>("overview");
  const [focusIdx, setFocusIdx] = useState<number>(0);
  const [manualReveals, setManualReveals] = useState<Set<number>>(new Set());
  const [showProblem, setShowProblem] = useState<boolean>(false);

  const items = useMemo(
    () => analyzeTrajectory(trace.steps, flaggedStep, evidenceSnippet),
    [trace.steps, flaggedStep, evidenceSnippet]
  );

  // Default focus = flagged turn (or final turn) so the fisheye opens right on the key moment
  useEffect(() => {
    setManualReveals(new Set());
    setShowProblem(false);
    if (flaggedStep != null) {
      const idx = items.findIndex((it) => it.step.step_number === flaggedStep);
      if (idx >= 0) {
        setFocusIdx(idx);
        return;
      }
    }
    setFocusIdx(Math.max(0, items.length - 1));
  }, [trace.trajectory_id, flaggedStep, items.length]);

  const jumpToStepNumber = (stepNumber: number) => {
    const idx = items.findIndex((it) => it.step.step_number === stepNumber);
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

  // Furnas DOI(x) = API(x) - lambda * distance(x, focus)
  // Plus a local neighborhood boost so neighbors around the focused turn stay legible!
  const doiConfig =
    zoom === "overview"
      ? { threshold: 0.82, neighborRadius: 1 }
      : zoom === "balanced"
      ? { threshold: 0.52, neighborRadius: 2 }
      : { threshold: 0.0, neighborRadius: 999 };

  const blocks = useMemo(() => {
    const result: Array<
      | { kind: "step"; item: BehavioralStep; isFocus: boolean; isNeighbor: boolean }
      | { kind: "gap"; id: string; hidden: BehavioralStep[] }
    > = [];
    let hiddenBuf: BehavioralStep[] = [];

    const flush = () => {
      if (hiddenBuf.length === 0) return;
      result.push({
        kind: "gap",
        id: `${hiddenBuf[0].step.step_number}-${hiddenBuf[hiddenBuf.length - 1].step.step_number}`,
        hidden: hiddenBuf,
      });
      hiddenBuf = [];
    };

    for (const item of items) {
      const dist = Math.abs(item.index - focusIdx);
      const isFocus = dist === 0;
      const isNeighbor = dist > 0 && dist <= doiConfig.neighborRadius;
      const doiScore = item.api + (isFocus ? 1.0 : isNeighbor ? 0.65 : 0);
      const visible =
        doiScore >= doiConfig.threshold || manualReveals.has(item.step.step_number);

      if (visible) {
        flush();
        result.push({ kind: "step", item, isFocus, isNeighbor });
      } else {
        hiddenBuf.push(item);
      }
    }
    flush();
    return result;
  }, [items, focusIdx, doiConfig.threshold, doiConfig.neighborRadius, manualReveals]);

  const storySteps = useMemo(() => {
    const viewed = new Set(items.filter((i) => !i.isEdit && !i.isTest).flatMap((i) => i.touchedFiles)).size;
    const edited = new Set(items.filter((i) => i.isEdit).flatMap((i) => i.touchedFiles)).size;
    const tests = items.filter((i) => i.isTest);
    const loops = items.filter((i) => i.isLoopTrigger).length;
    const outcome =
      trace.reward >= 0.5
        ? "Passed repo eval"
        : trace.stop_reason === "stuck_in_loop"
        ? "Aborted: stuck in loop"
        : trace.stop_reason === "max_iterations"
        ? "Aborted: hit 100-turn limit"
        : trace.stop_reason === "infra_error"
        ? "Aborted: API timeout"
        : "Submitted, failed repo eval";
    const pills = [
      `Read ${viewed || "repo"} file${viewed === 1 ? "" : "s"}`,
      edited > 0 ? `Edited ${edited} file${edited === 1 ? "" : "s"}` : "No edits",
      tests.length > 0
        ? `Ran tests ${tests.length}× (${tests.filter((t) => !t.hasError).length} pass, ${tests.filter((t) => t.hasError).length} fail)`
        : "No test runs",
    ];
    if (loops > 0) pills.push(`Repeated action loop`);
    pills.push(outcome);
    return pills;
  }, [items, trace.reward, trace.stop_reason]);

  const visibleStepCount = blocks.filter((b) => b.kind === "step").length;
  const focusedStepNum = items[focusIdx]?.step.step_number ?? 1;

  const revealInGap = (hidden: BehavioralStep[], onlyDecisions: boolean) => {
    const picks = onlyDecisions ? hidden.filter((h) => h.api >= 0.5) : hidden;
    const target = picks.length > 0 ? picks : hidden;
    setManualReveals((prev) => {
      const next = new Set(prev);
      for (const h of target) next.add(h.step.step_number);
      return next;
    });
  };

  return (
    <div data-testid="fisheye-trace-view">
      {/* Coherent 1-line Behavioral Arc */}
      <div className="story-arc-bar">
        {storySteps.map((s, i) => (
          <React.Fragment key={i}>
            <span className={`story-arc-pill ${i === storySteps.length - 1 ? "outcome" : ""}`}>
              {s}
            </span>
            {i < storySteps.length - 1 && <span className="story-arc-arrow">→</span>}
          </React.Fragment>
        ))}
      </div>

      {/* Optional collapsible GitHub Issue */}
      {trace.problem_statement && (
        <div className="issue-prompt-box">
          <div
            style={{ display: "flex", justifyContent: "space-between", cursor: "pointer", alignItems: "center" }}
            onClick={() => setShowProblem((v) => !v)}
          >
            <strong style={{ fontSize: 12.5 }}>
              GitHub Issue Prompt ({trace.repo ?? trace.task_id})
            </strong>
            <span style={{ fontSize: 12, color: "var(--accent)", fontWeight: 500 }}>
              {showProblem ? "Hide ▲" : "Read issue ▼"}
            </span>
          </div>
          {showProblem && (
            <pre className="mono-pre light" style={{ maxHeight: 220, marginTop: 8 }}>
              {trace.problem_statement}
            </pre>
          )}
        </div>
      )}

      {/* DOI Fisheye Controls */}
      <div className="zoom-control-bar" data-testid="fisheye-zoom-bar">
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span style={{ fontSize: 12, fontWeight: 600, color: "var(--muted)" }}>
            Fisheye detail:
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
              Decisions &amp; edits
            </button>
            <button
              className={`tab-btn ${zoom === "full" ? "active" : ""}`}
              onClick={() => {
                setZoom("full");
                setManualReveals(new Set());
              }}
            >
              All turns ({items.length})
            </button>
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <span className="meta-pill">
            Focus: Turn #{focusedStepNum} · Showing {visibleStepCount} of {items.length}
          </span>
          <span style={{ fontSize: 11.5, color: "var(--muted)" }}>
            Code hidden by default
          </span>
          {manualReveals.size > 0 && (
            <button className="btn-sm" onClick={() => setManualReveals(new Set())}>
              Re-fold gaps
            </button>
          )}
        </div>
      </div>

      {/* Execution Timeline Ribbon */}
      <StageTimelineRibbon
        steps={trace.steps}
        activeStep={focusedStepNum}
        onJumpStep={jumpToStepNumber}
      />

      {/* Fisheye Behavioral Stream */}
      <div className="trace-stream">
        {blocks.map((block) => {
          if (block.kind === "gap") {
            const info = buildBridgeInfo(block.hidden);
            const decisionCount = block.hidden.filter((h) => h.api >= 0.5).length;
            const midItem = block.hidden[Math.floor(block.hidden.length / 2)];
            return (
              <div
                key={`gap-${block.id}`}
                className="trace-gap-bridge"
                data-testid="fisheye-gap-bridge"
              >
                <div className="trace-gap-info">
                  <span className="trace-gap-dots">···</span>
                  <strong>
                    {block.hidden.length} turn{block.hidden.length === 1 ? "" : "s"}
                  </strong>
                  <span className="trace-gap-summary">{info.summary}</span>
                  {info.errors > 0 && (
                    <span className="badge danger">{info.errors} error{info.errors === 1 ? "" : "s"}</span>
                  )}
                  {info.loops > 0 && (
                    <span className="badge warn">↻ repeated</span>
                  )}
                </div>
                <div style={{ display: "flex", gap: 6, flexShrink: 0, flexWrap: "wrap" }}>
                  {decisionCount > 0 && decisionCount < block.hidden.length && (
                    <button
                      className="btn-sm"
                      onClick={() => revealInGap(block.hidden, true)}
                    >
                      + {decisionCount} key step{decisionCount === 1 ? "" : "s"}
                    </button>
                  )}
                  <button
                    className="btn-sm"
                    onClick={() => setFocusIdx(midItem.index)}
                  >
                    Focus middle
                  </button>
                  <button
                    className="btn-sm"
                    onClick={() => revealInGap(block.hidden, false)}
                  >
                    Show all {block.hidden.length}
                  </button>
                </div>
              </div>
            );
          }

          const { item, isFocus, isNeighbor } = block;
          return (
            <BehavioralTurnCard
              key={item.step.step_id}
              item={item}
              isFocus={isFocus}
              isNeighbor={isNeighbor}
              evidenceSnippet={evidenceSnippet}
              onFocus={() => setFocusIdx(item.index)}
            />
          );
        })}
      </div>
    </div>
  );
};

const BehavioralTurnCard: React.FC<{
  item: BehavioralStep;
  isFocus: boolean;
  isNeighbor: boolean;
  evidenceSnippet: string;
  onFocus: () => void;
}> = ({ item, isFocus, isNeighbor, evidenceSnippet, onFocus }) => {
  const [showRawCode, setShowRawCode] = useState(false);
  const [showFullProse, setShowFullProse] = useState(false);
  const { step, roleTag, headline, behaviorSnippet, hasError, isLoopTrigger, hasCodeOrRaw } = item;

  useEffect(() => {
    if (!isFocus) {
      setShowRawCode(false);
      setShowFullProse(false);
    }
  }, [isFocus]);

  const badgeTone =
    roleTag === "Flagged evidence" || isLoopTrigger || hasError
      ? "danger"
      : roleTag === "Submission" || roleTag === "Final test"
      ? "ok"
      : item.api >= 0.85
      ? "info"
      : "";

  return (
    <div
      data-step={step.step_number}
      data-focused={isFocus ? "true" : "false"}
      className={`fisheye-card ${isFocus ? "is-focus" : isNeighbor ? "is-neighbor" : "is-landmark"} ${
        hasError ? "has-error" : ""
      }`}
      onClick={() => {
        if (!isFocus) onFocus();
      }}
    >
      {/* Line 1: Crisp Behavioral Action Headline (always visible, zero code) */}
      <div className="fisheye-card-head">
        <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flex: 1 }}>
          <span className={`turn-num-pill ${isFocus ? "focus-pill" : ""}`}>
            #{step.step_number}
          </span>
          <span className={`badge ${badgeTone}`}>{roleTag}</span>
          <span className="turn-headline">{headline}</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
          {isFocus && <span className="badge info">Focused</span>}
          {!isFocus && (
            <span style={{ fontSize: 11, color: "var(--muted)" }}>Click to focus</span>
          )}
        </div>
      </div>

      {/* Line 2: Google-Style 2-Line Behavioral Snippet (query-biased scent, no code dump) */}
      {behaviorSnippet && (
        <div className="fisheye-snippet">
          {highlightKeywords(
            showFullProse ? stripCodeFences(step.content || step.thinking) : behaviorSnippet,
            evidenceSnippet
          )}
        </div>
      )}

      {/* Focused Turn Extras: Full reasoning + ON-DEMAND Code / Raw Output */}
      {isFocus && (
        <div className="fisheye-focus-footer" onClick={(e) => e.stopPropagation()}>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            {(step.content.length > 170 || step.thinking.length > 100) && (
              <button
                className="btn-sm"
                onClick={() => setShowFullProse((v) => !v)}
              >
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
                  {call.command && (
                    <ContextFoldedOutput text={call.command} isError={false} />
                  )}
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
