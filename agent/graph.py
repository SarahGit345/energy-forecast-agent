r"""The data-quality agent as a LangGraph workflow.

    inspect -> diagnose -> plan -> apply --(issues left, first round)--> plan
                                        \--(all fixed, or second round)--> report

Who does what:
- Python tools (agent/tools.py) do all measuring and all changes to the data.
- The LLM makes the judgement calls:
    inspect   chooses which per-column checks to run (native tool calling)
    diagnose  decides which findings are real problems, their type and severity
    plan      picks one cleaning action per issue from a fixed list, with a reason
    report    writes the overview and observations, using only tool outputs
- Guard rails:
    a coverage guard runs any check the LLM skipped (and we count how often);
    every LLM answer must fit a Pydantic schema; the LLM refers to findings
    and issues by ID so it cannot misquote a time range; apply_cleaning refuses
    unsafe steps (e.g. interpolating a 30-hour gap); if an LLM call fails twice,
    a simple rule is used instead and this is recorded in the report.

Run without an LLM (llm=None) to get the "rules only" pipeline, which the
evaluation uses as a comparison.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, TypedDict

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from agent import tools
from agent.schemas import CleaningStep, Diagnosis, Finding, Issue, LogEntry, Plan, ReportText

MAX_PLAN_ROUNDS = 2  # plan -> apply, then at most one more try for what is left
MAX_CHARTS = 8
LLM_BATCH = 20  # findings/issues per LLM call: keeps each request small (local context, free-tier token limits)

ACTION_ORDER = {  # safe order: fix the index first, values next, gaps last
    "drop_duplicates": 0, "reindex_hourly": 1, "rescale_period": 2, "replace_spikes": 3,
    "null_period": 4, "clip_negative": 5, "interpolate_gap": 6, "mark_gap": 7,
}
KINDS_FOR_TYPE = {
    "missing_block": {"index_gap", "nan_run"}, "spike": {"spike"},
    "duplicate": {"duplicate_timestamps"}, "unit_error": {"scale_shift"},
    "stuck": {"stuck"}, "negative": {"negative"},
}


class AgentState(TypedDict, total=False):
    raw: pd.DataFrame                 # the data as loaded (never changed)
    df: pd.DataFrame                  # the data being cleaned
    profile: dict
    findings: list[Finding]
    dismissed: list[dict]             # findings the LLM judged not to be issues
    issues: list[Issue]
    open_issues: list[Issue]          # issues still to fix in this round
    steps: list[CleaningStep]
    log: list[LogEntry]
    rounds: int
    llm_tool_calls: list[dict]        # checks the LLM asked for
    guard_calls: list[dict]           # checks the coverage guard added
    remaining: list[Finding]          # findings still present at the end
    notes: list[str]
    fallbacks: list[str]              # LLM steps that fell back to rules
    llm_calls: int
    report: dict
    timings: dict


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

INSPECT_SYSTEM = """You are a data-quality analyst for hourly energy time series.
Missing hours and duplicate timestamps have already been checked.
Use the tools to run per-column checks:
- find_outliers: sudden upward spikes
- find_scale_shifts: unit errors (e.g. MW written as GW)
- find_stuck_values: a value frozen for many hours
- find_negative: negative values
Call every check that could reveal a problem in each column. Respond only with tool calls."""

DIAGNOSE_SYSTEM = """You review the output of data-quality detectors run on an hourly energy time series and decide which findings are real problems.
Rules:
- Only use what the tool outputs show. Do not invent numbers.
- Return exactly one decision for every finding ID.
- issue_type must be one of: missing_block, spike, duplicate, unit_error, stuck, negative.
- Gaps in the time index and runs of NaN are missing_block.
- Negative values are a problem only for quantities that cannot be negative (generation, load, wind speed). Temperature below zero is normal, so a negative-temperature finding is NOT an issue.
- A finding already marked as a gap is not a new issue.
- severity: high = physically impossible values or longer than 24 h; medium = 6 to 24 h; low = shorter.
- evidence: one short sentence quoting numbers from the finding."""

PLAN_SYSTEM = f"""You choose cleaning actions for confirmed data-quality issues in an hourly energy time series.
Choose exactly one action per issue ID from this fixed list:
- drop_duplicates: for duplicate issues.
- interpolate_gap: for missing_block issues of at most {tools.MAX_INTERPOLATE_HOURS} hours.
- mark_gap: for missing_block issues longer than {tools.MAX_INTERPOLATE_HOURS} hours. Never invent values for long gaps.
- replace_spikes: for spike issues.
- rescale_period: for unit_error issues; set factor to the multiplier stated by the detector (for example 1000).
- null_period: for stuck issues (frozen values cannot be trusted).
- clip_negative: for negative issues.
reason: one line explaining the choice."""

# Added to DIAGNOSE_SYSTEM only with high-sensitivity detectors (hard evaluation).
# General domain knowledge, the kind a senior analyst would tell a junior.
HIGH_SENSITIVITY_NOTE = """
- These detectors are set to be SENSITIVE: they also flag normal behaviour, so many findings are NOT problems. Judge each one.
- Think about what the quantity physically does. Solar generation is zero every night. Wind generation can stay near zero for days when it is calm, and can rise quickly when a storm arrives. Load follows a daily and weekly pattern and rarely changes by more than a few percent in an hour. Temperature and wind speed change gradually.
- Many findings include what the OTHER columns did over the same hours. A real event in wind generation comes with a similar change in wind speed; a data error changes one column only. Use this.
- A value repeated for hours is suspicious for a continuously varying quantity, but normal for a quantity that is legitimately zero for long stretches."""

REPORT_SYSTEM = """You write a short exploratory data analysis of an hourly energy time series that has just been checked and cleaned.
Only state what the tool outputs below show. Every number you mention must appear in them. Do not guess causes.
overview: 2-4 sentences on what the data contains (columns, period, size) and its overall quality.
observations: 3-5 observations about the CLEANED data, e.g. seasonality in the monthly means, the daily profile, and how wind speed relates to wind generation (correlations)."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _finding_line(f: Finding) -> str:
    return (f"{f.id} | tool={f.tool} | kind={f.kind} | column={f.column or 'ALL ROWS'} | "
            f"{f.start} to {f.end} ({f.hours} h) | {f.detail} | detector guess: {f.suggested_type or 'none'}")


def _issue_line(i: Issue, f: Optional[Finding]) -> str:
    return (f"{i.id} | {i.issue_type} | column={i.column or 'ALL ROWS'} | {i.start} to {i.end} "
            f"({i.hours} h) | detector: {f.detail if f else ''} | evidence: {i.evidence}")


def default_action(issue: Issue) -> str:
    """The rule used when there is no LLM (or the LLM fails)."""
    return {
        "duplicate": "drop_duplicates",
        "missing_block": "interpolate_gap" if issue.hours <= tools.MAX_INTERPOLATE_HOURS else "mark_gap",
        "spike": "replace_spikes",
        "unit_error": "rescale_period",
        "stuck": "null_period",
        "negative": "clip_negative",
    }[issue.issue_type]


def _factor_from_detail(detail: str) -> Optional[float]:
    """Parse 'multiplying by 1000 would restore ...' from a scale-shift finding."""
    if "multiplying by " not in detail:
        return None
    try:
        return float(detail.split("multiplying by ")[1].split()[0])
    except ValueError:
        return None


def _overlaps(a_start: str, a_end: str, b_start: str, b_end: str) -> bool:
    return pd.Timestamp(a_start) <= pd.Timestamp(b_end) and pd.Timestamp(a_end) >= pd.Timestamp(b_start)


def still_present(issue: Issue, findings: list[Finding]) -> bool:
    """Is there still an (unflagged) finding of the same kind, column and period?"""
    for f in findings:
        if f.flagged or f.kind not in KINDS_FOR_TYPE[issue.issue_type]:
            continue
        same_col = issue.column is None or f.column is None or f.column == issue.column
        if same_col and (issue.issue_type == "duplicate" or _overlaps(issue.start, issue.end, f.start, f.end)):
            return True
    return False


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

def build_graph(llm: Any = None, out_dir: Path = Path("reports"), name: str = "data",
                sensitivity: str = "standard"):
    """Compile the workflow. llm=None runs the rules-only pipeline.
    sensitivity: detector settings from tools.SENSITIVITY ("standard" or "high")."""
    if sensitivity not in tools.SENSITIVITY:
        raise ValueError(f"sensitivity must be one of {list(tools.SENSITIVITY)}")
    diagnose_system = DIAGNOSE_SYSTEM + (HIGH_SENSITIVITY_NOTE if sensitivity == "high" else "")

    def ask(state: AgentState, schema, system: str, user: str, step: str):
        """One structured LLM call, retried once. Returns None on failure (caller falls back)."""
        if llm is None:
            return None
        for attempt in (1, 2):
            try:
                state["llm_calls"] = state.get("llm_calls", 0) + 1
                return llm.with_structured_output(schema).invoke(
                    [SystemMessage(system), HumanMessage(user)])
            except Exception as err:  # bad JSON, schema mismatch, connection error...
                state["notes"].append(f"{step}: LLM call failed (attempt {attempt}): {type(err).__name__}: {str(err)[:200]}")
        state["fallbacks"].append(step)
        return None

    def timed(node):
        def wrapper(state: AgentState):
            if os.getenv("AGENT_PROGRESS"):  # the web app reads these lines to show live progress
                print(f"[step] {node.__name__}", flush=True)
            t0 = time.perf_counter()
            update = node(state)
            timings = dict(state.get("timings", {}))
            timings[node.__name__] = round(timings.get(node.__name__, 0) + time.perf_counter() - t0, 2)
            update["timings"] = timings
            return update
        wrapper.__name__ = node.__name__
        return wrapper

    # --- 1. inspect -------------------------------------------------------
    def inspect(state: AgentState):
        df = state["raw"]
        state.setdefault("notes", [])
        state.setdefault("fallbacks", [])
        prof = tools.profile(df)
        found = tools.find_missing(df) + tools.find_duplicates(df)
        cols = tools.value_columns(df)

        requested, llm_calls = set(), []
        if llm is not None:
            try:
                state["llm_calls"] = state.get("llm_calls", 0) + 1
                ai = llm.bind_tools(tools.LLM_TOOL_SCHEMAS).invoke([
                    SystemMessage(INSPECT_SYSTEM),
                    HumanMessage(f"Table profile:\n{json.dumps(prof, indent=1)}\n\nColumns you can check: {cols}"),
                ])
                for call in ai.tool_calls:
                    col = (call.get("args") or {}).get("column")
                    ok = call["name"] in tools.COLUMN_TOOLS and col in cols
                    llm_calls.append({"tool": call["name"], "column": col, "accepted": ok})
                    if ok and (call["name"], col) not in requested:
                        requested.add((call["name"], col))
                        found += tools.run_check(call["name"], df, col, sensitivity)
            except Exception as err:
                state["notes"].append(f"inspect: tool-calling failed: {type(err).__name__}: {str(err)[:200]}")
                state["fallbacks"].append("inspect")

        # Coverage guard: run every check the LLM did not ask for.
        guard = []
        for tool_name in tools.COLUMN_TOOLS:
            for col in cols:
                if (tool_name, col) not in requested:
                    guard.append({"tool": tool_name, "column": col})
                    found += tools.run_check(tool_name, df, col, sensitivity)

        for i, f in enumerate(found, start=1):
            f.id = f"F{i}"
        return {"profile": prof, "findings": found, "df": df, "log": [], "rounds": 0,
                "llm_tool_calls": llm_calls, "guard_calls": guard,
                "notes": state["notes"], "fallbacks": state["fallbacks"],
                "llm_calls": state.get("llm_calls", 0)}

    # --- 2. diagnose ------------------------------------------------------
    def diagnose(state: AgentState):
        findings = [f for f in state["findings"] if not f.flagged]
        by_id = {f.id: f for f in findings}
        decisions: dict[str, Any] = {}

        if findings and llm is not None:
            prof = state["profile"]
            header = (f"Dataset: {prof['rows']} rows, {prof['start']} to {prof['end']}, "
                      f"columns: {tools.value_columns(state['raw'])}.\n\nFindings:\n")
            for b in range(0, len(findings), LLM_BATCH):
                batch = findings[b:b + LLM_BATCH]
                todo = list(batch)
                for _ in range(2):  # second pass only for findings the LLM skipped
                    result = ask(state, Diagnosis, diagnose_system,
                                 header + "\n".join(_finding_line(f) for f in todo), "diagnose")
                    if result is None:
                        break
                    for d in result.decisions:
                        if d.finding_id in by_id and d.finding_id not in decisions:
                            decisions[d.finding_id] = d
                    todo = [f for f in batch if f.id not in decisions]
                    if not todo:
                        break
            todo = [f for f in findings if f.id not in decisions]
            if todo and len(todo) < len(findings):
                state["notes"].append(f"diagnose: LLM gave no decision for {[f.id for f in todo]}; "
                                      "treated as not issues")

        issues, dismissed = [], []
        llm_answered = bool(decisions)
        for f in findings:
            d = decisions.get(f.id)
            if d is None and not llm_answered:
                # rules: accept the detector's guess
                is_issue, itype, sev, ev = f.suggested_type is not None, f.suggested_type, "medium", f.detail
            elif d is None:
                is_issue, itype, sev, ev = False, None, "low", "no decision from LLM"
            else:
                is_issue, itype, sev, ev = d.is_issue, d.issue_type or f.suggested_type, d.severity, d.evidence
            if is_issue and itype:
                issues.append(Issue(id=f"I{len(issues) + 1}", finding_id=f.id, issue_type=itype,
                                    column=f.column, start=f.start, end=f.end, hours=f.hours,
                                    severity=sev, evidence=ev))
            else:
                dismissed.append({"finding_id": f.id, "kind": f.kind, "column": f.column,
                                  "detail": f.detail, "reason": ev})
        return {"issues": issues, "open_issues": issues, "dismissed": dismissed,
                "notes": state["notes"], "fallbacks": state["fallbacks"],
                "llm_calls": state.get("llm_calls", 0)}

    # --- 3. plan ----------------------------------------------------------
    def plan(state: AgentState):
        open_issues = state["open_issues"]
        findings = {f.id: f for f in state["findings"]}
        issue_by_id = {i.id: i for i in open_issues}
        chosen: dict[str, tuple[str, Optional[float], str]] = {}

        if open_issues and llm is not None:
            user = "Issues:\n" + "\n".join(_issue_line(i, findings.get(i.finding_id)) for i in open_issues)
            if state.get("rounds", 0) > 0:
                tried = [f"{e.step.issue_id}: {e.step.action} -> {e.status}: {e.message}"
                         for e in state["log"] if e.step.issue_id in issue_by_id]
                user += ("\n\nThese issues were still present after the previous attempt:\n"
                         + "\n".join(tried) + "\nChoose an action that will work.")
            lines = user.split("\n")
            head, issue_lines, tail = lines[0], lines[1:1 + len(open_issues)], lines[1 + len(open_issues):]
            for b in range(0, len(issue_lines), LLM_BATCH):
                part = "\n".join([head, *issue_lines[b:b + LLM_BATCH], *tail])
                result = ask(state, Plan, PLAN_SYSTEM, part, "plan")
                if result is None:
                    break
                for s in result.steps:
                    if s.issue_id in issue_by_id and s.issue_id not in chosen:
                        chosen[s.issue_id] = (s.action, s.factor, s.reason)

        steps = []
        for i in open_issues:
            if i.id in chosen:
                action, factor, reason = chosen[i.id]
            elif llm is not None and chosen:
                state["notes"].append(f"plan: LLM planned no step for {i.id}")
                continue
            else:
                action, factor, reason = default_action(i), None, "rule-based default"
            if action == "rescale_period" and factor is None:
                factor = _factor_from_detail(findings[i.finding_id].detail)
                reason += " (factor taken from the detector)"
            steps.append(CleaningStep(issue_id=i.id, action=action, column=i.column,
                                      start=i.start, end=i.end, factor=factor, reason=reason))
        return {"steps": steps, "notes": state["notes"], "fallbacks": state["fallbacks"],
                "llm_calls": state.get("llm_calls", 0)}

    # --- 4. apply + verify ------------------------------------------------
    def apply(state: AgentState):
        df, log = state["df"], list(state["log"])
        for step in sorted(state["steps"], key=lambda s: ACTION_ORDER[s.action]):
            df, entry = tools.apply_cleaning(df, step)
            log.append(entry)
        after = tools.run_all_checks(df, sensitivity)
        unresolved = [i for i in state["open_issues"] if still_present(i, after)]
        return {"df": df, "log": log, "rounds": state.get("rounds", 0) + 1,
                "open_issues": unresolved, "remaining": [f for f in after if not f.flagged]}

    def after_apply(state: AgentState) -> str:
        return "plan" if state["open_issues"] and state["rounds"] < MAX_PLAN_ROUNDS else "report"

    # --- 5. report --------------------------------------------------------
    def report(state: AgentState):
        raw, df = state["raw"], state["df"]
        patterns = tools.describe_patterns(df)
        prof_after = tools.profile(df)

        charts = []
        for issue in [i for i in state["issues"] if i.issue_type != "duplicate"][:MAX_CHARTS]:
            col = issue.column or tools.value_columns(df)[0]
            start = pd.Timestamp(issue.start) - pd.Timedelta(hours=48)
            end = pd.Timestamp(issue.end) + pd.Timedelta(hours=48)
            path = out_dir / "charts" / f"{name}_{issue.id}.png"
            try:
                tools.plot(df, col, start, end, path, before=raw,
                           title=f"{issue.id}: {issue.issue_type} in {col}")
                charts.append((issue.id, path))
            except (MemoryError, ValueError, OSError) as err:  # a chart must not sink the run
                state["notes"].append(f"report: chart for {issue.id} skipped: {type(err).__name__}: {err}")

        facts = {
            "before": {k: state["profile"][k] for k in ("rows", "start", "end", "duplicate_timestamps", "missing_values")},
            "after": {k: prof_after[k] for k in ("rows", "start", "end", "duplicate_timestamps", "missing_values")},
            "summary_after": prof_after["summary"],
            "issues_by_type": pd.Series([i.issue_type for i in state["issues"]]).value_counts().to_dict()
                              if state["issues"] else {},
            "cleaning_steps_applied": sum(e.status == "applied" for e in state["log"]),
            "patterns": patterns,
        }
        text = ask(state, ReportText, REPORT_SYSTEM, json.dumps(facts, indent=1, default=str), "report")
        if text is None:
            corr = patterns["correlation"]
            text = ReportText(
                overview=(f"{prof_after['rows']} hourly rows from {prof_after['start']} to {prof_after['end']} "
                          f"with columns {tools.value_columns(df)}. {len(state['issues'])} issues were found "
                          f"and {facts['cleaning_steps_applied']} cleaning steps applied."),
                observations=[f"Correlation {k}: {v}" for k, v in list(corr.items())[:4]])
        return {"report": {"text": text, "charts": charts, "facts": facts},
                "notes": state["notes"], "fallbacks": state["fallbacks"],
                "llm_calls": state.get("llm_calls", 0)}

    g = StateGraph(AgentState)
    for node in (inspect, diagnose, plan, apply, report):
        g.add_node(node.__name__, timed(node))
    g.add_edge(START, "inspect")
    g.add_edge("inspect", "diagnose")
    g.add_edge("diagnose", "plan")
    g.add_edge("plan", "apply")
    g.add_conditional_edges("apply", after_apply, {"plan": "plan", "report": "report"})
    g.add_edge("report", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def render_markdown(state: AgentState, source: str, llm_name: str, report_dir: Path) -> str:
    rep, prof = state["report"], state["profile"]
    after = rep["facts"]["after"]
    text: ReportText = rep["text"]
    rel = lambda p: Path(p).resolve().relative_to(report_dir.resolve()).as_posix()  # noqa: E731

    lines = [
        f"# EDA report: `{source}`",
        "",
        f"_Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by the data-quality agent "
        f"(LLM: {llm_name}). "
        + ("The overview and observations were written by the LLM from tool outputs only; "
           if state.get("llm_calls") and "report" not in state.get("fallbacks", []) else "The overview and observations are rule-based templates; ")
        + "all tables come straight from the tools._",
        "",
        "## Overview",
        "",
        text.overview,
        "",
        "| | Before | After |",
        "|---|---:|---:|",
        f"| Rows | {prof['rows']:,} | {after['rows']:,} |",
        f"| Period | {prof['start']} to {prof['end']} | {after['start']} to {after['end']} |",
        f"| Duplicate timestamps | {prof['duplicate_timestamps']} | {after['duplicate_timestamps']} |",
    ]
    for col, n in prof["missing_values"].items():
        lines.append(f"| Missing values: {col} | {n} | {after['missing_values'].get(col, 0)} |")

    lines += ["", "## Issues found", ""]
    if state["issues"]:
        lines += ["| ID | Type | Column | Period (UTC) | Hours | Severity | Evidence |",
                  "|---|---|---|---|---:|---|---|"]
        for i in state["issues"]:
            lines.append(f"| {i.id} | {i.issue_type} | {i.column or 'all rows'} | {i.start} to {i.end} | "
                         f"{i.hours} | {i.severity} | {i.evidence} |")
    else:
        lines.append("No issues found.")
    if state.get("dismissed"):
        lines += ["", "Findings judged **not** to be issues:", ""]
        for d in state["dismissed"]:
            lines.append(f"- {d['finding_id']} ({d['kind']}, {d['column'] or 'all rows'}): {d['detail']}. "
                         f"Reason: {d['reason']}")

    lines += ["", "## Cleaning steps", "",
              "| Issue | Action | Status | Result | Reason |", "|---|---|---|---|---|"]
    for e in state["log"]:
        lines.append(f"| {e.step.issue_id} | {e.step.action}"
                     f"{f' (x{e.step.factor:g})' if e.step.factor else ''} | {e.status} | {e.message} | {e.step.reason} |")

    unresolved = state.get("open_issues", [])
    lines += ["", "## Verification", "",
              (f"After cleaning, all detectors were run again. {len(state['issues']) - len(unresolved)} of "
               f"{len(state['issues'])} issues are resolved.")]
    if unresolved:
        lines.append("Still present: " + ", ".join(f"{i.id} ({i.issue_type})" for i in unresolved))
    flags = [c for c in state["df"].columns if c.startswith("flag_")]
    if flags:
        lines.append(f"Values that were left missing on purpose are marked in: {', '.join(flags)}.")

    if rep["charts"]:
        lines += ["", "## Before and after", ""]
        for issue_id, path in rep["charts"]:
            lines += [f"![{issue_id}]({rel(path)})", ""]

    lines += ["## Observations", ""] + [f"- {o}" for o in text.observations]

    lines += ["", "## How this report was made", "",
              f"- Checks requested by the LLM: {len(state.get('llm_tool_calls', []))}; "
              f"checks added by the coverage guard: {len(state.get('guard_calls', []))}",
              f"- LLM calls: {state.get('llm_calls', 0)}; steps that fell back to rules: "
              f"{', '.join(state.get('fallbacks', [])) or 'none'}",
              f"- Plan/apply rounds: {state.get('rounds', 0)}",
              f"- Seconds per step: {state.get('timings', {})}"]
    if state.get("notes"):
        lines += ["- Notes:"] + [f"  - {n}" for n in state["notes"]]
    return "\n".join(lines) + "\n"
