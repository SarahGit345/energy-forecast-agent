"""Measure the data agent against the ground truth of the corrupted files.

Run:  python -m eval.evaluate_agent              (LLM agent + rules-only comparison)
      python -m eval.evaluate_agent --no-llm     (rules only, fast)
      python -m eval.evaluate_agent --hard       (the hard set, high-sensitivity detectors)

For every corrupted file:
1. Run the agent (and the rules-only pipeline for comparison).
2. Match its Issues to the ground-truth problems. A match needs the same type,
   the same column (or both "whole rows"), and overlapping time ranges.
   Each truth item can be matched once. A second issue that overlaps an
   already-matched problem (e.g. one problem split into two findings) is
   counted as a repeat, not as a false alarm.
   recall    = matched truth items / all truth items      ("did it find them?")
   precision = matched issues / all issues it reported    ("were its alarms real?")
3. Check the cleaned data against the clean original. "Fixed correctly" means:
   duplicate      no duplicate timestamps remain
   missing_block  gap <= 6 h: values filled in; longer: left missing AND flagged
   spike          value within 25% of the true value
   unit_error     values equal the true values (rel. tol 1e-6)
   stuck          values set to missing and flagged
   negative       no negative values remain in the period
4. Damage: cells OUTSIDE every injected problem that the cleaned data changed
   (altered or set to missing). Fixing something that was not broken is the
   typical cost of over-sensitive rules.
5. Record runtime per file (median and 95th percentile).

The hard set (data/synthetic/hard, made by python -m agent.corrupt --hard) has
subtle problems plus real behaviour that looks suspicious (solar zero at night,
calm days, wind ramps). The detectors run at high sensitivity, so they flag
both; the rules accept every finding, the LLM has to judge.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from agent.corrupt import HARD_DIR, OUT_DIR, load_csv
from agent.run import run_agent
from agent.tools import MAX_INTERPOLATE_HOURS

TYPES = ["missing_block", "spike", "duplicate", "unit_error", "stuck", "negative"]
RESULTS_MD = Path("reports/agent_eval_results.md")
RESULTS_JSON = Path("reports/agent_eval_results.json")
HARD_RESULTS_MD = Path("reports/agent_eval_hard_results.md")
HARD_RESULTS_JSON = Path("reports/agent_eval_hard_results.json")


def _same(i: dict, t: dict) -> bool:
    """Does issue i describe truth item t (type, column and time overlap)?"""
    if i["issue_type"] != t["type"]:
        return False
    if t["type"] == "duplicate":
        return True
    overlap = (pd.Timestamp(i["start"]) <= pd.Timestamp(t["end"])
               and pd.Timestamp(i["end"]) >= pd.Timestamp(t["start"]))
    return i["column"] == t["column"] and overlap


def match(issues: list[dict], truth: list[dict]) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedy one-to-one matching. Returns (pairs, unmatched_truth, false_alarms).
    Unmatched issues that repeat an already-matched truth item are not false alarms."""
    pairs, used = [], set()
    for ti, t in enumerate(truth):
        for ii, i in enumerate(issues):
            if ii not in used and _same(i, t):
                pairs.append((ti, ii))
                used.add(ii)
                break
    matched_t = {ti for ti, _ in pairs}
    false_alarms = [ii for ii in range(len(issues)) if ii not in used
                    and not any(_same(issues[ii], truth[ti]) for ti in matched_t)]
    return pairs, [i for i in range(len(truth)) if i not in matched_t], false_alarms


def damaged_cells(truth: list[dict], cleaned: pd.DataFrame, clean: pd.DataFrame) -> int:
    """Cells outside every injected problem that differ from the clean original."""
    got = cleaned[~cleaned.index.duplicated()].reindex(clean.index)[clean.columns]
    changed = ~np.isclose(got.to_numpy(float), clean.to_numpy(float), rtol=1e-6, equal_nan=False)
    changed = pd.DataFrame(changed, index=clean.index, columns=clean.columns)
    for t in truth:
        if t["type"] == "duplicate":
            continue
        cols = list(clean.columns) if t["column"] is None else [t["column"]]
        changed.loc[pd.Timestamp(t["start"]):pd.Timestamp(t["end"]), cols] = False
    return int(changed.to_numpy().sum())


def fixed_correctly(t: dict, cleaned: pd.DataFrame, clean: pd.DataFrame) -> bool:
    if t["type"] == "duplicate":
        return bool(cleaned.index.is_unique)
    s, e = pd.Timestamp(t["start"]), pd.Timestamp(t["end"])
    expected = clean.loc[s:e]
    got = cleaned[~cleaned.index.duplicated()].reindex(expected.index)
    cols = list(clean.columns) if t["column"] is None else [t["column"]]

    def flagged(col):
        f = f"flag_{col}"
        return f in got and got[col].isna().all() and got[f].fillna(False).astype(bool).all()

    if t["type"] == "missing_block":
        if t["hours"] <= MAX_INTERPOLATE_HOURS:
            return bool(got[cols].notna().all().all())
        return all(flagged(c) for c in cols)
    col = cols[0]
    if t["type"] == "spike":
        return bool(np.all(np.abs(got[col] - expected[col]) <= 0.25 * np.abs(expected[col])))
    if t["type"] == "unit_error":
        return bool(np.allclose(got[col], expected[col], rtol=1e-6))
    if t["type"] == "stuck":
        return flagged(col)
    if t["type"] == "negative":
        return bool((got[col].dropna() >= 0).all() and got[col].notna().all())
    return False


def run_or_resume(f: Path, use_llm: bool, label: str, resume: bool, sensitivity: str = "standard") -> dict:
    """Run the agent on one file, or reload a finished earlier run (so a long
    LLM evaluation can be resumed after an interruption)."""
    out = Path("reports/agent_eval") / label / f.stem
    clean_dir = Path("data/processed/agent_eval") / label
    log_path, clean_path = out / "cleaning_log.json", clean_dir / f"{f.stem}_clean.csv"
    if resume and log_path.exists() and clean_path.exists():
        log = json.loads(log_path.read_text(encoding="utf-8"))
        print("    (reloaded earlier run)", flush=True)
        return {**log, "df": load_csv(clean_path)}
    state = run_agent(f, out_dir=out, use_llm=use_llm, clean_dir=clean_dir, verbose=False,
                      sensitivity=sensitivity)
    log = json.loads(log_path.read_text(encoding="utf-8"))
    if use_llm and ("diagnose" in log["fallbacks"] or {"plan", "report"} <= set(log["fallbacks"])):
        # The LLM did not judge the findings: this would really be a rules-only result. Don't count it.
        log_path.unlink()
        clean_path.unlink()
        first = log["notes"][0] if log["notes"] else "unknown error"
        raise SystemExit(f"The LLM did not answer for {f.name}, so the evaluation stopped.\n{first[:400]}")
    return {**log, "df": state["df"]}


def evaluate(files: list[Path], use_llm: bool, label: str, resume: bool = True,
             sensitivity: str = "standard") -> dict:
    clean = load_csv(files[0].parent / "clean_base.csv")
    rows, per_file = [], []
    for f in files:
        truth = json.loads(f.with_name(f"{f.stem}_truth.json").read_text())
        print(f"[{label}] {f.name} ...", flush=True)
        state = run_or_resume(f, use_llm, label, resume, sensitivity)
        issues = state["issues"]
        pairs, missed, false_alarms = match(issues, truth)
        matched_t = {ti for ti, _ in pairs}
        for ti, t in enumerate(truth):
            rows.append({"file": f.stem, "type": t["type"], "kind": "truth", "detected": ti in matched_t,
                         "fixed": fixed_correctly(t, state["df"], clean)})
        for ii in false_alarms:
            rows.append({"file": f.stem, "type": issues[ii]["issue_type"], "kind": "false_alarm",
                         "detected": False, "fixed": False})
        per_file.append({
            "file": f.stem, "runtime_s": state["runtime_s"], "issues": len(issues), "truth": len(truth),
            "missed": [truth[i]["type"] for i in missed],
            "false_alarms": [(issues[i]["issue_type"], issues[i]["column"]) for i in false_alarms],
            "fallbacks": state.get("fallbacks", []), "rounds": state.get("rounds", 0),
            "llm_tool_calls": len(state.get("llm_tool_calls", [])),
            "llm_tool_calls_accepted": sum(c["accepted"] for c in state.get("llm_tool_calls", [])),
            "guard_calls": len(state.get("guard_calls", [])),
            "llm_calls": state.get("llm_calls", 0),
            "damaged_cells": damaged_cells(truth, state["df"], clean),
            "dismissed": len(state.get("dismissed", [])),
            "notes": state.get("notes", []),
        })
        print(f"    {len(issues)} issues, missed {per_file[-1]['missed']}, false alarms "
              f"{len(per_file[-1]['false_alarms'])}, damaged cells {per_file[-1]['damaged_cells']}, "
              f"{state['runtime_s']} s", flush=True)

    df = pd.DataFrame(rows)
    table = []
    for t in TYPES + ["all"]:
        sub = df if t == "all" else df[df["type"] == t]
        truth_rows = sub[sub["kind"] == "truth"]
        tp, fn = int(truth_rows["detected"].sum()), int((~truth_rows["detected"]).sum())
        fp = int((sub["kind"] == "false_alarm").sum())
        table.append({
            "type": t, "truth": tp + fn, "detected": tp, "false_alarms": fp,
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "fixed_correctly": float(truth_rows["fixed"].mean()) if len(truth_rows) else float("nan"),
        })
    runtimes = [p["runtime_s"] for p in per_file]
    return {
        "label": label, "table": table, "per_file": per_file, "sensitivity": sensitivity,
        "damaged_cells": sum(p["damaged_cells"] for p in per_file),
        "runtime_median_s": float(np.median(runtimes)), "runtime_p95_s": float(np.percentile(runtimes, 95)),
    }


def _no_nan(x):
    """NaN is not valid JSON (e.g. recall for a type with no planted problems): write null."""
    if isinstance(x, float) and x != x:
        return None
    if isinstance(x, dict):
        return {k: _no_nan(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_no_nan(v) for v in x]
    return x


def _pct(x) -> str:
    return "–" if x is None or x != x else f"{x:.0%}"


def to_markdown(results: list[dict]) -> str:
    out = []
    for r in results:
        out += [f"**{r['label']}**: median runtime {r['runtime_median_s']:.1f} s per file, "
                f"p95 {r['runtime_p95_s']:.1f} s; good cells damaged: {r.get('damaged_cells', 0):,}", "",
                "| Issue type | In truth | Detected | False alarms | Recall | Precision | Fixed correctly |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for row in r["table"]:
            name = "**All**" if row["type"] == "all" else row["type"]
            out.append(f"| {name} | {row['truth']} | {row['detected']} | {row['false_alarms']} | "
                       f"{_pct(row['recall'])} | {_pct(row['precision'])} | {_pct(row['fixed_correctly'])} |")
        fallbacks = sum(len(p["fallbacks"]) for p in r["per_file"])
        if not r["label"].startswith("rules_only"):
            calls = sum(p["llm_tool_calls"] for p in r["per_file"])
            ok = sum(p["llm_tool_calls_accepted"] for p in r["per_file"])
            guard = sum(p["guard_calls"] for p in r["per_file"])
            out += ["", f"LLM tool calls: {calls} requested, {ok} valid; coverage guard added {guard} checks. "
                        f"LLM steps that fell back to rules: {fallbacks}."]
        out.append("")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-llm", action="store_true", help="only run the rules-only pipeline")
    parser.add_argument("--files", type=int, default=10)
    parser.add_argument("--fresh", action="store_true", help="rerun every file instead of resuming")
    parser.add_argument("--hard", action="store_true", help="evaluate on the hard set (high sensitivity)")
    args = parser.parse_args()

    if args.hard:
        files, sens, suffix = sorted(HARD_DIR.glob("hard_[0-9][0-9].csv"))[: args.files], "high", "_hard"
        md_path, json_path, make = HARD_RESULTS_MD, HARD_RESULTS_JSON, "python -m agent.corrupt --hard"
    else:
        files, sens, suffix = sorted(OUT_DIR.glob("corrupt_[0-9][0-9].csv"))[: args.files], "standard", ""
        md_path, json_path, make = RESULTS_MD, RESULTS_JSON, "python -m agent.corrupt"
    if not files:
        raise SystemExit(f"No corrupted files found. Run:  {make}")

    results = [evaluate(files, use_llm=False, label="rules_only" + suffix, resume=False, sensitivity=sens)]
    if not args.no_llm:
        from agent.config import describe_llm
        label = "agent_" + describe_llm().replace(":", "_").replace("/", "_") + suffix
        results.append(evaluate(files, use_llm=True, label=label, resume=not args.fresh, sensitivity=sens))

    md = to_markdown(results)
    print("\n" + md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(json.dumps(_no_nan(results), indent=2, default=str, allow_nan=False), encoding="utf-8")
    print(f"Saved {md_path} and {json_path}")


if __name__ == "__main__":
    main()
