"""Run the data-quality agent on one CSV.

Run:  python -m agent.run --file data/synthetic/corrupt_03.csv
      python -m agent.run --file my.csv --no-llm        (rules only, no LLM)

Saves:
- reports/eda_report.md (+ charts in reports/charts/)
- reports/cleaning_log.json
- data/processed/<name>_clean.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from agent.corrupt import load_csv, save_csv
from agent.graph import build_graph, render_markdown


def run_agent(file: Path, out_dir: Path = Path("reports"), use_llm: bool = True,
              llm=None, clean_dir: Path = Path("data/processed"), verbose: bool = True,
              sensitivity: str = "standard") -> dict:
    """Run the full workflow on one file and save its outputs. Returns the final state."""
    from agent import config

    file = Path(file)
    if use_llm and llm is None:
        llm = config.get_llm()
    llm_name = config.describe_llm() if use_llm else "none (rules only)"
    raw = load_csv(file)

    t0 = time.perf_counter()
    graph = build_graph(llm if use_llm else None, out_dir=out_dir, name=file.stem, sensitivity=sensitivity)
    state = graph.invoke({"raw": raw}, config={"recursion_limit": 25})
    state["runtime_s"] = round(time.perf_counter() - t0, 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "eda_report.md"
    report_path.write_text(render_markdown(state, file.as_posix(), llm_name, out_dir), encoding="utf-8")
    (out_dir / "cleaning_log.json").write_text(json.dumps({
        "source": file.as_posix(),
        "llm": llm_name,
        "runtime_s": state["runtime_s"],
        "sensitivity": sensitivity,
        "issues": [i.model_dump() for i in state["issues"]],
        "dismissed": state.get("dismissed", []),
        "log": [e.model_dump() for e in state["log"]],
        "unresolved": [i.id for i in state.get("open_issues", [])],
        "llm_tool_calls": state.get("llm_tool_calls", []),
        "guard_calls": state.get("guard_calls", []),
        "fallbacks": state.get("fallbacks", []),
        "llm_calls": state.get("llm_calls", 0),
        "rounds": state.get("rounds", 0),
        "timings": state.get("timings", {}),
        "notes": state.get("notes", []),
    }, indent=2), encoding="utf-8")
    clean_dir.mkdir(parents=True, exist_ok=True)
    clean_path = clean_dir / f"{file.stem}_clean.csv"
    save_csv(state["df"], clean_path)

    if verbose:
        print(f"Issues found: {len(state['issues'])}, dismissed findings: {len(state.get('dismissed', []))}")
        for i in state["issues"]:
            print(f"  {i.id} {i.issue_type:<13} {str(i.column):<16} {i.start} -> {i.end} ({i.hours} h) [{i.severity}]")
        print(f"Cleaning steps: {sum(e.status == 'applied' for e in state['log'])} applied, "
              f"{sum(e.status != 'applied' for e in state['log'])} skipped/failed")
        print(f"Unresolved: {[i.id for i in state.get('open_issues', [])] or 'none'}")
        print(f"LLM fallbacks: {state.get('fallbacks') or 'none'}; runtime {state['runtime_s']} s")
        print(f"Saved {report_path}, {out_dir / 'cleaning_log.json'} and {clean_path}")
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the data-quality agent on a CSV")
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--out", default=Path("reports"), type=Path)
    parser.add_argument("--no-llm", action="store_true", help="rules only, no LLM")
    parser.add_argument("--clean-dir", default=Path("data/processed"), type=Path,
                        help="where to save the cleaned CSV")
    parser.add_argument("--sensitivity", default="standard", choices=["standard", "high"],
                        help="detector settings; high also flags normal behaviour, so it needs judgement")
    args = parser.parse_args()
    if not args.file.exists():
        raise SystemExit(f"File not found: {args.file}")
    run_agent(args.file, out_dir=args.out, use_llm=not args.no_llm, clean_dir=args.clean_dir,
              sensitivity=args.sensitivity)


if __name__ == "__main__":
    main()
