"""Golden-dataset evaluation: run every hand-made case through the MCP server and compare.

Run it:   python -m mcp_server.golden                 (real server over stdio, as a client would)
          python -m mcp_server.golden --in-process    (faster, same checks; used by pytest)

Each folder in tests/golden/gaps/ has an input.csv and an expected.json written by hand.
The expected answers were worked out on paper, not produced by this code, so a passing case
means the tools agree with an independent answer.

For fill_short_gaps, the cleaned CSV itself is checked too:
- every value listed in "values" was filled with exactly that number
- every original value is unchanged
- an empty cell remains only where flag_<column> is true, and every flagged cell is empty
- the output has exactly one row per hour
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import anyio
import pandas as pd

from mcp_server.client import ToolResult, call_tool, server_params

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "tests" / "golden" / "gaps"
REPORT = ROOT / "reports" / "mcp_golden_results.md"
TOOLS = ("detect_gaps", "fill_short_gaps")
DETECT_KEYS = ("rows", "expected_rows", "duplicate_timestamps", "missing_rows", "column_gaps")
FILL_KEYS = ("rows_added", "values_filled", "values_left_missing", "left_missing")


@dataclass
class CaseResult:
    case: str
    tool: str
    problems: list[str] = field(default_factory=list)
    attempts: int = 1

    @property
    def passed(self) -> bool:
        return not self.problems


def load_cases(golden_dir: Path = GOLDEN_DIR) -> list[Path]:
    return sorted(d for d in golden_dir.iterdir() if (d / "expected.json").is_file())


def _read_input(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df.pop("utc_timestamp"), utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return df


def check_fill_output(input_csv: Path, output_csv: Path, expected: dict) -> list[str]:
    """Compare the cleaned CSV with the input and the expected filled values and flags."""
    problems = []
    src, out = _read_input(input_csv), _read_input(output_csv)
    value_cols = [c for c in src.columns if c in out.columns]

    hours = pd.to_datetime(out.index, utc=True)
    if not (hours.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        problems.append("output is not exactly one row per hour")

    for col, cells in expected.get("values", {}).items():
        for ts, want in cells.items():
            got = out.at[ts, col] if ts in out.index else float("nan")
            if not (isinstance(got, (int, float)) and math.isclose(got, want, abs_tol=1e-9)):
                problems.append(f"{col} at {ts}: expected {want}, got {got}")

    src_unique = src[~src.index.duplicated()]
    for col in value_cols:
        original = src_unique[col].dropna()
        changed = [ts for ts, v in original.items() if not math.isclose(out.at[ts, col], v, abs_tol=1e-9)]
        if changed:
            problems.append(f"{col}: original values changed at {changed[:3]}")

        flag = out[f"flag_{col}"].fillna(False).astype(bool) if f"flag_{col}" in out else pd.Series(False, out.index)
        flagged = set(flag[flag].index)
        want_flagged = set(expected.get("flagged", {}).get(col, []))
        if flagged != want_flagged:
            problems.append(f"{col}: flagged {sorted(flagged)}, expected {sorted(want_flagged)}")
        empty = set(out.index[out[col].isna()])
        if empty != flagged:
            problems.append(f"{col}: empty cells {sorted(empty - flagged)} are not flagged, "
                            f"or flagged cells {sorted(flagged - empty)} are not empty")
    return problems


def check_result(tool: str, result: ToolResult, expected: dict, input_csv: Path, data_parent: Path) -> list[str]:
    """Compare one tool result with its expected answer."""
    if "error" in expected:
        if result.ok:
            return [f"expected an error containing {expected['error']!r}, but the call succeeded"]
        if expected["error"] not in (result.error or ""):
            return [f"expected an error containing {expected['error']!r}, got {result.error!r}"]
        return []
    if not result.ok:
        return [f"unexpected error: {result.error}"]

    keys = DETECT_KEYS if tool == "detect_gaps" else FILL_KEYS
    problems = [f"{k}: expected {expected[k]!r}, got {result.data.get(k)!r}"
                for k in keys if k in expected and result.data.get(k) != expected[k]]
    if tool == "fill_short_gaps":
        output_csv = data_parent / result.data["output_path"]
        if not output_csv.is_file():
            return problems + [f"output file {result.data['output_path']} was not written"]
        problems += check_fill_output(input_csv, output_csv, expected)
    return problems


async def run_golden(server=server_params, golden_dir: Path = GOLDEN_DIR) -> list[CaseResult]:
    """Copy each case into a temporary data folder, call both tools, and check the answers.

    The server may only read files inside its data folder, so the run points MCP_DATA_DIR at a
    fresh temporary folder: the repository is never written to.
    """
    results = []
    old_env = os.environ.get("MCP_DATA_DIR")
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "data"
        os.environ["MCP_DATA_DIR"] = str(data_dir)
        try:
            for case in load_cases(golden_dir):
                expected = json.loads((case / "expected.json").read_text(encoding="utf-8"))
                target = data_dir / "golden" / f"{case.name}.csv"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(case / "input.csv", target)
                args = {"csv_path": str(target), **expected.get("args", {})}
                for tool in TOOLS:
                    res = await call_tool(tool, args, server=server, timeout_s=60)
                    problems = check_result(tool, res, expected[tool], case / "input.csv", data_dir.parent)
                    results.append(CaseResult(case.name, tool, problems, res.attempts))
        finally:
            if old_env is None:
                os.environ.pop("MCP_DATA_DIR", None)
            else:
                os.environ["MCP_DATA_DIR"] = old_env
    return results


def to_markdown(results: list[CaseResult], mode: str) -> str:
    passed = sum(r.passed for r in results)
    lines = [f"**MCP golden-dataset evaluation** ({mode}): {passed} of {len(results)} checks passed, "
             f"{len({r.case for r in results})} cases.", "",
             "| Case | detect_gaps | fill_short_gaps |", "|---|---|---|"]
    by_case: dict[str, dict[str, CaseResult]] = {}
    for r in results:
        by_case.setdefault(r.case, {})[r.tool] = r
    for case, tools in by_case.items():
        cells = ["pass" if tools[t].passed else "FAIL: " + "; ".join(tools[t].problems)[:200] for t in TOOLS]
        lines.append(f"| {case} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the golden-dataset cases through the MCP server")
    parser.add_argument("--in-process", action="store_true", help="connect in-process instead of over stdio")
    args = parser.parse_args()
    if args.in_process:
        from mcp_server.server import server as mcp_server
        server, mode = (lambda: mcp_server), "in-process"
    else:
        server, mode = server_params, "stdio subprocess"

    results = anyio.run(run_golden, server)
    text = to_markdown(results, mode)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {REPORT.relative_to(ROOT)}")
    sys.exit(0 if all(r.passed for r in results) else 1)


if __name__ == "__main__":
    main()
