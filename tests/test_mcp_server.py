"""Tests for the MCP server: input checks, retries, the golden dataset, and the server over stdio."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import anyio
import pandas as pd
import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.server.mcpserver import MCPServer

from mcp_server import gaps, golden
from mcp_server.client import ToolCallFailed, call_tool, server_params
from mcp_server.server import server as mcp_server

CASES = golden.load_cases()
CASE = golden.GOLDEN_DIR / "06_mixed_absent_hour_joins_gap"


def in_process():
    return mcp_server


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """A fresh data folder that the server is allowed to read, with one golden input in it."""
    d = tmp_path / "data"
    (d / "golden").mkdir(parents=True)
    shutil.copyfile(CASE / "input.csv", d / "golden" / "mixed.csv")
    monkeypatch.setenv("MCP_DATA_DIR", str(d))
    return d


# ---------------------------------------------------------------------------
# Input checks (no MCP involved)
# ---------------------------------------------------------------------------

def test_path_outside_data_folder_is_refused(data_dir, tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("utc_timestamp,x\n2019-01-01T00:00:00Z,1\n")
    for bad in (str(secret), "../secret.csv", "golden/../../secret.csv"):
        with pytest.raises(gaps.InputError, match="access denied"):
            gaps.resolve_input(bad)


def test_bad_paths_give_clear_errors(data_dir, monkeypatch):
    (data_dir / "notes.txt").write_text("hello")
    with pytest.raises(gaps.InputError, match="not a CSV"):
        gaps.resolve_input(str(data_dir / "notes.txt"))
    with pytest.raises(gaps.InputError, match="file not found"):
        gaps.resolve_input(str(data_dir / "missing.csv"))
    with pytest.raises(gaps.InputError, match="empty"):
        gaps.resolve_input("  ")
    monkeypatch.setattr(gaps, "MAX_FILE_MB", 0)
    with pytest.raises(gaps.InputError, match="limit"):
        gaps.resolve_input(str(data_dir / "golden" / "mixed.csv"))


@pytest.mark.parametrize("hours", [0, 7, 48])
def test_max_gap_hours_is_capped(hours):
    with pytest.raises(gaps.InputError, match="between 1 and 6"):
        gaps.check_max_gap(hours)


def test_locked_file_is_retried_then_read(tmp_path):
    calls = []

    def flaky_reader(path):
        calls.append(path)
        if len(calls) < 3:
            raise PermissionError("file is open in another program")
        return pd.DataFrame({"a": [1]})

    df = gaps.read_csv_with_retry(tmp_path / "x.csv", attempts=3, delay_s=0, reader=flaky_reader)
    assert len(calls) == 3 and len(df) == 1


def test_locked_file_gives_up_with_clear_error(tmp_path):
    def always_locked(path):
        raise PermissionError("locked")

    with pytest.raises(gaps.InputError, match="locked by another program"):
        gaps.read_csv_with_retry(tmp_path / "x.csv", attempts=2, delay_s=0, reader=always_locked)


def test_other_read_errors_are_not_retried(tmp_path):
    calls = []

    def broken(path):
        calls.append(path)
        raise ValueError("not retryable")

    with pytest.raises(ValueError):
        gaps.read_csv_with_retry(tmp_path / "x.csv", attempts=3, delay_s=0, reader=broken)
    assert len(calls) == 1


def test_fill_never_changes_the_input_and_leaves_no_temp_file(data_dir):
    src = data_dir / "golden" / "mixed.csv"
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    report = gaps.fill_short_gaps(str(src))
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before
    out_dir = data_dir / "processed" / "mcp"
    assert [p.name for p in out_dir.iterdir()] == ["mixed_filled.csv"]
    assert report.output_path == "data/processed/mcp/mixed_filled.csv"


def test_detect_and_fill_agree_on_what_is_fillable(data_dir):
    """A gap that detect_gaps calls fillable must be exactly one that fill_short_gaps fills."""
    src = str(data_dir / "golden" / "mixed.csv")
    detected = gaps.detect_gaps(src)
    filled = gaps.fill_short_gaps(src)
    assert [g for g in detected.column_gaps if g.fillable] == filled.filled
    assert [(g.column, g.start, g.end) for g in detected.column_gaps if not g.fillable] == \
           [(g.column, g.start, g.end) for g in filled.left_missing]


# ---------------------------------------------------------------------------
# Golden dataset (in-process MCP server, same checks as python -m mcp_server.golden)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def golden_results():
    results = anyio.run(golden.run_golden, in_process)
    return {(r.case, r.tool): r for r in results}


def test_golden_dataset_has_cases():
    assert len(CASES) >= 10
    for case in CASES:
        expected = json.loads((case / "expected.json").read_text(encoding="utf-8"))
        assert expected["description"] and set(golden.TOOLS) <= set(expected)


@pytest.mark.parametrize("tool", golden.TOOLS)
@pytest.mark.parametrize("case", [c.name for c in CASES])
def test_golden_case(golden_results, case, tool):
    result = golden_results[(case, tool)]
    assert result.passed, "\n".join(result.problems)


def test_golden_checker_catches_wrong_answers(tmp_path):
    """The checker must fail when the tool's answer differs from the expected one."""
    expected = json.loads((CASE / "expected.json").read_text(encoding="utf-8"))
    env = {"MCP_DATA_DIR": str(tmp_path / "data")}
    (tmp_path / "data").mkdir()
    shutil.copyfile(CASE / "input.csv", tmp_path / "data" / "case.csv")
    with pytest.MonkeyPatch.context() as mp:
        for k, v in env.items():
            mp.setenv(k, v)
        args = {"csv_path": str(tmp_path / "data" / "case.csv")}
        detect = anyio.run(lambda: call_tool("detect_gaps", args, server=in_process))
        fill = anyio.run(lambda: call_tool("fill_short_gaps", args, server=in_process))

    def problems(tool, result, exp):
        return golden.check_result(tool, result, exp, CASE / "input.csv", tmp_path)

    assert problems("detect_gaps", detect, expected["detect_gaps"]) == []
    assert problems("fill_short_gaps", fill, expected["fill_short_gaps"]) == []

    wrong_count = {**expected["detect_gaps"], "rows": 12}
    wrong_value = {**expected["fill_short_gaps"], "values": {"wind_generation": {"2019-01-01T03:00:00Z": 41}}}
    wrong_flags = {**expected["fill_short_gaps"], "flagged": {"load": ["2019-01-01T01:00:00Z"]}}
    expects_error = {"error": "duplicate timestamps"}
    assert problems("detect_gaps", detect, wrong_count)
    assert problems("fill_short_gaps", fill, wrong_value)
    assert problems("fill_short_gaps", fill, wrong_flags)
    assert problems("fill_short_gaps", fill, expects_error)

    # a changed original value in the output must be caught as well
    out = tmp_path / fill.data["output_path"]
    text = out.read_text().replace("2019-01-01T00:00:00Z,10.0", "2019-01-01T00:00:00Z,11.0")
    out.write_text(text)
    assert any("original values changed" in p for p in problems("fill_short_gaps", fill, expected["fill_short_gaps"]))


# ---------------------------------------------------------------------------
# Client: retries and failure handling
# ---------------------------------------------------------------------------

def crashing_server():
    """A 'server' process that exits immediately: the connection closes before any answer."""
    return StdioServerParameters(command=sys.executable, args=["-c", "import sys; sys.exit(3)"])


def test_client_retries_a_crashed_server_then_succeeds(data_dir):
    starts, waits = [], []

    def server():
        starts.append(1)
        return crashing_server() if len(starts) == 1 else mcp_server

    async def fake_sleep(seconds):
        waits.append(seconds)

    args = {"csv_path": str(data_dir / "golden" / "mixed.csv")}
    result = anyio.run(lambda: call_tool("detect_gaps", args, server=server, sleep=fake_sleep, backoff_s=0.5))
    assert result.ok and result.attempts == 2
    assert waits == [0.5]
    assert "ConnectionClosedError" in result.retried_errors[0]


def test_client_gives_up_after_all_attempts(data_dir):
    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)

    with pytest.raises(ToolCallFailed) as err:
        anyio.run(lambda: call_tool("detect_gaps", {"csv_path": "x.csv"}, server=crashing_server,
                                    attempts=3, sleep=fake_sleep, backoff_s=0.5))
    assert len(err.value.errors) == 3
    assert waits == [0.5, 1.0]  # exponential backoff, no wait after the last attempt


def test_client_times_out_a_hanging_tool_and_retries():
    slow = MCPServer("slow", log_level="WARNING")

    @slow.tool()
    async def detect_gaps(csv_path: str) -> str:
        await anyio.sleep(5)
        return "too late"

    async def no_wait(seconds):
        pass

    with pytest.raises(ToolCallFailed) as err:
        anyio.run(lambda: call_tool("detect_gaps", {"csv_path": "x.csv"}, server=lambda: slow,
                                    attempts=2, timeout_s=0.3, sleep=no_wait))
    assert all("TimeoutError" in e for e in err.value.errors) and len(err.value.errors) == 2


def test_client_does_not_retry_a_tool_error(data_dir):
    starts = []

    def server():
        starts.append(1)
        return mcp_server

    result = anyio.run(lambda: call_tool("detect_gaps", {"csv_path": str(data_dir / "missing.csv")}, server=server))
    assert not result.ok and result.attempts == 1 and len(starts) == 1
    assert "file not found" in result.error


def test_client_fails_fast_on_a_setup_error():
    starts = []

    def server():
        starts.append(1)
        return StdioServerParameters(command="this-command-does-not-exist-12345")

    with pytest.raises(OSError):
        anyio.run(lambda: call_tool("detect_gaps", {"csv_path": "x.csv"}, server=server))
    assert len(starts) == 1


def test_unexpected_crash_is_hidden_from_the_client(data_dir, monkeypatch):
    def boom(**kwargs):
        raise RuntimeError(r"secret internal detail C:\Users\someone")

    monkeypatch.setattr(gaps, "detect_gaps", boom)
    result = anyio.run(lambda: call_tool("detect_gaps", {"csv_path": "golden/mixed.csv"}, server=in_process))
    assert not result.ok and "secret" not in result.error


# ---------------------------------------------------------------------------
# The real server over stdio
# ---------------------------------------------------------------------------

def test_server_lists_exactly_the_two_tools():
    async def listing():
        async with Client(mcp_server) as client:
            return (await client.list_tools()).tools

    tools = {t.name: t for t in anyio.run(listing)}
    assert set(tools) == {"detect_gaps", "fill_short_gaps"}
    assert tools["detect_gaps"].annotations.read_only_hint is True
    assert tools["fill_short_gaps"].annotations.destructive_hint is False


def test_end_to_end_over_stdio(data_dir):
    """Start the server as a subprocess, exactly as an MCP client app would."""
    args = {"csv_path": str(data_dir / "golden" / "mixed.csv")}
    result = anyio.run(lambda: call_tool("fill_short_gaps", args, server=server_params, timeout_s=120))
    assert result.ok, result.error
    assert result.data["values_filled"] == 3 and result.data["values_left_missing"] == 9
    assert Path(data_dir.parent / result.data["output_path"]).is_file()
