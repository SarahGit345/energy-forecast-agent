"""MCP server: exposes the agent's gap tools to any MCP client (Claude Desktop, Claude Code, an IDE...).

Run it:   python -m mcp_server.server        (talks MCP over stdin/stdout)
          python D:/path/to/project/mcp_server/server.py   (same, from any folder)

Tools:
- detect_gaps(csv_path, max_gap_hours=6)       read-only: missing hours and runs of empty values
- fill_short_gaps(csv_path, max_gap_hours=6)   fills short gaps, marks long ones, writes a new CSV

Errors:
- A bad request (wrong path, missing column, duplicate times...) comes back as a tool error
  whose message says what to fix. The client should not retry it.
- Anything unexpected is logged to stderr here; the client only sees "Error executing tool",
  so internal details (paths, stack traces) never leak to the caller.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

if __package__ in (None, ""):  # started as a file path (python .../mcp_server/server.py), not with -m
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from mcp_server import gaps

log = logging.getLogger("mcp_server")

server = MCPServer(
    "energy-data-cleaning",
    log_level="WARNING",
    instructions=(
        "Data-cleaning tools for hourly energy time series (CSV with a utc_timestamp column). "
        "Call detect_gaps first to see what is missing, then fill_short_gaps to fill gaps of up to "
        "max_gap_hours (at most 6) by linear interpolation. Longer gaps are marked, never invented. "
        "Only files inside the server's data folder can be read."),
)


def _call(fn, **kwargs):
    """Run a gap tool; turn input problems into clear tool errors and log anything unexpected."""
    try:
        return fn(**kwargs)
    except gaps.InputError as err:
        log.info("rejected %s(%s): %s", fn.__name__, kwargs, err)
        raise ToolError(str(err)) from None
    except Exception:
        log.exception("unexpected failure in %s(%s)", fn.__name__, kwargs)
        raise


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True))
def detect_gaps(csv_path: str, max_gap_hours: int = gaps.MAX_INTERPOLATE_HOURS) -> gaps.GapReport:
    """Find gaps in an hourly energy CSV (needs a utc_timestamp column).

    Reports hours absent from the file (missing_rows) and, per column, runs of empty hours
    (column_gaps; an absent hour counts as empty in every column). Each column gap has
    fillable=true if it is at most max_gap_hours long (1-6) and not at the start or end of
    the data. Also counts duplicate timestamps. Changes nothing.
    """
    return _call(gaps.detect_gaps, csv_path=csv_path, max_gap_hours=max_gap_hours)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
def fill_short_gaps(csv_path: str, max_gap_hours: int = gaps.MAX_INTERPOLATE_HOURS) -> gaps.FillReport:
    """Fill short gaps in an hourly energy CSV by linear interpolation and save a cleaned copy.

    Missing hours are first added as empty rows. Gaps of at most max_gap_hours (1-6) with a
    value on both sides are filled; longer gaps and gaps at the edges are left empty and get
    flag_<column> = true. The input file is never changed: the result is written to
    data/processed/mcp/<name>_filled.csv. Fails if the file has duplicate timestamps.
    """
    return _call(gaps.fill_short_gaps, csv_path=csv_path, max_gap_hours=max_gap_hours)


def main() -> None:
    # stdout carries the MCP messages, so all logging must go to stderr
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    server.run()


if __name__ == "__main__":
    main()
