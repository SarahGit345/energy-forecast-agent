"""MCP client with retries: starts the server, calls one tool, and handles failures.

Run it:   python -m mcp_server.client detect_gaps data/synthetic/corrupt_03.csv
          python -m mcp_server.client fill_short_gaps data/synthetic/corrupt_03.csv --max-gap-hours 6

Which failures are retried:
- Transient ones: the server process crashed or closed the connection (ConnectionClosedError),
  or the call took longer than timeout_s (TimeoutError). Each retry starts a fresh server
  process, waiting 0.5 s, then 1 s, then 2 s... (exponential backoff).
- NOT retried: a tool error (bad path, missing column...). The same request would fail the
  same way, so the client returns the error message at once. A missing server command
  (FileNotFoundError) is a setup mistake and is raised at once too.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import anyio
from mcp import Client, ConnectionClosedError
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("mcp_client")

TRANSIENT = (ConnectionClosedError, TimeoutError, ConnectionError)


class ToolCallFailed(RuntimeError):
    """Every attempt failed with a transient error."""

    def __init__(self, message: str, errors: list[str]):
        super().__init__(message)
        self.errors = errors


@dataclass
class ToolResult:
    ok: bool
    data: dict[str, Any] | None = None  # the tool's structured result when ok
    error: str | None = None  # the tool's error message when not ok
    attempts: int = 1
    retried_errors: list[str] = field(default_factory=list)


def server_params() -> StdioServerParameters:
    """How to start the server: this Python, as a module, from the project folder."""
    env = {k: os.environ[k] for k in ("MCP_DATA_DIR",) if k in os.environ}
    return StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"],
                                 cwd=str(ROOT), env=env or None)


def _leaves(err: BaseException) -> list[BaseException]:
    """The real errors inside (possibly nested) exception groups."""
    if isinstance(err, BaseExceptionGroup):
        return [leaf for e in err.exceptions for leaf in _leaves(e)]
    return [err]


def is_transient(err: BaseException) -> bool:
    return any(isinstance(leaf, TRANSIENT) for leaf in _leaves(err))


def _text(result) -> str:
    return " ".join(getattr(block, "text", "") for block in result.content).strip()


async def call_tool(name: str, arguments: dict[str, Any], *,
                    server: Callable[[], Any] = server_params,
                    attempts: int = 3, timeout_s: float = 60.0, backoff_s: float = 0.5,
                    sleep: Callable[[float], Awaitable[None]] = anyio.sleep) -> ToolResult:
    """Call one MCP tool, retrying transient failures with a fresh server each time.

    `server` returns what to connect to: StdioServerParameters (a subprocess, the normal case)
    or, in tests, an MCPServer object to connect in-process.
    """
    errors: list[str] = []
    for attempt in range(1, attempts + 1):
        try:
            with anyio.fail_after(timeout_s):
                async with Client(server()) as client:
                    result = await client.call_tool(name, arguments)
        except Exception as err:  # noqa: BLE001 - sorted into transient / not transient below
            if not is_transient(err):
                raise
            leaf = next(e for e in _leaves(err) if isinstance(e, TRANSIENT))
            errors.append(f"attempt {attempt}: {type(leaf).__name__} {leaf}".strip())
            log.warning("%s failed (%s); %s", name, errors[-1],
                        "retrying" if attempt < attempts else "giving up")
            if attempt < attempts:
                await sleep(backoff_s * 2 ** (attempt - 1))
            continue
        if result.is_error:
            return ToolResult(ok=False, error=_text(result), attempts=attempt, retried_errors=errors)
        return ToolResult(ok=True, data=result.structured_content, attempts=attempt, retried_errors=errors)
    raise ToolCallFailed(f"{name} failed after {attempts} attempts: {errors[-1]}", errors)


def main() -> None:
    parser = argparse.ArgumentParser(description="Call a tool on the energy data-cleaning MCP server")
    parser.add_argument("tool", choices=["detect_gaps", "fill_short_gaps"])
    parser.add_argument("csv_path")
    parser.add_argument("--max-gap-hours", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    result = anyio.run(lambda: call_tool(args.tool, {"csv_path": args.csv_path,
                                                     "max_gap_hours": args.max_gap_hours},
                                         timeout_s=args.timeout))
    if result.ok:
        print(json.dumps(result.data, indent=2))
    else:
        print(f"Tool error: {result.error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
