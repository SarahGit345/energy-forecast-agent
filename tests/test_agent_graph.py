"""The LangGraph workflow end to end, with a fake LLM (no network, no Ollama)."""

from pathlib import Path

from agent.graph import build_graph, render_markdown
from tests.conftest import FakeLLM

EXPECTED_TYPES = {"spike", "negative", "stuck", "unit_error", "missing_block", "duplicate"}


def run(dirty, llm, tmp_path):
    graph = build_graph(llm, out_dir=tmp_path, name="t")
    return graph.invoke({"raw": dirty})


def test_full_workflow_with_fake_llm(dirty, tmp_path):
    llm = FakeLLM(tool_calls=[("find_outliers", "wind_generation"), ("find_negative", "temperature")])
    state = run(dirty, llm, tmp_path)

    assert {i.issue_type for i in state["issues"]} == EXPECTED_TYPES
    assert len(state["issues"]) == 7  # 2 missing blocks + 5 others
    # negative temperature was found by the tool but dismissed by the "LLM"
    assert any(d["kind"] == "often_negative" for d in state["dismissed"])
    assert state["open_issues"] == [] and state["rounds"] == 1
    assert all(e.status == "applied" for e in state["log"])

    df = state["df"]
    assert df.index.is_unique and df.index.is_monotonic_increasing
    assert (df["wind_generation"].dropna() >= 0).all()
    assert df.loc["2019-01-22", "flag_load"].all()  # long gap marked, not invented

    # the LLM's two tool calls were used, the guard ran the other 14
    assert len(state["llm_tool_calls"]) == 2 and len(state["guard_calls"]) == 14
    assert llm.calls == ["tools", "Diagnosis", "Plan", "ReportText"]

    md = render_markdown(state, "t.csv", "fake", tmp_path)
    assert "## Issues found" in md and "7 of 7 issues are resolved" in md
    assert all((tmp_path / "charts").glob("*.png"))


def test_unsafe_plan_is_refused_then_replanned(dirty, tmp_path):
    """The 'LLM' first asks to interpolate every gap; the 24 h gap is refused, then re-planned."""
    llm = FakeLLM(plan_override="interpolate_gap")
    state = run(dirty, llm, tmp_path)
    skipped = [e for e in state["log"] if e.status == "skipped"]
    assert len(skipped) == 1 and "must not be invented" in skipped[0].message
    assert state["rounds"] == 2 and state["open_issues"] == []
    assert llm.calls.count("Plan") == 2


def test_invalid_tool_calls_are_rejected(dirty, tmp_path):
    llm = FakeLLM(tool_calls=[("find_outliers", "no_such_column"), ("delete_everything", "load")])
    state = run(dirty, llm, tmp_path)
    assert [c["accepted"] for c in state["llm_tool_calls"]] == [False, False]
    assert len(state["guard_calls"]) == 16  # guard still ran every check


def test_llm_failure_falls_back_to_rules(dirty, tmp_path):
    state = run(dirty, FakeLLM(fail=True), tmp_path)
    assert set(state["fallbacks"]) == {"diagnose", "plan", "report"}
    assert {i.issue_type for i in state["issues"]} == EXPECTED_TYPES
    assert state["open_issues"] == []


def test_rules_only_mode(dirty, tmp_path):
    state = run(dirty, None, tmp_path)
    assert state.get("llm_calls", 0) == 0
    assert state["open_issues"] == []
    # without an LLM the negative-temperature finding has no type, so it is not an issue
    assert all(i.column != "temperature" for i in state["issues"])
