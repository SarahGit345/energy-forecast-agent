"""Shared test helpers: a small hand-made dataset and a fake LLM."""

import re

import numpy as np
import pandas as pd
import pytest
from langchain_core.messages import AIMessage

from agent.schemas import Decision, Diagnosis, Plan, ReportText, StepChoice


def make_clean(days: int = 30, seed: int = 0) -> pd.DataFrame:
    idx = pd.date_range("2019-01-01", periods=24 * days, freq="h", tz="UTC")
    t = np.arange(len(idx))
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "wind_generation": 12000 + 6000 * np.sin(t / 20) + rng.normal(0, 300, len(t)),
        "load": 55000 + 8000 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 300, len(t)),
        "windspeed_100m": 7 + 2 * np.sin(t / 20) + rng.normal(0, 0.2, len(t)),
        "temperature": 2 + 4 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.3, len(t)),
    }, index=idx)


@pytest.fixture
def clean():
    return make_clean()


@pytest.fixture
def dirty(clean):
    """Known problems at known places."""
    df = clean.copy()
    df.loc["2019-01-05 10:00", "wind_generation"] *= 10          # spike
    df.loc["2019-01-08 00:00":"2019-01-08 03:00", "wind_generation"] *= -1   # negative
    df.loc["2019-01-11 00:00":"2019-01-11 19:00", "load"] = df.loc["2019-01-11 00:00", "load"]  # stuck 20 h
    df.loc["2019-01-15 00:00":"2019-01-16 23:00", "load"] /= 1000  # unit error 48 h
    df.loc["2019-01-19 05:00":"2019-01-19 07:00", "windspeed_100m"] = np.nan  # 3 h NaN gap
    df = df.drop(df.loc["2019-01-22 00:00":"2019-01-22 23:00"].index)        # 24 h of rows removed
    df = pd.concat([df, df.loc[["2019-01-25 12:00"]]]).sort_index(kind="stable")  # duplicate
    return df


class FakeLLM:
    """Stands in for a chat model: answers like a sensible analyst would, without a network.

    tool_calls: what bind_tools(...).invoke returns.
    plan_override: action to use for missing_block in the FIRST plan round (to test refusal + retry).
    fail: if True, every structured call raises (to test fallbacks).
    """

    def __init__(self, tool_calls=None, plan_override=None, fail=False):
        self.tool_calls = tool_calls if tool_calls is not None else []
        self.plan_override = plan_override
        self.fail = fail
        self.calls = []

    def bind_tools(self, schemas):
        llm = self

        class Bound:
            def invoke(self, messages):
                llm.calls.append("tools")
                return AIMessage(content="", tool_calls=[
                    {"name": n, "args": {"column": c}, "id": str(i)} for i, (n, c) in enumerate(llm.tool_calls)])
        return Bound()

    def with_structured_output(self, schema):
        llm = self

        class Structured:
            def invoke(self, messages):
                llm.calls.append(schema.__name__)
                if llm.fail:
                    raise ValueError("model returned invalid JSON")
                return llm._answer(schema, messages[-1].content)
        return Structured()

    def _answer(self, schema, text):
        if schema is Diagnosis:
            decisions = []
            for line in text.splitlines():
                m = re.match(r"(F\d+) \|.*kind=(\w+).*detector guess: (\w+)", line)
                if m:
                    fid, kind, guess = m.groups()
                    real = kind != "often_negative" and guess != "none"
                    decisions.append(Decision(finding_id=fid, is_issue=real,
                                              issue_type=guess if real else None,
                                              severity="high", evidence=f"{kind} found"))
            return Diagnosis(decisions=decisions)
        if schema is Plan:
            retry = "still present" in text
            steps = []
            for line in text.splitlines():
                m = re.match(r"(I\d+) \| (\w+) \|.*\((\d+) h\)", line)
                if not m:
                    continue
                iid, itype, hours = m.group(1), m.group(2), int(m.group(3))
                action = {"duplicate": "drop_duplicates", "spike": "replace_spikes", "unit_error": "rescale_period",
                          "stuck": "null_period", "negative": "clip_negative",
                          "missing_block": "interpolate_gap" if hours <= 6 else "mark_gap"}[itype]
                if itype == "missing_block" and self.plan_override and not retry:
                    action = self.plan_override
                steps.append(StepChoice(issue_id=iid, action=action,
                                        factor=1000.0 if itype == "unit_error" else None, reason="test"))
            return Plan(steps=steps)
        if schema is ReportText:
            return ReportText(overview="Test overview.", observations=["a", "b", "c"])
        raise AssertionError(f"unexpected schema {schema}")
