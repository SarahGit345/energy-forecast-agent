"""Pydantic models: the fixed shapes of everything the agent passes around.

Two kinds of model live here:
- What TOOLS produce (Finding, CleaningStep, LogEntry). Built by Python code.
- What the LLM must return (Diagnosis, Plan, ReportText). These are passed to
  `llm.with_structured_output(...)`, which forces the LLM to answer with JSON
  that fits the schema. Anything that does not fit is rejected by Pydantic, so
  the LLM cannot invent new actions or fields.

Design choice: the LLM never types timestamps or column names. It refers to
findings and issues by ID (e.g. "F3", "I2") and the code fills in the exact
column and time range from the tool output. Small LLMs are bad at copying long
timestamps exactly, and this makes it impossible for them to clean the wrong
period.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

IssueType = Literal["missing_block", "spike", "duplicate", "unit_error", "stuck", "negative"]
Severity = Literal["low", "medium", "high"]
Action = Literal[
    "drop_duplicates",   # keep the first copy of each duplicated timestamp
    "reindex_hourly",    # sort and insert empty rows for missing hours
    "interpolate_gap",   # fill a gap of at most MAX_INTERPOLATE_HOURS by straight lines
    "mark_gap",          # leave values missing and set flag_<column> = True
    "clip_negative",     # set negative values to 0
    "replace_spikes",    # set spike hours to NaN, then interpolate (short only)
    "rescale_period",    # multiply a period by a factor (e.g. 1000 to undo MW->GW)
    "null_period",       # set an untrustworthy period to NaN and flag it (e.g. stuck values)
]


# ---------------------------------------------------------------------------
# Produced by tools
# ---------------------------------------------------------------------------

class Finding(BaseModel):
    """One suspicious thing a detector tool found."""
    id: str
    tool: str
    kind: str                       # e.g. index_gap, nan_run, spike, scale_shift, stuck, negative
    column: Optional[str] = None    # None = whole rows (index problems)
    start: str
    end: str
    hours: int
    detail: str
    suggested_type: Optional[IssueType] = None  # the detector's own guess
    flagged: bool = False           # True if these values were already marked as a gap


class Issue(BaseModel):
    """A confirmed data-quality problem (finding + the LLM's judgement)."""
    id: str
    finding_id: str
    issue_type: IssueType
    column: Optional[str]
    start: str
    end: str
    hours: int
    severity: Severity
    evidence: str


class CleaningStep(BaseModel):
    issue_id: str
    action: Action
    column: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    factor: Optional[float] = None
    reason: str = ""


class LogEntry(BaseModel):
    step: CleaningStep
    status: Literal["applied", "skipped", "failed"]
    message: str
    cells_changed: int = 0


# ---------------------------------------------------------------------------
# Returned by the LLM (structured output)
# ---------------------------------------------------------------------------

class Decision(BaseModel):
    finding_id: str = Field(description="ID of the finding, e.g. F3")
    is_issue: bool = Field(description="True if this is a real data-quality problem")
    issue_type: Optional[IssueType] = Field(default=None, description="Required if is_issue")
    severity: Severity = "medium"
    evidence: str = Field(description="One short sentence, max 20 words, citing the tool numbers")


class Diagnosis(BaseModel):
    decisions: list[Decision]


class StepChoice(BaseModel):
    issue_id: str = Field(description="ID of the issue, e.g. I2")
    action: Action
    factor: Optional[float] = Field(default=None, description="Only for rescale_period")
    reason: str = Field(description="One line, max 20 words")


class Plan(BaseModel):
    steps: list[StepChoice]


class ReportText(BaseModel):
    overview: str = Field(description="2-4 sentences describing the dataset")
    observations: list[str] = Field(description="3-5 observations, each citing numbers from the tool outputs")
