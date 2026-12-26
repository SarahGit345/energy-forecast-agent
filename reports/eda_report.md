# EDA report: `data/synthetic/corrupt_03.csv`

_Generated 2026-12-10 07:38 UTC by the data-quality agent (LLM: ollama:qwen3:8b). The overview and observations were written by the LLM from tool outputs only; all tables come straight from the tools._

## Overview

The data contains hourly records from 2019-01-01 to 2019-12-31 with four columns: wind_generation, load, windspeed_100m, and temperature. After cleaning, there are 8760 rows, with no missing values in the original timestamps but some missing data in the variables. The overall quality is improved with duplicates removed and missing values addressed.

| | Before | After |
|---|---:|---:|
| Rows | 8,743 | 8,760 |
| Period | 2019-01-01T00:00:00Z to 2019-12-31T23:00:00Z | 2019-01-01T00:00:00Z to 2019-12-31T23:00:00Z |
| Duplicate timestamps | 2 | 0 |
| Missing values: wind_generation | 0 | 19 |
| Missing values: load | 0 | 57 |
| Missing values: windspeed_100m | 47 | 66 |
| Missing values: temperature | 0 | 19 |

## Issues found

| ID | Type | Column | Period (UTC) | Hours | Severity | Evidence |
|---|---|---|---|---:|---|---|
| I1 | missing_block | all rows | 2019-02-23T09:00:00Z to 2019-02-24T03:00:00Z | 19 | high | 19 hourly rows are absent from the time index |
| I2 | missing_block | windspeed_100m | 2019-04-04T02:00:00Z to 2019-04-06T00:00:00Z | 47 | high | 47 consecutive NaN values |
| I3 | duplicate | all rows | 2019-11-09T17:00:00Z to 2019-12-13T16:00:00Z | 2 | medium | 2 timestamps appear twice (identical copies): 2019-11-09T17:00:00Z, 2019-12-13T16:00:00Z |
| I4 | spike | wind_generation | 2019-04-15T17:00:00Z to 2019-04-15T17:00:00Z | 1 | high | value 282,861.6 vs neighbour median 19,937.5 (14.2x, score 306, threshold 15) |
| I5 | stuck | load | 2019-03-20T17:00:00Z to 2019-03-22T06:00:00Z | 38 | high | value 66,845.000 repeated for 38 consecutive hours (min_run 12) |
| I6 | negative | wind_generation | 2019-08-06T10:00:00Z to 2019-08-06T13:00:00Z | 4 | high | 4 negative values, minimum -11,377.0 |

Findings judged **not** to be issues:

- F7 (often_negative, temperature): 264 negative hours (3.0% of values), minimum -5.42; a column this often negative is probably a quantity that can be negative. Reason: a column this often negative is probably a quantity that can be negative

## Cleaning steps

| Issue | Action | Status | Result | Reason |
|---|---|---|---|---|
| I3 | drop_duplicates | applied | dropped 2 duplicate rows (kept first copy) | Duplicate timestamps identified, should be dropped. |
| I4 | replace_spikes | applied | replaced 1 spike values by interpolation | Spike detected with high score, should be replaced. |
| I5 | null_period | applied | set 38 untrustworthy values to NaN and flagged them | Stuck values detected, should be marked as null. |
| I6 | clip_negative | applied | set 4 negative values to 0 | Negative values detected, should be clipped to zero. |
| I1 | mark_gap | applied | left 76 values missing and set flag_* = True | Missing block longer than 6 hours, should be marked as gap. |
| I2 | mark_gap | applied | left 47 values missing and set flag_* = True | Missing block longer than 6 hours, should be marked as gap. |

## Verification

After cleaning, all detectors were run again. 6 of 6 issues are resolved.
Values that were left missing on purpose are marked in: flag_load, flag_wind_generation, flag_windspeed_100m, flag_temperature.

## Before and after

![I1](charts/corrupt_03_I1.png)

![I2](charts/corrupt_03_I2.png)

![I4](charts/corrupt_03_I4.png)

![I5](charts/corrupt_03_I5.png)

![I6](charts/corrupt_03_I6.png)

## Observations

- Wind generation shows strong positive correlation (0.97) with windspeed_100m, indicating a clear relationship between wind speed and generation.
- Monthly means for wind generation peak in March (21831.3) and December (20405.1), while load is highest in January (61597.1) and November (58467.6).
- Load has a daily pattern with the lowest value at 1 AM (44293.6) and highest at 10 AM (63878.1), suggesting higher demand during the day.
- Temperature has a weak negative correlation (-0.25) with windspeed_100m, indicating that higher temperatures are associated with lower wind speeds.
- There are 19 missing values in wind_generation, 57 in load, 66 in windspeed_100m, and 19 in temperature after cleaning.

## How this report was made

- Checks requested by the LLM: 16; checks added by the coverage guard: 0
- LLM calls: 4; steps that fell back to rules: none
- Plan/apply rounds: 1
- Seconds per step: {'inspect': 135.52, 'diagnose': 142.28, 'plan': 97.82, 'apply': 0.21, 'report': 235.89}
