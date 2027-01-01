# Energy Forecast Agent

[![tests](https://github.com/SarahGit345/energy-forecast-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/SarahGit345/energy-forecast-agent/actions/workflows/tests.yml)

**Live demo:** https://energy-forecast-agent.onrender.com (free server: the first visit after a quiet spell takes about a minute to wake up)

Two connected pieces in one repo:

1. **A day-ahead wind generation forecaster for Germany.** XGBoost on public grid and weather data, measured against simple baselines.
2. **An LLM data-quality agent.** It takes a raw hourly energy CSV, finds problems (gaps, spikes, duplicates, unit errors, stuck values, negative generation) with whitelisted tools, plans and applies fixes, checks the result and writes an EDA report. It runs on a free local model (Ollama) by default.
3. **An MCP server** that exposes the agent's gap tools (detect gaps, fill short gaps) to any MCP client, with input checks, retries and a golden-dataset evaluation in CI.

> **Honest scope.** The data is public and historical (2015 to Sept 2020). The forecaster uses *actual* weather (ERA5 reanalysis) as a stand-in for weather forecasts, so its accuracy is optimistic. Nothing here is a trading strategy.

## Results at a glance

**Forecast**, test period Jan to Sep 2020 (6,576 hours), trained on 2015 to 2019:

| Model | MAE (MW) | RMSE (MW) | nMAE, % of capacity | nMAE, % of mean gen. | MAE vs persistence |
|---|---:|---:|---:|---:|---:|
| XGBoost | 1,839 | 2,416 | 3.6% | 13.0% | -79% |
| Persistence (48 h) | 8,784 | 11,449 | 17.4% | 62.0% | +0% |
| Seasonal naive (1 week) | 9,636 | 12,761 | 19.1% | 68.0% | +10% |
| XGBoost, no weather | 7,844 | 9,925 | 15.5% | 55.3% | -11% |

The two XGBoost rows bracket what a real system could do. With perfect weather (an upper bound), it is 79% better than persistence. With no weather at all (a lower bound), it is 11% better. A real day-ahead model would use weather *forecasts* and land in between.

**Forecast ranges** (P10 to P90, should contain the actual value in 80% of hours), same test period:

| Model | Coverage of P10-P90 (target 80%) | Average range width (MW) | Pinball loss (MW) |
|---|---:|---:|---:|
| XGBoost | 79.8% | 5,741 | 570 |
| XGBoost, no weather | 86.2% | 27,151 | 2,404 |
| Persistence (48 h) | 78.5% | 23,476 | 2,722 |

With weather, the range is honest (79.8% coverage against an 80% target) and four times narrower than the persistence range. See [Forecast ranges](#forecast-ranges).

**Data agent**, 10 synthetically corrupted files with 84 known problems. The LLM agent (local `qwen3:8b`) detected **83 (99% recall, 100% precision)** and fixed 98% correctly, at about 11 minutes per file on a laptop CPU. A rules-only version scored 100% in 2 seconds; see [Agent evaluation](#agent-evaluation) for why.

## Architecture

```mermaid
flowchart LR
    R[OPSD generation CSV<br/>+ Open-Meteo ERA5 weather] --> L[data_loader<br/>merge, hourly index]
    L --> F[Feature builder<br/>lags >= 48 h, rolling, calendar, weather]
    F --> M[Models<br/>baselines vs XGBoost]
    M --> E[Evaluation<br/>MAE, RMSE, nMAE, charts]
    E --> DB[(SQLite<br/>forecasts, metrics)]
    DB --> D[Streamlit dashboard]
    L --> S[Synthetic corruption<br/>+ ground-truth log]
    S --> A[Data agent<br/>LangGraph + whitelisted tools]
    A --> C[Clean CSV + flags]
    A --> REP[EDA report .md<br/>+ before/after charts]
    A --> EV[Agent evaluation<br/>recall, precision, fixed]
```

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env                    # pick the LLM; default is local Ollama

# Data: put time_series_60min_singleindex.csv from OPSD
# (https://data.open-power-system-data.org/time_series/) in data\raw\, then:
python -m forecast.weather_download       # ERA5 weather from Open-Meteo (free, no key)
python -m forecast.data_loader            # merge and print data facts
python -m forecast.train                  # train + evaluate (charts, SQLite)
python -m agent.corrupt                   # 10 corrupted files + ground truth
python -m agent.run --file data/synthetic/corrupt_03.csv   # run the agent
python -m eval.evaluate_agent             # score the agent
python -m streamlit run app/dashboard.py  # demo UI
python -m pytest -q                       # tests (no data or LLM needed)
```

For the agent, install [Ollama](https://ollama.com) and pull a model (`ollama pull qwen3:8b`). Or set `LLM_PROVIDER=openai` / `anthropic` and an API key in `.env`. Keys are only read from `.env`, which git ignores. On a 16 GB laptop, set `OLLAMA_KEEP_ALIVE=0` and `OLLAMA_NUM_CTX=4096` in `.env`, and close memory-heavy apps such as Chrome; otherwise the 8B model may fail to load. The agent then falls back to rules and records this in its report, and the evaluation stops rather than count such a run.

## Web app (React + Node)

Besides the Streamlit dashboard, there is a small web app in [web/](web/): a **React** frontend ([web/client/src](web/client/src)) and a **Node/Express** backend ([web/server/app.js](web/server/app.js)). The backend reads forecasts and metrics from the same SQLite database. When you click "Run agent", it starts the Python agent (`python -m agent.run`) as a separate process with a fixed list of arguments, so nothing typed in the browser can become a command. Only one agent run at a time is allowed, because the laptop can only hold one LLM in memory.

It has four pages: **Home** (what the project does, key results, a live preview chart), **Forecast** (a dashboard: period presets, model toggles, actual-vs-forecast chart, error by hour of day, model leaderboard), **Data agent** (pick a sample or drag in a CSV, watch the five graph steps run live, then browse issues, cleaning steps, before/after charts and the report) and **How it works** (the key ideas and the agent evaluation). Results are read live from the saved metrics and evaluation files.

**Online demo:** live at https://energy-forecast-agent.onrender.com. It runs with Docker on Render's free plan (AWS EC2 also works), using Groq's free LLM tier for the AI agent. See [DEPLOY.md](DEPLOY.md).

```powershell
cd web
npm install
npm run build      # build the React app once
npm start          # open http://localhost:3001
npm test           # backend tests (no Python or LLM needed)
```

For development with live reload, run `npm start` in one terminal and `npm run dev` in another, then open http://localhost:5173.

## Data

| Source | What | Period |
|---|---|---|
| [Open Power System Data](https://data.open-power-system-data.org/time_series/), time series 2020-10-06 | `DE_wind_generation_actual`, `DE_load_actual_entsoe_transparency`, `DE_wind_capacity` | 2015 to 2020-09-30 |
| [Open-Meteo archive](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 reanalysis) | wind speed at 100 m and 10 m, 2 m temperature; average of 11 points across German wind regions, 2 of them offshore | 2015 to 2020-09-30 |

**Why not the OPSD weather package?** Its latest version (2020-09-16) has no wind speed at all, and the older version with `windspeed_10m` ends in 2016. That would leave only two years overlapping the generation data.

Facts from the merged data: 50,400 hourly rows, no duplicate or missing timestamps, and 74 missing generation hours (all in 2016). `wind_capacity` is missing for all of 2020, so 2020 uses the last 2019 value (50,452 MW). Installed capacity is public and changes slowly, so it is known at forecast time.

## Forecasting

**Horizon.** A day-ahead bid is placed around noon on day D for every hour of day D+1. Following the spec, every target hour is treated as 24 to 47 hours ahead. So the newest generation value any feature may use is **48 hours old**. This is slightly conservative and also covers publication delays.

**Features** ([forecast/features.py](forecast/features.py)):
- past generation: lags at 48, 72 and 168 h, plus rolling 24 h and 168 h mean and standard deviation. These are computed on `y.shift(48)`, so they never see anything newer than t-48.
- calendar: hour, day of week, month, German public holiday.
- weather for the target hour: wind speed at 100 m, its cube, wind speed at 10 m, temperature. The power in the wind is ½ρAv³. Real turbines only follow v³ below their rated speed, then output is flat, as the power curve below shows. The tree model gets both v and v³ and learns that S-shape.
- installed capacity, forward-filled. Forward-fill only copies past values, so it cannot leak the future.

**Split by time, never shuffled:** train 2015 to 2018, validate 2019, test Jan to Sep 2020. A random split would put hours from the same windy day in both train and test, and the score would look better than any real forecast. Tests check that the splits don't overlap, and that changing any generation value from t-47 onward leaves the features at t unchanged.

**Baselines:** *persistence*, the same hour 48 h earlier (the newest value we may use), and *seasonal naive*, the same hour one week earlier. A model is only worth deploying if it beats these.

**Model:** XGBoost. A small grid (`max_depth` 4/6/8 × `learning_rate` 0.03/0.1) with early stopping, scored on the 2019 validation year only. Then a refit on 2015 to 2019 and one prediction of 2020. The best setting was depth 4, learning rate 0.1, 46 trees. LightGBM would be an equally good choice; a linear model on v, v², v³ would be a simpler alternative.

**Metrics:** MAE (average miss, in MW), RMSE (punishes big misses, which cost a trader the most in imbalance charges) and nMAE. nMAE here means MAE divided by the **mean installed capacity**, the industry convention, which lets you compare years and countries. MAE divided by mean generation is also shown.

| | |
|---|---|
| ![Error by hour and month](reports/forecast_error_by_hour_month.png) | ![Feature importance](reports/forecast_feature_importance.png) |
| ![Sample weeks](reports/forecast_sample_weeks.png) | ![Power curve](reports/forecast_power_curve.png) |

What the charts show:
- **Wind speed dominates.** It provides 84% of the gain; capacity 7%, wind speed cubed 5%.
- **Errors are largest in winter** (Jan to Mar, about 2,100 to 2,400 MW), when output is highest and most variable.
- **The model flattens out at about 40 GW in the windy week**, while actual output reached 46 GW. Tree models can't predict beyond the range of their training targets.
- **The model without weather stays close to the average.** Two days ahead, past generation says little about tomorrow's wind.

### Forecast ranges

A single number hides how unsure the forecast is. [forecast/quantiles.py](forecast/quantiles.py) also predicts **P10, P50 and P90**: actual output should be below P10 in 10% of hours and below P90 in 90%, so the P10-P90 range should contain it 80% of the time. That share is called **coverage**. A trader could use the range to size a position, or to decide how much flexible capacity to keep in reserve.

- **Model:** XGBoost with the quantile (pinball) loss learns all three quantiles in one model, using the same features and settings as the point model.
- **Calibration:** raw quantile models are often overconfident. On 2019, the raw XGBoost range caught 76.5% of hours instead of 80%, and the no-weather one only 63.1%. *Conformal calibration* measures on 2019 how far actual values fall outside the range and widens it just enough to reach 80% there: by 160 MW per side with weather, and 2,732 MW without. 2020 played no part in this choice. Without calibration, 2020 coverage would have been 75.8% and 67.1%. An alternative is to fit a normal distribution to the errors; conformal calibration needs no assumption about their shape.
- **Baseline:** persistence plus the 10th, 50th and 90th percentiles of its 2019 errors.
- **Scores:** coverage, average width, and pinball loss. Pinball loss charges under-forecasts at the P90 nine times more than over-forecasts, so it rewards a range that is both narrow and honest.

![Forecast ranges](reports/forecast_intervals.png)

**What it shows:** with weather, the range is 5.7 GW wide on average and follows the actual output closely. Without weather, the model has almost no information two days ahead, so its range covers most of the possible output (27 GW wide). It over-covers 2020 (86% instead of 80%), so its range is wider than it needs to be. Average output was the same in 2019 and 2020 (about 14.1 GW), so this isn't simply a calmer year; a calibration fitted on one year carries that much uncertainty. The no-weather pinball loss is only 12% below persistence, the same small gain the point forecast shows.

The ranges are stored in a SQLite table `forecast_intervals`, so you can check coverage by month with SQL (`store.INTERVAL_COVERAGE_BY_MONTH_SQL`).

### Example SQL

Forecasts and metrics are stored in SQLite (`data/processed/forecasts.sqlite`, see [forecast/store.py](forecast/store.py)). Average error by month:

```sql
SELECT substr(utc_timestamp, 1, 7)                AS month,
       model,
       ROUND(AVG(ABS(forecast_mw - actual_mw)), 0) AS mae_mw,
       COUNT(*)                                   AS hours
FROM forecasts
WHERE actual_mw IS NOT NULL AND forecast_mw IS NOT NULL
GROUP BY month, model
ORDER BY month, mae_mw;
```

| month | XGBoost | XGBoost, no weather | Persistence | Seasonal naive |
|---|---:|---:|---:|---:|
| 2020-01 | 2,108 | 10,366 | 10,982 | 14,827 |
| 2020-02 | 2,363 | 13,835 | 12,054 | 12,737 |
| 2020-03 | 2,355 | 9,190 | 10,884 | 13,630 |
| 2020-04 | 1,714 | 7,109 | 9,092 | 9,322 |
| 2020-05 | 1,605 | 5,424 | 7,909 | 7,280 |
| 2020-06 | 1,542 | 5,418 | 6,219 | 5,557 |
| 2020-07 | 1,513 | 7,008 | 7,084 | 8,570 |
| 2020-08 | 1,750 | 6,540 | 7,213 | 7,590 |
| 2020-09 | 1,619 | 5,927 | 7,726 | 7,192 |

## Data agent

```
inspect -> diagnose -> plan -> apply --(issues left, first round)--> plan
                                     \--(all fixed, or second round)--> report
```

| Step | Who | What |
|---|---|---|
| inspect | LLM + tools | Missing-hour and duplicate checks always run. The LLM picks per-column checks by **native tool calling**. A coverage guard then runs any check it skipped, and how often this happens is counted. |
| diagnose | LLM | For every finding: real problem or not, issue type, severity, one-line evidence (Pydantic structured output). |
| plan | LLM | One action per issue from a fixed list, with a reason. |
| apply | tools | Applies the steps in a safe order, then re-runs every detector to confirm each issue is gone. Anything left goes back to `plan` once. |
| report | LLM + tools | The LLM writes the overview and 3 to 5 observations from tool outputs only. Tables and before/after charts come straight from the tools. |

**Why it cannot run arbitrary code.** The LLM never writes code. It can only (a) ask for one of four detector functions on a named column, and (b) pick an action from a fixed `Literal` list: `drop_duplicates`, `reindex_hourly`, `interpolate_gap`, `mark_gap`, `clip_negative`, `replace_spikes`, `rescale_period`, `null_period`. Pydantic rejects anything else. The LLM refers to findings and issues by ID (`F3`, `I2`) and the code fills in the exact column and time range, so it cannot misquote a period. `apply_cleaning` checks every request and refuses unsafe ones. For example, it never interpolates a gap longer than 6 hours: long gaps are left missing and marked in a `flag_<column>` column. If an LLM call fails twice, a simple rule takes over and the report records it.

**Detector thresholds** were calibrated on the clean 2019 data ([agent/tools.py](agent/tools.py)):
- spikes: score = (value − median of the 3 h either side) / typical hour-to-hour change. Clean data reaches at most 6.2, injected spikes at least 88, so the threshold is 15.
- unit errors: clean wind never falls below 0.04× its 3-week median, while a MW→GW error gives about 0.001×, so the threshold is 0.02×.
- stuck values: clean data never repeats a value for more than 2 hours, so the threshold is 12 hours.

**Synthetic corruption** ([agent/corrupt.py](agent/corrupt.py)) breaks the clean 2019 data in known ways: missing blocks of 1 to 48 h (rows removed or NaN), spikes ×5 to 20, duplicate timestamps, a ÷1000 unit error over 1 to 7 days, stuck values for 12 to 48 h, and negative generation. Each change is logged to a JSON file, which serves as the ground truth.

### Agent evaluation

Ten corrupted copies of 2019 contain **84 known problems**. Each file was run through the full LLM agent (Ollama `qwen3:8b`, on a CPU-only laptop) and, for comparison, through the same pipeline without an LLM (`--no-llm`: the detectors' own guesses plus fixed rules). Run `python -m eval.evaluate_agent`.

**LLM agent (qwen3:8b)**: median 649 s per file, 95th percentile 749 s

| Issue type | In truth | Detected | False alarms | Recall | Precision | Fixed correctly |
|---|---:|---:|---:|---:|---:|---:|
| missing_block | 17 | 17 | 0 | 100% | 100% | 94% |
| spike | 22 | 22 | 0 | 100% | 100% | 100% |
| duplicate | 10 | 10 | 0 | 100% | 100% | 100% |
| unit_error | 7 | 7 | 0 | 100% | 100% | 100% |
| stuck | 17 | 16 | 0 | 94% | 100% | 94% |
| negative | 11 | 11 | 0 | 100% | 100% | 100% |
| **All** | **84** | **83** | **0** | **99%** | **100%** | **98%** |

**Rules only (no LLM)**: median 2.2 s per file. 84 of 84 detected, 0 false alarms, 100% fixed correctly.

What happened in the LLM runs:
- **The one miss** (`corrupt_02`): the detector correctly reported "temperature stuck at 14.6 for 26 hours", but the LLM judged it not to be a problem, so it was never cleaned.
- **The one imperfect fix** (`corrupt_07`): for a 5-hour temperature gap, the LLM chose `mark_gap` instead of `interpolate_gap`. That is safe (nothing was invented), but it doesn't follow the "fill gaps of up to 6 h" rule.
- **Every finding of "temperature below zero" was correctly dismissed.**
- **Tool calling:** the LLM requested 140 checks, all valid. The coverage guard added 20: 16 in one file where Ollama crashed while loading the model, and 4 the LLM skipped. One LLM step in total fell back to rules.

**How to read this.** On clear-cut synthetic problems, the fixed rules are as good as or better than the LLM, and 300 times faster. The LLM lost two points by second-guessing correct detector output. That is the main lesson. In this design, the detectors do the reliable work and the LLM adds judgement, a plan with reasons, and a readable report, at the cost of time and some risk. That risk is why every LLM decision is constrained to IDs and a fixed action list, and checked afterwards. A larger model, or showing the LLM the detector's own suggested type more forcefully, would probably close the gap. Messier real data is where the judgement should pay off, and that is untested here (see Limitations).

Example output: [reports/eda_report.md](reports/eda_report.md) (agent run on `corrupt_03`).

### Hard evaluation: where judgement matters

The test above is too easy to show what an LLM adds, because fixed rules already catch everything. Real data-quality work looks different: a sensitive detector raises many alarms, and most of them turn out to be normal behaviour. The hard set recreates that (`python -m agent.corrupt --hard`, then `python -m eval.evaluate_agent --hard`).

- **Subtle problems:** spikes of only 2.5-4×, values frozen for only 6-10 hours, and a decimal-point slip (one column divided by 10 for 1-3 days), plus a missing block and duplicates. 10 files, 64 problems.
- **Real decoys, not invented ones:** a solar generation column, which is zero every night and so looks like a frozen sensor. Real calm days in wind generation look like a unit error, and real wind ramps look like spikes.
- **High-sensitivity detectors** (lower thresholds) catch the subtle problems but also flag the decoys. Each finding now carries context: what the other columns did over the same hours.
- **Rules only** accept every finding. **The LLM** must judge each one, with a short note on how each quantity behaves physically (solar is zero at night, a real wind event comes with a change in wind speed).
- **New score, damage:** good values outside every injected problem that a pipeline changed anyway.

**Results: all 10 files (64 problems).** LLM: Groq `openai/gpt-oss-120b`. The run took two days because of Groq's free daily token limit; it resumed from the saved files, and no LLM step fell back to rules.

| | Recall | Precision | False alarms | Fixed correctly | Good values damaged | Time per file (median) |
|---|---:|---:|---:|---:|---:|---:|
| Rules only | 100% | 8% | 765 | 95% | 6,963 | 8.4 s |
| LLM agent | 95% | 22% | 213 | 92% | 2,195 | 218 s |

By type (LLM agent vs rules): stuck values 14 of 14 found, false alarms 250 → 66; spikes 22 of 24, false alarms 269 → 26; unit errors 5 of 6, false alarms 246 → 121.

**What this shows:**
- **Judgement cuts false alarms by 72% and damage by 68%.** The LLM dismissed most wind ramps (269 → 26) and, in most files, the "frozen" solar nights. With rules only, those would all have been "cleaned", destroying good data.
- **It costs some recall.** The LLM dismissed 3 of 64 real problems (two spikes, one unit error), while the rules caught all 64.
- **It is not consistent.** In 8 files it accepted at most 5 solar nights as frozen sensors; in two files (`hard_06`, `hard_10`) it accepted 24-25 each, although the prompt says solar is zero at night. The same model with the same instructions, at temperature 0, judged the same pattern differently. A simple rule ("a zero run in a solar column at night is normal") would remove this case, which shows that clear-cut physical facts belong in code, not in the prompt.
- **Calm days remain its weak spot.** The LLM accepted 121 false unit errors, at least 104 of them in wind generation (the rules accepted all 246), although the context showed that wind speed had fallen too. Output follows wind speed cubed (0.45³ ≈ 0.09), so a 0.10× drop in output with a 0.45× drop in speed is a calm day, not a unit error. The model didn't make that link.
- **Neither pipeline is good enough alone.** A 22% precision still needs a human to review. This is the honest case for an LLM here: it is a much better first filter than fixed rules, not a replacement for an analyst.

**Interim vs final.** After the first 5 files, the reduction looked like about 80% (precision 29%). Files 6-10 were harder for the LLM, mainly because of the two solar files above, so the final figure is lower. The interim figure appeared in an earlier version of this README, so both are given here.

The design was fixed before the full run, and nothing was tuned on its results. One bug was fixed after a one-file trial: the context showed meaningless ratios (e.g. "temperature −12.6×") for columns whose normal level is near zero, so those columns are now left out of the context.

## MCP server: the gap tools for any AI client

[mcp_server/](mcp_server/) exposes two of the agent's cleaning tools through the **Model Context Protocol (MCP)**, the standard way for AI apps (Claude Desktop, Claude Code, IDEs) to call outside tools. Any MCP client can then use them, not just this project's agent. They reuse the agent's own `find_missing` and `apply_cleaning`, so both clean data the same way.

| Tool | What it does |
|---|---|
| `detect_gaps(csv_path, max_gap_hours=6)` | Read-only. Reports hours absent from the file, runs of empty hours per column (marked `fillable` if short and not at an edge), and duplicate timestamps. |
| `fill_short_gaps(csv_path, max_gap_hours=6)` | Adds missing hours as empty rows, fills gaps of up to `max_gap_hours` by linear interpolation, and marks longer or edge gaps with `flag_<column>`. Writes `data/processed/mcp/<name>_filled.csv`; the input is never changed. |

```powershell
python -m mcp_server.client detect_gaps data/synthetic/corrupt_03.csv      # call a tool from the command line
python -m mcp_server.golden                                              # golden-dataset evaluation
```

To use it from Claude Code (or any MCP client), register the server with the project's Python and the full path to the server file, so it works from any folder:

```powershell
claude mcp add energy-data -- D:\cobblestone\.venv\Scripts\python.exe D:\cobblestone\mcp_server\server.py
```

**Failure handling**, each piece tested in [tests/test_mcp_server.py](tests/test_mcp_server.py):
- **Bad requests fail fast with a message that says what to fix.** This covers a path outside the data folder, a file that isn't a CSV, a missing `utc_timestamp` column, unreadable or non-hourly timestamps, duplicate timestamps, and `max_gap_hours` outside 1-6. They come back as MCP tool errors and are never retried, since the same request would fail again.
- **Transient failures are retried.** The client ([mcp_server/client.py](mcp_server/client.py)) retries a crashed server (connection closed) or a call that exceeds its timeout, up to 3 attempts with exponential backoff (0.5 s, 1 s), starting a fresh server each time. On the server, a file briefly locked by another program (common on Windows) is re-read up to 3 times.
- **Setup errors are not retried**, e.g. the server command doesn't exist.
- **Unexpected crashes stay hidden from the client.** They are logged on the server; the client sees only a generic error, so no internal paths or stack traces leak out.
- **Output is written atomically**, to a temporary file that is then renamed, so a crash never leaves a half-written CSV.
- **Access is limited to one folder.** The server reads and writes only inside its data folder (`MCP_DATA_DIR`, default `data/`).

**Golden dataset.** [tests/golden/gaps/](tests/golden/gaps/) holds 13 small hand-made CSVs, each with an `expected.json` worked out by hand, not generated by the code. They cover a clean file, missing rows, a 6-hour gap (filled, because the limit is inclusive) and a 7-hour gap (marked), gaps at the edges, and an absent hour that joins empty values into one long gap. They also cover unsorted rows, duplicates, a missing timestamp column, unreadable and half-hourly timestamps, a custom `max_gap_hours`, and `+01:00` offsets.

For each filled file, the evaluation checks every filled value, that no original value changed, and that an empty cell remains exactly where a flag is set. pytest runs the cases in-process, and CI runs them again against the real server over stdio. Result: **26 of 26 checks pass** (13 cases × 2 tools). Tests that feed the checker wrong answers confirm it catches them.

## Limitations

- **Historical data.** It ends in September 2020; the market and installed capacity have changed since then.
- **Actual weather instead of forecasts.** The XGBoost numbers are an upper bound. Day-ahead wind forecasts have errors, which grow with the horizon.
- **Country-average weather.** A plain mean of 11 points; weighting each point by the capacity installed near it would be better.
- **Trees can't extrapolate.** As installed capacity grows, predicting the *capacity factor* (generation ÷ capacity) would handle growth better.
- **Easy synthetic problems.** They are clear-cut, and the thresholds were tuned on this same data. The perfect detection scores show the tools work as designed, not that they would catch every real-world problem. Subtle drifts or small spikes would be harder.
- **Ranges are calibrated on one year.** The conformal widening is a single number for all hours, set on 2019. The range doesn't widen on days that are harder to forecast; a model of the error size per hour (e.g. per wind-speed level) would fix that. Nothing here is a trading strategy.

## Future work

- Train and evaluate on archived weather *forecasts* (e.g. ECMWF or ICON) instead of reanalysis.
- Ranges that adapt to the day (conditional conformal calibration), and full probabilistic scores such as CRPS.
- Add day-ahead and imbalance prices to measure the cost of forecast errors in euros.
- Predict the capacity factor and weight the weather points by installed capacity.
- Harder synthetic problems (drifts, small spikes, partial unit errors) and a held-out set for the agent.

## Project structure

```
forecast/   data_loader, weather_download, features, baselines, train, evaluate, quantiles, store, style
agent/      config (LLM factory), schemas (Pydantic), tools (whitelisted), graph (LangGraph), corrupt, run
eval/       evaluate_agent
mcp_server/ gaps (tool logic), server (MCP), client (retries), golden (golden-dataset evaluation)
app/        dashboard (Streamlit)
web/        React frontend (client/) + Node/Express backend (server/)
tests/      pytest: features and leakage, split, metrics, SQLite, corruption, tools, graph with a fake LLM, dashboard, MCP server + golden cases
reports/    charts, results tables, example EDA report
```

## License

The code is released under the [MIT License](LICENSE). The data comes from Open Power System Data and Open-Meteo (ERA5) under their own licences and is not included in this repository, apart from the small synthetic samples and saved results.
