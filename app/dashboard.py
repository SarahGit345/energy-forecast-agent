"""Streamlit demo: forecast explorer and the data-quality agent.

Run:  python -m streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # so `forecast` and `agent` import when run by streamlit

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from forecast import store  # noqa: E402
from forecast.style import MODEL_COLORS, MODEL_LABELS  # noqa: E402

st.set_page_config(page_title="Energy Forecast Agent", layout="wide")
st.title("Energy Forecast Agent")
st.caption("Day-ahead wind generation forecasts for Germany, and an LLM agent that cleans energy time series. "
           "Historical public data (OPSD + ERA5); not a trading strategy.")

forecast_tab, agent_tab = st.tabs(["Forecast", "Data agent"])


# ---------------------------------------------------------------------------
# Forecast tab
# ---------------------------------------------------------------------------

@st.cache_data
def load_forecasts(db_path: str) -> pd.DataFrame:
    conn = store.connect(Path(db_path))
    df = store.query(conn, "SELECT utc_timestamp, model, actual_mw, forecast_mw FROM forecasts")
    conn.close()
    df["utc_timestamp"] = pd.to_datetime(df["utc_timestamp"], utc=True)
    return df


with forecast_tab:
    db = ROOT / store.DB_PATH
    data = load_forecasts(str(db)) if db.exists() else pd.DataFrame()
    if data.empty:
        st.info("No forecasts yet. Run `python -m forecast.train` first.")
    else:
        wide = data.pivot(index="utc_timestamp", columns="model", values="forecast_mw")
        wide.insert(0, "actual", data.groupby("utc_timestamp")["actual_mw"].first())
        lo, hi = wide.index.min().date(), wide.index.max().date()

        c1, c2 = st.columns([2, 3])
        with c1:
            start, end = st.date_input("Date range (test period, 2020)", value=(pd.Timestamp("2020-02-10").date(),
                                       pd.Timestamp("2020-02-24").date()), min_value=lo, max_value=hi)
        models = [m for m in ["xgboost", "xgboost_no_weather", "persistence", "seasonal_naive"] if m in wide]
        with c2:
            chosen = st.multiselect("Models", models, default=["xgboost", "persistence"],
                                    format_func=lambda m: MODEL_LABELS[m])

        view = wide.loc[str(start):str(end)]
        cols = ["actual"] + chosen
        chart = (view[cols] / 1000).rename(columns=MODEL_LABELS)
        st.subheader("Actual vs forecast (GW)")
        st.line_chart(chart, color=[MODEL_COLORS[c] for c in cols], height=380)

        st.subheader("Error in the selected range")
        rows = []
        for m in chosen:
            err = view[m] - view["actual"]
            rows.append({"Model": MODEL_LABELS[m], "MAE (MW)": err.abs().mean(),
                         "RMSE (MW)": (err ** 2).mean() ** 0.5, "Mean error / bias (MW)": err.mean()})
        if rows:
            st.dataframe(pd.DataFrame(rows).set_index("Model").round(0), width="stretch")
            daily = pd.DataFrame({MODEL_LABELS[m]: (view[m] - view["actual"]).abs() for m in chosen})
            daily = daily.resample("D").mean()
            st.caption("Daily mean absolute error (MW)")
            st.bar_chart(daily, color=[MODEL_COLORS[m] for m in chosen], height=260, stack=False)


# ---------------------------------------------------------------------------
# Data agent tab
# ---------------------------------------------------------------------------

with agent_tab:
    st.write("Upload an hourly CSV with a `utc_timestamp` column, or pick one of the corrupted samples. "
             "The agent finds problems with whitelisted tools, plans fixes, applies them, checks the "
             "result and writes a report. It never runs code written by the LLM.")
    samples = sorted((ROOT / "data/synthetic").glob("corrupt_[0-9][0-9].csv"))
    c1, c2 = st.columns(2)
    with c1:
        upload = st.file_uploader("CSV file", type="csv")
    with c2:
        sample = st.selectbox("...or a sample", [None] + samples,
                              format_func=lambda p: "(none)" if p is None else p.name)
        use_llm = st.toggle("Use the LLM (slow on CPU; off = rules only)", value=True)

    if st.button("Run agent", type="primary", disabled=upload is None and sample is None):
        from agent.run import run_agent

        if upload is not None:
            path = Path(tempfile.mkdtemp()) / upload.name
            path.write_bytes(upload.getvalue())
        else:
            path = sample
        out = ROOT / "reports/dashboard_run"
        with st.spinner("Running the agent..."):
            try:
                st.session_state["agent"] = (run_agent(path, out_dir=out, use_llm=use_llm, verbose=False), out)
            except Exception as err:  # show the problem instead of a stack trace
                st.error(f"The agent failed: {err}")

    if "agent" in st.session_state:
        state, out = st.session_state["agent"]
        issues, log = state["issues"], state["log"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Issues found", len(issues))
        m2.metric("Steps applied", sum(e.status == "applied" for e in log))
        m3.metric("Unresolved", len(state.get("open_issues", [])))
        m4.metric("Runtime (s)", state["runtime_s"])

        st.subheader("Issues")
        st.dataframe(pd.DataFrame([i.model_dump() for i in issues]), width="stretch", hide_index=True)
        st.subheader("Cleaning log")
        st.dataframe(pd.DataFrame([{"issue": e.step.issue_id, "action": e.step.action, "status": e.status,
                                    "result": e.message, "reason": e.step.reason} for e in log]),
                     width="stretch", hide_index=True)
        st.subheader("Report")
        report_md = (out / "eda_report.md").read_text(encoding="utf-8")
        st.markdown("\n".join(l for l in report_md.splitlines() if not l.startswith("![")))
        for issue_id, chart in state["report"]["charts"]:
            st.image(str(chart), caption=issue_id)
        st.download_button("Download cleaned CSV",
                           state["df"].to_csv().encode(), file_name="cleaned.csv", mime="text/csv")
