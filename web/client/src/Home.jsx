import { useEffect, useState } from "react";
import {
  Area, Bar, BarChart, CartesianGrid, Cell, ComposedChart, LabelList, Line, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { AXIS, ChartTooltip, GRID, Legend, Meter, PIPELINES } from "./charts.jsx";
import { FORECAST_MODELS, MODELS, evalTotal, fmt, getJson, isRules, pct, testMetric, useResults } from "./models.js";

function Icon({ d }) {
  return (
    <span className="icon">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d={d} />
      </svg>
    </span>
  );
}

const fullTime = (t) => new Date(t).toLocaleString("en-GB", { timeZone: "UTC", dateStyle: "medium", timeStyle: "short" }) + " UTC";

// The hero: the windiest week of 2020, actual output against the forecast and its P10-P90 range.
function HeroChart() {
  const [rows, setRows] = useState([]);
  useEffect(() => {
    getJson("/api/forecasts?start=2020-02-17&end=2020-02-23")
      .then((d) => setRows(d.map((r) => ({
        ts: Date.parse(r.t), actual: r.actual, xgboost: r.xgboost,
        band: r.xgboost_p10 == null ? null : [r.xgboost_p10, r.xgboost_p90],
      }))))
      .catch(() => {});
  }, []);
  const ticks = rows.filter((r) => new Date(r.ts).getUTCHours() === 0).map((r) => r.ts);
  return (
    <div className="hero-card">
      <div className="hero-card-head">
        <div>
          <div className="hero-card-title">Windiest week of 2020</div>
          <div className="hero-card-sub">Germany, hourly wind generation in GW</div>
        </div>
        <ul className="legend legend-dark">
          <li><span className="swatch" style={{ background: "#ffffff" }} />Actual</li>
          <li><span className="swatch" style={{ background: "#6fb1ff" }} />Forecast</li>
          <li><span className="swatch swatch-band" style={{ background: "#6fb1ff", borderColor: "#6fb1ff" }} />P10–P90</li>
        </ul>
      </div>
      <ResponsiveContainer width="100%" height={230}>
        <ComposedChart data={rows} margin={{ top: 6, right: 6, bottom: 0, left: -20 }}>
          <CartesianGrid stroke="rgba(255,255,255,0.08)" vertical={false} />
          <XAxis dataKey="ts" type="number" scale="time" domain={["dataMin", "dataMax"]} ticks={ticks}
                 tickFormatter={(t) => new Date(t).toLocaleDateString("en-GB", { weekday: "short", timeZone: "UTC" })}
                 tick={{ fill: "#9fb2ca", fontSize: 11 }} axisLine={false} tickLine={false} />
          <YAxis tickFormatter={(v) => fmt(v / 1000)} tick={{ fill: "#9fb2ca", fontSize: 11 }} axisLine={false} tickLine={false} />
          <Tooltip cursor={{ stroke: "rgba(255,255,255,0.35)" }}
                   content={<ChartTooltip labelFormatter={fullTime}
                     valueFormatter={(v) => (Array.isArray(v) ? `${fmt(v[0] / 1000, 1)}–${fmt(v[1] / 1000, 1)} GW` : `${fmt(v / 1000, 1)} GW`)} />} />
          <Area dataKey="band" name="P10–P90" stroke="none" fill="#6fb1ff" fillOpacity={0.22} isAnimationActive={false} />
          <Line dataKey="xgboost" name="Forecast" stroke="#6fb1ff" strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line dataKey="actual" name="Actual" stroke="#ffffff" strokeWidth={2} dot={false} isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

function Kpi({ label, value, caption, children }) {
  return (
    <div className="kpi">
      <span className="kpi-label">{label}</span>
      <strong>{value}</strong>
      {children}
      <span className="kpi-caption">{caption}</span>
    </div>
  );
}

// Forecast error of each model on the 2020 test period, as % of installed capacity.
function Leaderboard({ metrics }) {
  const data = FORECAST_MODELS.map((m) => testMetric(metrics, m)).filter(Boolean)
    .sort((a, b) => a.nmae_capacity_pct - b.nmae_capacity_pct)
    .map((m) => ({ model: m.model, label: MODELS[m.model].label, value: m.nmae_capacity_pct, mae: m.mae_mw }));
  return (
    <div className="panel">
      <div className="panel-head"><h2>Forecast error by model</h2><span className="muted small">Jan–Sep 2020, unseen in training</span></div>
      <p className="panel-sub">Average error as a share of installed wind capacity (nMAE). Lower is better.</p>
      <ResponsiveContainer width="100%" height={250}>
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 48, bottom: 0, left: 0 }} barCategoryGap={10}>
          <CartesianGrid {...GRID} horizontal={false} />
          <XAxis type="number" tickFormatter={(v) => `${v}%`} {...AXIS} />
          <YAxis type="category" dataKey="label" width={170} {...AXIS} axisLine={false} />
          <Tooltip cursor={{ fill: "rgba(15,34,56,0.04)" }}
                   content={<ChartTooltip valueFormatter={(v, p) => `${fmt(v, 1)}% · ${fmt(p.payload.mae)} MW`} />} />
          <Bar dataKey="value" name="nMAE" radius={[0, 4, 4, 0]} isAnimationActive={false}>
            {data.map((d) => <Cell key={d.model} fill={MODELS[d.model].color} />)}
            <LabelList dataKey="value" position="right" formatter={(v) => `${fmt(v, 1)}%`} fill="#3b424c" fontSize={12} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

// The hard agent test: rules only vs the AI agent.
export function HardTest({ hardRuns }) {
  const rules = hardRuns?.find(isRules);
  const ai = hardRuns?.find((r) => !isRules(r));
  if (!rules || !ai) return null;
  const r = evalTotal(rules), a = evalTotal(ai);
  const data = [
    { metric: "Recall", rules: r.recall * 100, ai: a.recall * 100 },
    { metric: "Precision", rules: r.precision * 100, ai: a.precision * 100 },
    { metric: "Fixed correctly", rules: r.fixed_correctly * 100, ai: a.fixed_correctly * 100 },
  ];
  const fewer = (x, y) => (x ? pct(1 - y / x) : "–");
  return (
    <div className="panel">
      <div className="panel-head"><h2>Hard test: where judgement matters</h2>
        <span className="muted small">{ai.files && ai.files < 10 ? `interim, first ${ai.files} of 10 files` : "10 files"}</span></div>
      <p className="panel-sub">Subtle problems hidden among normal behaviour that looks suspicious (solar is zero at night, calm days, wind ramps).</p>
      <Legend items={[{ label: PIPELINES.rules.label, color: PIPELINES.rules.color }, { label: `${PIPELINES.ai.label} (Groq)`, color: PIPELINES.ai.color }]} />
      <ResponsiveContainer width="100%" height={150}>
        <BarChart data={data} margin={{ top: 16, right: 4, bottom: 0, left: -16 }} barGap={2} barCategoryGap="28%">
          <CartesianGrid {...GRID} vertical={false} />
          <XAxis dataKey="metric" {...AXIS} />
          <YAxis domain={[0, 100]} ticks={[0, 50, 100]} tickFormatter={(v) => `${v}%`} {...AXIS} axisLine={false} />
          <Tooltip cursor={{ fill: "rgba(15,34,56,0.04)" }} content={<ChartTooltip valueFormatter={(v) => `${fmt(v, 0)}%`} />} />
          <Bar dataKey="rules" name={PIPELINES.rules.label} fill={PIPELINES.rules.color} radius={[4, 4, 0, 0]} isAnimationActive={false}>
            <LabelList dataKey="rules" position="top" formatter={(v) => `${fmt(v)}%`} fill="#5f6670" fontSize={11} />
          </Bar>
          <Bar dataKey="ai" name={PIPELINES.ai.label} fill={PIPELINES.ai.color} radius={[4, 4, 0, 0]} isAnimationActive={false}>
            <LabelList dataKey="ai" position="top" formatter={(v) => `${fmt(v)}%`} fill="#5f6670" fontSize={11} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="compare-row">
        <div><span>False alarms</span><strong>{fmt(r.false_alarms)} → {fmt(a.false_alarms)}</strong><em className="good">{fewer(r.false_alarms, a.false_alarms)} fewer</em></div>
        <div><span>Good values wrongly “fixed”</span><strong>{fmt(rules.damaged_cells)} → {fmt(ai.damaged_cells)}</strong><em className="good">{fewer(rules.damaged_cells, ai.damaged_cells)} fewer</em></div>
      </div>
    </div>
  );
}

export default function Home({ go }) {
  const { metrics, evalRuns, hardRuns, bands } = useResults();
  const xgb = testMetric(metrics, "xgboost");
  const pers = testMetric(metrics, "persistence");
  const llm = evalTotal(evalRuns?.find((r) => !isRules(r)));
  const cover = bands?.find((b) => b.split === "test" && b.model === "xgboost");
  const cut = xgb && pers ? 1 - xgb.mae_mw / pers.mae_mw : null;

  return (
    <>
      <section className="hero">
        <div>
          <p className="eyebrow">AI for energy markets</p>
          <h1>Forecast tomorrow's wind power. Clean messy energy data with an AI agent.</h1>
          <p className="lead">
            Day-ahead forecasts of German wind generation with calibrated uncertainty ranges, and an LLM agent that
            finds and fixes problems in raw energy time series, then explains what it did.
          </p>
          <div className="hero-actions">
            <button className="btn btn-light" onClick={() => go("forecast")}>Open the forecast</button>
            <button className="btn btn-outline-light" onClick={() => go("agent")}>Try the data agent</button>
          </div>
          <ul className="hero-tags">
            <li>Python</li><li>XGBoost</li><li>LangGraph</li><li>SQL</li><li>React</li>
          </ul>
        </div>
        <HeroChart />
      </section>

      <section className="kpi-strip" aria-label="Key results">
        <Kpi label="Forecast vs baseline" value={cut == null ? "–" : `−${pct(cut)}`}
             caption={xgb && pers ? `error ${fmt(xgb.mae_mw / 1000, 1)} GW vs ${fmt(pers.mae_mw / 1000, 1)} GW for persistence` : ""}>
          <div className="mini-bars">
            <Meter value={xgb?.mae_mw ?? 0} max={pers?.mae_mw ?? 1} color={MODELS.xgboost.color} />
            <Meter value={pers?.mae_mw ?? 0} max={pers?.mae_mw ?? 1} color={MODELS.persistence.color} />
          </div>
        </Kpi>
        <Kpi label="Average error" value={xgb ? `${fmt(xgb.nmae_capacity_pct, 1)}%` : "–"}
             caption="of installed capacity (nMAE), test year 2020">
          <Meter value={xgb?.nmae_capacity_pct ?? 0} max={20} color={MODELS.xgboost.color} />
        </Kpi>
        <Kpi label="Forecast range" value={cover ? `${fmt(cover.coverage_pct, 1)}%` : "–"}
             caption="of hours inside the P10–P90 range (target 80%)">
          <Meter value={cover?.coverage_pct ?? 0} max={100} color={MODELS.xgboost.color} target={80} />
        </Kpi>
        <Kpi label="Agent detection" value={llm ? pct(llm.recall) : "–"}
             caption={llm ? `${llm.detected} of ${llm.truth} planted problems, ${pct(llm.precision)} precision` : ""}>
          <Meter value={llm?.recall ?? 0} max={1} color={MODELS.xgboost.color} />
        </Kpi>
      </section>

      <h2 className="section-title">Results</h2>
      <section className="grid-2 section-gap">
        <Leaderboard metrics={metrics} />
        <HardTest hardRuns={hardRuns} />
      </section>

      <h2 className="section-title">What you can do here</h2>
      <section className="features">
        <article className="panel feature">
          <Icon d="M3 3v18h18M7 15l4-4 3 3 6-7" />
          <h3>Explore the wind forecast</h3>
          <p>See how XGBoost compares with naive forecasts on every hour of 2020, a year the model never saw in training.</p>
          <ul>
            <li>Zoom into any week, with the P10–P90 range shaded</li>
            <li>Compare four models, by hour of day and by month</li>
            <li>Check the errors: scatter and distribution</li>
          </ul>
          <button className="btn btn-primary" onClick={() => go("forecast")}>Open the forecast</button>
        </article>
        <article className="panel feature">
          <Icon d="M9 12l2 2 4-4M12 3l7 3v6c0 4.5-3 7.5-7 9-4-1.5-7-4.5-7-9V6z" />
          <h3>Run the data-quality agent</h3>
          <p>Give it a messy energy CSV. It finds the problems, chooses a safe fix for each, checks the result and writes a report.</p>
          <ul>
            <li>Use a ready-made broken sample, or upload your own file</li>
            <li>Watch each step live: inspect, diagnose, plan, apply, report</li>
            <li>See where in the year the problems are, and download the cleaned data</li>
          </ul>
          <button className="btn btn-primary" onClick={() => go("agent")}>Try the agent</button>
        </article>
      </section>

      <h2 className="section-title">How the agent works</h2>
      <ol className="steps steps-wrap">
        <li><strong>Detect</strong><span>Tested detector functions scan for gaps, duplicates, spikes, unit errors, stuck and negative values.</span></li>
        <li><strong>Judge</strong><span>The LLM decides which findings are real problems. Below-zero temperatures, for example, are normal.</span></li>
        <li><strong>Fix safely</strong><span>It picks each fix from a fixed list of 8 actions. It never writes or runs code.</span></li>
        <li><strong>Verify & report</strong><span>Every detector runs again to confirm the fix, then the LLM writes a plain-English report.</span></li>
      </ol>
    </>
  );
}
