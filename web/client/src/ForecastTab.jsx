import { useEffect, useMemo, useState } from "react";
import {
  Area, Bar, BarChart, Brush, CartesianGrid, Cell, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Scatter,
  ScatterChart, Tooltip, XAxis, YAxis,
} from "recharts";
import { AXIS, ChartTooltip, GRID, Legend } from "./charts.jsx";
import { FORECAST_MODELS, MODELS, fmt, getJson, pct } from "./models.js";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const gw = (v, d = 1) => `${fmt(v / 1000, d)} GW`;

// Share of hours per error bin (forecast minus actual, GW), for each model.
// Bins are centred on round numbers so the axis reads cleanly.
function errorHistogram(rows, models) {
  const errs = Object.fromEntries(models.map((m) => [m, rows.filter((r) => r.actual != null && r[m] != null).map((r) => (r[m] - r.actual) / 1000)]));
  const all = Object.values(errs).flat();
  if (!all.length) return { bins: [], ticks: [], width: 1 };
  const lim = Math.max(2, Math.max(...all.map(Math.abs)));
  const width = lim <= 6 ? 0.5 : lim <= 15 ? 1 : 2;
  const step = lim > 12 ? 5 : lim > 5 ? 2 : 1;
  const n = Math.ceil(lim / width);
  const bins = [];
  for (let k = -n; k <= n; k++) {
    const c = Math.round(k * width * 10) / 10;
    const out = { bin: c, lo: c - width / 2, hi: c + width / 2 };
    for (const m of models) {
      const e = errs[m];
      out[m] = e.length ? (100 * e.filter((v) => v >= out.lo && v < out.hi).length) / e.length : null;
    }
    bins.push(out);
  }
  return { bins, ticks: bins.map((b) => b.bin).filter((c) => Math.abs(c / step - Math.round(c / step)) < 1e-9), width };
}

const BAND_MODELS = ["xgboost", "xgboost_no_weather", "persistence"];
const bandKey = (m) => (r) => (r[`${m}_p10`] == null ? null : [r[`${m}_p10`], r[`${m}_p90`]]);
const mean = (a) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : null);

// Error measures for the selected period, computed in the browser.
function rangeErrors(rows, model) {
  const err = rows.filter((r) => r.actual != null && r[model] != null).map((r) => r[model] - r.actual);
  if (!err.length) return null;
  return { mae: mean(err.map(Math.abs)), rmse: Math.sqrt(mean(err.map((e) => e * e))), bias: mean(err) };
}

// Mean absolute error for each hour of the day (UTC), per model.
function errorByHour(rows, models) {
  return Array.from({ length: 24 }, (_, h) => {
    const at = rows.filter((r) => new Date(r.ts).getUTCHours() === h && r.actual != null);
    const out = { hour: h };
    for (const m of models) out[m] = mean(at.filter((r) => r[m] != null).map((r) => Math.abs(r[m] - r.actual)));
    return out;
  });
}

// One tick per day for short periods, one per month for long ones, always at midnight UTC.
function dayTicks(rows) {
  if (!rows.length) return undefined;
  const first = rows[0].ts, last = rows[rows.length - 1].ts;
  const days = (last - first) / 86400000;
  const step = days > 60 ? null : Math.max(1, Math.ceil(days / 14));
  const ticks = [];
  const d = new Date(first); d.setUTCHours(0, 0, 0, 0);
  if (step == null) d.setUTCDate(1);
  while (d.getTime() <= last) {
    if (d.getTime() >= first) ticks.push(d.getTime());
    if (step == null) d.setUTCMonth(d.getUTCMonth() + 1); else d.setUTCDate(d.getUTCDate() + step);
  }
  return ticks;
}

const shortDate = (t) => new Date(t).toLocaleDateString("en-GB", { day: "2-digit", month: "short", timeZone: "UTC" });
const fullTime = (t) => new Date(t).toLocaleString("en-GB", { timeZone: "UTC", dateStyle: "medium", timeStyle: "short" }) + " UTC";

export default function ForecastTab() {
  const [range, setRange] = useState(null);
  const [metrics, setMetrics] = useState([]);
  const [start, setStart] = useState("2020-02-17");
  const [end, setEnd] = useState("2020-02-23");
  const [chosen, setChosen] = useState(["xgboost", "persistence"]);
  const [rows, setRows] = useState([]);
  const [showBand, setShowBand] = useState(true);
  const [monthly, setMonthly] = useState([]);
  const [bandMetrics, setBandMetrics] = useState([]);
  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all([getJson("/api/range"), getJson("/api/metrics")])
      .then(([r, m]) => { setRange(r); setMetrics(m); })
      .catch((e) => setError(e.message));
    getJson("/api/intervals/metrics").then(setBandMetrics).catch(() => setBandMetrics([]));
    getJson("/api/error-by-month").then(setMonthly).catch(() => setMonthly([]));
  }, []);

  useEffect(() => {
    if (!range || start > end) return;
    getJson(`/api/forecasts?start=${start}&end=${end}`)
      .then((data) => setRows(data.map((r) => ({ ...r, ts: Date.parse(r.t) }))))
      .catch((e) => setError(e.message));
  }, [range, start, end]);

  const models = FORECAST_MODELS.filter((m) => chosen.includes(m));
  const errors = useMemo(() => Object.fromEntries(FORECAST_MODELS.map((m) => [m, rangeErrors(rows, m)])), [rows]);
  const byHour = useMemo(() => errorByHour(rows, models), [rows, chosen]); // eslint-disable-line react-hooks/exhaustive-deps
  const leaderboard = metrics.filter((m) => m.split === "test").sort((a, b) => a.mae_mw - b.mae_mw);

  if (error) return <p className="notice">{error}</p>;
  if (!range) return <p className="muted">Loading…</p>;

  const toggle = (m) => setChosen((c) => (c.includes(m) ? c.filter((x) => x !== m) : [...c, m]));
  const presets = [
    ["Windy week", "2020-02-17", "2020-02-23"],
    ["Calm week", "2020-07-13", "2020-07-19"],
    ["February", "2020-02-01", "2020-02-29"],
    ["All of 2020", range.start.slice(0, 10), range.end.slice(0, 10)],
  ];
  const actuals = rows.map((r) => r.actual).filter((x) => x != null);
  const xgbErr = errors.xgboost, persErr = errors.persistence;
  const hasBands = rows.some((r) => r.xgboost_p10 != null);
  const bands = showBand && hasBands ? models.filter((m) => BAND_MODELS.includes(m) && m !== "persistence") : [];
  // Share of hours in the selected period where the actual value fell inside the range.
  const coverage = (m) => {
    const ok = rows.filter((r) => r.actual != null && r[`${m}_p10`] != null);
    return ok.length ? ok.filter((r) => r.actual >= r[`${m}_p10`] && r.actual <= r[`${m}_p90`]).length / ok.length : null;
  };
  const bandTable = bandMetrics.filter((m) => m.split === "test");
  const scatterModel = models.find((m) => m.startsWith("xgboost")) ?? models[0];
  const scatter = scatterModel ? rows.filter((r) => r.actual != null && r[scatterModel] != null)
    .map((r) => ({ ts: r.ts, actual: r.actual / 1000, forecast: r[scatterModel] / 1000 })) : [];
  const scatterStep = Math.max(10, ...scatter.flatMap((d) => [d.actual, d.forecast])) > 30 ? 10 : 5;
  const scatterMax = Math.ceil(Math.max(10, ...scatter.flatMap((d) => [d.actual, d.forecast])) / scatterStep) * scatterStep;
  const scatterTicks = Array.from({ length: scatterMax / scatterStep + 1 }, (_, k) => k * scatterStep);
  const histModels = models.slice(0, 3);
  const hist = errorHistogram(rows, histModels);
  // Months in GW, so the axis gets round ticks.
  const monthRows = monthly.map((r) => ({
    month: r.month, label: MONTHS[Number(r.month.slice(5, 7)) - 1],
    ...Object.fromEntries(FORECAST_MODELS.map((m) => [m, r[m] == null ? null : r[m] / 1000])),
  }));
  const legendItems = [
    { label: "Actual", color: MODELS.actual.color },
    ...models.map((m) => ({ label: MODELS[m].label, color: MODELS[m].color, kind: m === "persistence" ? "dash" : undefined })),
    ...bands.map((m) => ({ label: `${MODELS[m].label} P10–P90`, color: MODELS[m].color, kind: "band" })),
  ];

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Wind forecast</h1>
          <p>German wind generation in 2020 against day-ahead forecasts made 24–47 hours earlier.</p>
        </div>
        <span className="badge info"><span className="dot" />Test data: never seen in training</span>
      </div>

      <div className="dash">
        <aside className="sidebar">
          <div className="panel">
            <h3>Period</h3>
            <div className="seg">
              {presets.map(([label, s, e]) => (
                <button key={label} aria-pressed={start === s && end === e} onClick={() => { setStart(s); setEnd(e); }}>{label}</button>
              ))}
            </div>
            <div className="dates">
              <label className="field">From
                <input type="date" value={start} min={range.start.slice(0, 10)} max={end} onChange={(e) => setStart(e.target.value)} />
              </label>
              <label className="field">To
                <input type="date" value={end} min={start} max={range.end.slice(0, 10)} onChange={(e) => setEnd(e.target.value)} />
              </label>
            </div>
          </div>
          <div className="panel">
            <h3>Models</h3>
            <div className="toggle-list">
              {FORECAST_MODELS.map((m) => (
                <label key={m} className="toggle">
                  <input type="checkbox" checked={chosen.includes(m)} onChange={() => toggle(m)} />
                  <span className="swatch" style={{ background: MODELS[m].color }} />
                  {MODELS[m].label}
                </label>
              ))}
            </div>
            <p className="hint">XGBoost uses actual weather in place of a weather forecast, so it is an optimistic upper bound.
              The no-weather model is the pessimistic end.</p>
          </div>
          {hasBands && (
            <div className="panel">
              <h3>Forecast range</h3>
              <label className="toggle">
                <input type="checkbox" checked={showBand} onChange={() => setShowBand((x) => !x)} />
                Show P10–P90 range
              </label>
              <p className="hint">The shaded band is where the model expects the actual output in 8 of 10 hours.
                {bands.length > 0 && ` In this period it caught ${bands.map((m) => `${pct(coverage(m))} (${MODELS[m].label})`).join(", ")}.`}</p>
            </div>
          )}
        </aside>

        <div className="stack">
          <div className="stats">
            <div className="stat"><span>Average output</span><strong>{fmt(mean(actuals) / 1000, 1)} GW</strong><em>{rows.length} hours</em></div>
            <div className="stat"><span>Peak output</span><strong>{actuals.length ? fmt(Math.max(...actuals) / 1000, 1) : "–"} GW</strong><em>of ~50 GW installed</em></div>
            <div className="stat"><span>XGBoost average error</span><strong>{xgbErr ? fmt(xgbErr.mae / 1000, 2) : "–"} GW</strong>
              <em className="good">{xgbErr && persErr ? `${pct(1 - xgbErr.mae / persErr.mae)} better than persistence` : ""}</em></div>
            <div className="stat"><span>Persistence average error</span><strong>{persErr ? fmt(persErr.mae / 1000, 2) : "–"} GW</strong><em>"same as 2 days ago"</em></div>
          </div>

          <div className="panel">
            <div className="panel-head"><h2>Actual vs forecast</h2><span className="muted small">GW, hourly, UTC · drag the bar below to zoom</span></div>
            <Legend items={legendItems} />
            <ResponsiveContainer width="100%" height={380}>
              <ComposedChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: -8 }}>
                <CartesianGrid {...GRID} vertical={false} />
                <XAxis dataKey="ts" type="number" scale="time" domain={["dataMin", "dataMax"]} ticks={dayTicks(rows)} tickFormatter={shortDate} {...AXIS} />
                <YAxis tickFormatter={(v) => fmt(v / 1000)} width={44} {...AXIS} axisLine={false} />
                <Tooltip cursor={{ stroke: "#9aa3ad", strokeWidth: 1 }} content={<ChartTooltip labelFormatter={fullTime}
                  valueFormatter={(v) => (Array.isArray(v) ? `${fmt(v[0] / 1000, 1)}–${fmt(v[1] / 1000, 1)} GW` : gw(v))} />} />
                {bands.map((m) => (
                  <Area key={`${m}-band`} dataKey={bandKey(m)} name={`${MODELS[m].label} P10–P90`} stroke="none"
                        fill={MODELS[m].color} fillOpacity={0.18} legendType="square" isAnimationActive={false} />
                ))}
                {["actual", ...models].map((m) => (
                  <Line key={m} dataKey={m} name={MODELS[m].label} stroke={MODELS[m].color} dot={false}
                        strokeWidth={m === "actual" ? 2.25 : 1.75} strokeDasharray={m === "persistence" ? "5 4" : undefined} isAnimationActive={false} />
                ))}
                {rows.length > 72 && (
                  <Brush dataKey="ts" height={26} stroke="#9aa3ad" travellerWidth={8} tickFormatter={shortDate} fill="#f7f8fa" />
                )}
              </ComposedChart>
            </ResponsiveContainer>
          </div>

          <div className="grid-2">
            <div className="panel">
              <div className="panel-head"><h2>Error by hour of day</h2><span className="muted small">selected period</span></div>
              <p className="panel-sub">Average size of the miss for each hour (UTC), in GW.</p>
              <ResponsiveContainer width="100%" height={230}>
                <BarChart data={byHour} margin={{ top: 4, right: 4, bottom: 0, left: -14 }} barGap={1}>
                  <CartesianGrid {...GRID} vertical={false} />
                  <XAxis dataKey="hour" interval={2} {...AXIS} />
                  <YAxis tickFormatter={(v) => fmt(v / 1000, 0)} {...AXIS} axisLine={false} />
                  <Tooltip cursor={{ fill: "rgba(15,34,56,0.04)" }} content={<ChartTooltip labelFormatter={(h) => `${h}:00 UTC`} valueFormatter={(v) => gw(v, 2)} />} />
                  {models.map((m) => <Bar key={m} dataKey={m} name={MODELS[m].label} fill={MODELS[m].color} radius={[3, 3, 0, 0]} isAnimationActive={false} />)}
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="panel">
              <div className="panel-head"><h2>Error by month</h2><span className="muted small">all of 2020 · computed in SQL</span></div>
              <p className="panel-sub">Average miss per month, in GW. Errors are largest in the windy winter months.</p>
              <ResponsiveContainer width="100%" height={230}>
                <BarChart data={monthRows} margin={{ top: 4, right: 4, bottom: 0, left: -14 }} barGap={1}>
                  <CartesianGrid {...GRID} vertical={false} />
                  <XAxis dataKey="label" {...AXIS} />
                  <YAxis allowDecimals={false} {...AXIS} axisLine={false} />
                  <Tooltip cursor={{ fill: "rgba(15,34,56,0.04)" }} content={<ChartTooltip labelFormatter={(l, p) => p?.[0]?.payload?.month ?? l} valueFormatter={(v) => `${fmt(v, 2)} GW`} />} />
                  {models.map((m) => <Bar key={m} dataKey={m} name={MODELS[m].label} fill={MODELS[m].color} radius={[3, 3, 0, 0]} isAnimationActive={false} />)}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="grid-2">
            <div className="panel">
              <div className="panel-head"><h2>Forecast vs actual</h2><span className="muted small">{scatterModel ? MODELS[scatterModel].label : ""}, selected period</span></div>
              <p className="panel-sub">Each dot is one hour. On the dashed line the forecast was perfect; above it, too high.</p>
              <ResponsiveContainer width="100%" height={260}>
                <ScatterChart margin={{ top: 6, right: 8, bottom: 14, left: -8 }}>
                  <CartesianGrid {...GRID} />
                  <XAxis type="number" dataKey="actual" name="Actual" domain={[0, scatterMax]} ticks={scatterTicks} {...AXIS}
                         label={{ value: "Actual (GW)", position: "insideBottom", offset: -8, fill: "#5f6670", fontSize: 12 }} />
                  <YAxis type="number" dataKey="forecast" name="Forecast" domain={[0, scatterMax]} ticks={scatterTicks} {...AXIS} axisLine={false}
                         label={{ value: "Forecast (GW)", angle: -90, position: "insideLeft", offset: 18, fill: "#5f6670", fontSize: 12 }} />
                  <ReferenceLine segment={[{ x: 0, y: 0 }, { x: scatterMax, y: scatterMax }]} stroke="#9aa3ad" strokeDasharray="4 4" />
                  <Tooltip cursor={false} content={({ active, payload }) => active && payload?.length ? (
                    <div className="chart-tip">
                      <div className="chart-tip-title">{fullTime(payload[0].payload.ts)}</div>
                      <div className="chart-tip-row"><span className="chart-tip-name">Actual</span><span className="chart-tip-value">{fmt(payload[0].payload.actual, 1)} GW</span></div>
                      <div className="chart-tip-row"><span className="chart-tip-name">Forecast</span><span className="chart-tip-value">{fmt(payload[0].payload.forecast, 1)} GW</span></div>
                    </div>) : null} />
                  <Scatter data={scatter} fill={scatterModel ? MODELS[scatterModel].color : "#257de0"} fillOpacity={scatter.length > 1500 ? 0.25 : 0.55}
                           shape="circle" isAnimationActive={false} />
                </ScatterChart>
              </ResponsiveContainer>
            </div>

            <div className="panel">
              <div className="panel-head"><h2>Error distribution</h2><span className="muted small">selected period</span></div>
              <p className="panel-sub">Share of hours by size of error (forecast minus actual). Narrow and centred on 0 is best.</p>
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={hist.bins} margin={{ top: 6, right: 4, bottom: 14, left: -14 }} barGap={0} barCategoryGap={2}>
                  <CartesianGrid {...GRID} vertical={false} />
                  <XAxis dataKey="bin" {...AXIS} ticks={hist.ticks} interval={0} tickFormatter={(v) => fmt(v, 0)}
                         label={{ value: "Error (GW)", position: "insideBottom", offset: -8, fill: "#5f6670", fontSize: 12 }} />
                  <YAxis tickFormatter={(v) => `${fmt(v)}%`} {...AXIS} axisLine={false} />
                  <ReferenceLine x={0} stroke="#9aa3ad" strokeDasharray="4 4" />
                  <Tooltip cursor={{ fill: "rgba(15,34,56,0.04)" }} content={<ChartTooltip
                    labelFormatter={(l, p) => p?.[0] ? `${fmt(p[0].payload.lo, 1)} to ${fmt(p[0].payload.hi, 1)} GW` : l}
                    valueFormatter={(v) => `${fmt(v, 1)}% of hours`} />} />
                  {histModels.map((m) => <Bar key={m} dataKey={m} name={MODELS[m].label} fill={MODELS[m].color} radius={[2, 2, 0, 0]} isAnimationActive={false} />)}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="panel">
            <div className="panel-head"><h2>Leaderboard, all of 2020</h2><span className="muted small">error as % of installed capacity</span></div>
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={leaderboard} layout="vertical" margin={{ top: 4, right: 48, bottom: 0, left: 8 }} barCategoryGap={10}>
                <CartesianGrid {...GRID} horizontal={false} />
                <XAxis type="number" tickFormatter={(v) => `${v}%`} {...AXIS} />
                <YAxis type="category" dataKey="model" width={160} tickFormatter={(m) => MODELS[m]?.label ?? m} {...AXIS} axisLine={false} />
                <Tooltip cursor={{ fill: "rgba(15,34,56,0.04)" }} content={<ChartTooltip labelFormatter={(m) => MODELS[m]?.label ?? m}
                  valueFormatter={(v, p) => `${fmt(v, 1)}% of capacity · ${fmt(p.payload.mae_mw)} MW`} />} />
                <Bar dataKey="nmae_capacity_pct" name="nMAE" radius={[0, 4, 4, 0]} isAnimationActive={false}
                     label={{ position: "right", formatter: (v) => `${fmt(v, 1)}%`, fill: "#3b424c", fontSize: 12 }}>
                  {leaderboard.map((m) => <Cell key={m.model} fill={MODELS[m.model]?.color ?? "#999"} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          {bandTable.length > 0 && (
            <div className="panel">
              <div className="panel-head"><h2>How sure is the forecast?</h2><span className="muted small">P10–P90 range, all of 2020</span></div>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Model</th><th className="num">Hours inside range</th><th className="num">Average width</th><th className="num">Pinball loss</th></tr></thead>
                  <tbody>
                    {bandTable.map((m) => (
                      <tr key={m.model}>
                        <td><span className="swatch" style={{ background: MODELS[m.model]?.color, marginRight: 8 }} />{MODELS[m.model]?.label ?? m.model}</td>
                        <td className="num">{fmt(m.coverage_pct, 1)}%</td>
                        <td className="num">{fmt(m.width_mw / 1000, 1)} GW</td>
                        <td className="num">{fmt(m.pinball_mw)} MW</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="hint">Target: 80% of hours inside the range. At the same coverage, a narrower range is more useful.
                Pinball loss scores sharpness and honesty together (lower is better). The persistence range is
                "same as 2 days ago" plus its typical errors in 2019.</p>
            </div>
          )}

          <div className="panel">
            <div className="panel-head"><h2>Selected period in numbers</h2><span className="muted small">MW</span></div>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Model</th><th className="num">MAE</th><th className="num">RMSE</th><th className="num">Bias</th><th className="num">vs persistence</th></tr></thead>
                <tbody>
                  {FORECAST_MODELS.filter((m) => errors[m]).map((m) => (
                    <tr key={m}>
                      <td><span className="swatch" style={{ background: MODELS[m].color, marginRight: 8 }} />{MODELS[m].label}</td>
                      <td className="num">{fmt(errors[m].mae)}</td>
                      <td className="num">{fmt(errors[m].rmse)}</td>
                      <td className="num">{fmt(errors[m].bias)}</td>
                      <td className="num">{m === "persistence" || !persErr ? "–" : `${errors[m].mae < persErr.mae ? "−" : "+"}${pct(Math.abs(errors[m].mae / persErr.mae - 1))}`}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="hint">MAE: average miss. RMSE: punishes big misses more. Bias: positive means the model forecast too much on average.</p>
          </div>
        </div>
      </div>
    </>
  );
}
