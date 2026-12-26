import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import {
  Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from "recharts";
import remarkGfm from "remark-gfm";
import { AXIS, GRID, Meter } from "./charts.jsx";
import { fmt, getJson } from "./models.js";

const STEP_TEXT = {
  inspect: "Running detectors",
  diagnose: "Judging findings",
  plan: "Choosing fixes",
  apply: "Applying + verifying",
  report: "Writing report",
};
const TYPE_LABEL = { missing_block: "Missing data", duplicate: "Duplicate", spike: "Spike", unit_error: "Unit error", stuck: "Stuck value", negative: "Negative" };
const when = (t) => t.replace("T", " ").replace(":00Z", "").replace("Z", "");
const SEVERITY = { high: "bad", medium: "warn", low: "info" };
const monthTick = (t) => new Date(t).toLocaleDateString("en-GB", { month: "short", timeZone: "UTC" });

// Where in the file each problem sits: one row per problem type, one dot per issue (bigger = longer).
function Overview({ log }) {
  const types = [...new Set(log.issues.map((i) => i.issue_type))];
  const fixed = new Set(log.log.filter((e) => e.status === "applied").map((e) => e.step.issue_id));
  const points = log.issues.map((i) => ({
    x: Date.parse(i.start), y: TYPE_LABEL[i.issue_type] ?? i.issue_type, z: Math.max(1, i.hours), issue: i,
    fixed: fixed.has(i.id) && !log.unresolved.includes(i.id),
  }));
  const xs = points.map((p) => p.x);
  const lo = Math.min(...xs), hi = Math.max(...xs);
  const ticks = [];
  if (xs.length) {
    const d = new Date(lo); d.setUTCDate(1); d.setUTCHours(0, 0, 0, 0);
    while (d.getTime() <= hi + 31 * 864e5) { ticks.push(d.getTime()); d.setUTCMonth(d.getUTCMonth() + 1); }
  }
  const byType = types.map((t) => ({ type: TYPE_LABEL[t] ?? t, n: log.issues.filter((i) => i.issue_type === t).length }))
    .sort((a, b) => b.n - a.n);
  const dismissed = (log.dismissed ?? []).length;
  const total = log.issues.length + dismissed;

  if (!log.issues.length) return <p className="hint">No problems found in this file.</p>;
  return (
    <div className="overview">
      <div>
        <h3 className="mini-title">Where the problems are</h3>
        <p className="panel-sub">One dot per problem; a bigger dot covers more hours. Hover for details.</p>
        <ResponsiveContainer width="100%" height={Math.max(160, 44 * types.length + 50)}>
          <ScatterChart margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
            <CartesianGrid {...GRID} />
            <XAxis type="number" dataKey="x" domain={[ticks[0] ?? "dataMin", ticks[ticks.length - 1] ?? "dataMax"]} ticks={ticks}
                   tickFormatter={monthTick} {...AXIS} />
            <YAxis type="category" dataKey="y" allowDuplicatedCategory={false} width={96} {...AXIS} axisLine={false} />
            <ZAxis type="number" dataKey="z" range={[70, 420]} />
            <Tooltip cursor={false} content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const { issue: i, fixed: ok } = payload[0].payload;
              return (
                <div className="chart-tip">
                  <div className="chart-tip-title">{i.id} · {TYPE_LABEL[i.issue_type] ?? i.issue_type}</div>
                  <div className="chart-tip-row"><span className="chart-tip-name">Column</span><span className="chart-tip-value">{i.column ?? "all rows"}</span></div>
                  <div className="chart-tip-row"><span className="chart-tip-name">From</span><span className="chart-tip-value">{when(i.start)}</span></div>
                  <div className="chart-tip-row"><span className="chart-tip-name">Hours</span><span className="chart-tip-value">{i.hours}</span></div>
                  <div className="chart-tip-row"><span className="chart-tip-name">Status</span><span className="chart-tip-value">{ok ? "fixed and verified" : "not fixed"}</span></div>
                </div>
              );
            }} />
            <Scatter data={points} fill="#257de0" fillOpacity={0.8} stroke="#ffffff" strokeWidth={2} isAnimationActive={false} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <div className="overview-side">
        <h3 className="mini-title">Problems by type</h3>
        <ResponsiveContainer width="100%" height={Math.max(120, 34 * byType.length + 20)}>
          <BarChart data={byType} layout="vertical" margin={{ top: 0, right: 28, bottom: 0, left: 0 }} barCategoryGap={8}>
            <XAxis type="number" hide allowDecimals={false} />
            <YAxis type="category" dataKey="type" width={96} {...AXIS} axisLine={false} />
            <Bar dataKey="n" fill="#257de0" radius={[0, 4, 4, 0]} isAnimationActive={false}>
              <LabelList dataKey="n" position="right" fill="#3b424c" fontSize={12} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <h3 className="mini-title" style={{ marginTop: 16 }}>Findings judged</h3>
        <Meter value={log.issues.length} max={Math.max(1, total)} color="#257de0" />
        <p className="hint" style={{ marginTop: 6 }}>
          {log.issues.length} of {total} detector findings were real problems; {dismissed} {dismissed === 1 ? "was" : "were"} judged normal behaviour.
        </p>
      </div>
    </div>
  );
}

function LiveSteps({ job, steps }) {
  return (
    <div className="pipeline-live">
      {steps.map((s) => {
        const done = job.stepsDone?.includes(s);
        const active = job.status === "running" && job.step === s;
        return (
          <div key={s} className={`pstep${done ? " done" : ""}${active ? " active" : ""}`}>
            <strong>{s}</strong>
            <span>{done ? "Done" : active ? STEP_TEXT[s] : "Waiting"}</span>
          </div>
        );
      })}
    </div>
  );
}

function Results({ job }) {
  const [tab, setTab] = useState("overview");
  const log = job.log;
  const applied = log.log.filter((e) => e.status === "applied").length;
  const chartFor = Object.fromEntries((job.charts ?? []).map((c) => [c.match(/_(I\d+)\.png$/)?.[1], c]));
  const tabs = [
    ["overview", "Overview", null],
    ["issues", "Issues", log.issues.length],
    ["steps", "Cleaning steps", log.log.length],
    ["charts", "Before / after", (job.charts ?? []).length],
    ["report", "Report", null],
  ];

  return (
    <>
      <div className="stats">
        <div className="stat"><span>Issues found</span><strong>{log.issues.length}</strong><em>{(log.dismissed ?? []).length} {(log.dismissed ?? []).length === 1 ? "finding" : "findings"} dismissed</em></div>
        <div className="stat"><span>Fixes applied</span><strong>{applied}</strong><em>from a fixed list of 8 actions</em></div>
        <div className="stat"><span>Still unresolved</span><strong>{log.unresolved.length}</strong>
          <em className={log.unresolved.length ? "" : "good"}>{log.unresolved.length ? log.unresolved.join(", ") : "all verified fixed"}</em></div>
        <div className="stat"><span>Run time</span><strong>{fmt(log.runtime_s, 1)} s</strong><em>{log.llm_calls ? `${log.llm_calls} LLM calls` : "rules only"}</em></div>
      </div>

      <div className="panel">
        <div className="tabs" role="tablist">
          {tabs.map(([id, label, n]) => (
            <button key={id} role="tab" aria-selected={tab === id} onClick={() => setTab(id)}>
              {label}{n != null && <span className="count">{n}</span>}
            </button>
          ))}
          {job.cleanedCsv && <a className="btn btn-ghost" style={{ marginLeft: "auto", alignSelf: "center", padding: "6px 12px", fontSize: 13.5 }}
                                href={job.cleanedCsv} download>↓ Cleaned CSV</a>}
        </div>

        {tab === "overview" && <Overview log={log} />}

        {tab === "issues" && (
          <div className="table-wrap">
            <table>
              <thead><tr><th>ID</th><th>Problem</th><th>Column</th><th>When (UTC)</th><th className="num">Hours</th><th>Severity</th><th>Evidence</th></tr></thead>
              <tbody>
                {log.issues.map((i) => (
                  <tr key={i.id}>
                    <td><b>{i.id}</b></td>
                    <td><b>{TYPE_LABEL[i.issue_type] ?? i.issue_type}</b></td>
                    <td><code>{i.column ?? "all rows"}</code></td>
                    <td className="small">{when(i.start)}{i.end !== i.start && <><br />→ {when(i.end)}</>}</td>
                    <td className="num">{i.hours}</td>
                    <td><span className={`badge ${SEVERITY[i.severity] ?? ""}`}>{i.severity}</span></td>
                    <td className="small">{i.evidence}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {(log.dismissed ?? []).length > 0 && (
              <div className="hint" style={{ marginTop: 12 }}>
                <b>Judged not to be a problem:</b>
                <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>
                  {log.dismissed.map((d) => <li key={d.finding_id}><code>{d.column}</code>: {d.reason}</li>)}
                </ul>
              </div>
            )}
          </div>
        )}

        {tab === "steps" && (
          <div className="table-wrap">
            <table>
              <thead><tr><th>Issue</th><th>Action</th><th>Result</th><th>Why</th><th>Status</th></tr></thead>
              <tbody>
                {log.log.map((e, k) => (
                  <tr key={k}>
                    <td><b>{e.step.issue_id}</b></td>
                    <td><code>{e.step.action}</code></td>
                    <td className="small">{e.message}</td>
                    <td className="small">{e.step.reason}</td>
                    <td><span className={`badge ${e.status === "applied" ? "good" : "bad"}`}>{e.status}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {tab === "charts" && (
          <div className="gallery">
            {log.issues.filter((i) => chartFor[i.id]).map((i) => (
              <figure key={i.id}>
                <a href={chartFor[i.id]} target="_blank" rel="noreferrer"><img src={chartFor[i.id]} alt={`Before and after for ${i.id}`} loading="lazy" /></a>
                <figcaption><b>{i.id}</b> · {TYPE_LABEL[i.issue_type] ?? i.issue_type} in <code>{i.column ?? "all rows"}</code></figcaption>
              </figure>
            ))}
          </div>
        )}

        {tab === "report" && (
          <article className="report">
            {/* Chart links in the report are relative to the run folder. */}
            <Markdown remarkPlugins={[remarkGfm]} components={{ img: ({ src, alt }) => <img src={`${job.base}${src}`} alt={alt} /> }}>
              {job.report}
            </Markdown>
          </article>
        )}
      </div>
    </>
  );
}

export default function AgentTab() {
  const [config, setConfig] = useState(null);
  const [samples, setSamples] = useState([]);
  const [sample, setSample] = useState("");
  const [file, setFile] = useState(null);
  const [over, setOver] = useState(false);
  const [useLlm, setUseLlm] = useState(false);
  const [job, setJob] = useState(null);
  const [error, setError] = useState(null);
  const timer = useRef(null);
  const fileInput = useRef(null);

  const loadConfig = () => getJson("/api/config").then(setConfig).catch(() => {});
  useEffect(() => {
    // A finished run can be opened from its link: #/agent?job=<id>
    const jobId = new URLSearchParams(window.location.hash.split("?")[1] ?? "").get("job");
    if (jobId) getJson(`/api/agent/jobs/${encodeURIComponent(jobId)}`).then((st) => setJob({ id: jobId, ...st })).catch(() => {});
    loadConfig();
    getJson("/api/samples").then((s) => { setSamples(s); setSample(s[2] ?? s[0] ?? ""); }).catch((e) => setError(e.message));
    return () => clearInterval(timer.current);
  }, []);

  function pickFile(f) {
    setError(null);
    if (!f) return;
    if (config && f.size > config.maxUploadMb * 1024 * 1024) return setError(`File too large (limit ${config.maxUploadMb} MB)`);
    setFile(f);
  }

  async function run() {
    setError(null);
    try {
      const body = file ? { upload: { name: file.name, content: await file.text() }, useLlm } : { sample, useLlm };
      const { id } = await getJson("/api/agent/run", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      setJob({ id, status: "running", elapsedS: 0, stepsDone: [] });
      clearInterval(timer.current);
      timer.current = setInterval(async () => {
        try {
          const status = await getJson(`/api/agent/jobs/${id}`);
          setJob({ id, ...status });
          if (status.status !== "running") { clearInterval(timer.current); loadConfig(); }
        } catch (e) { setError(e.message); clearInterval(timer.current); }
      }, 1500);
    } catch (e) { setError(e.message); }
  }

  const running = job?.status === "running";
  const llm = config?.llm;
  const steps = config?.steps ?? Object.keys(STEP_TEXT);
  const llmLabel = llm ? `${llm.model}` : "LLM";
  const llmTime = llm?.expectedSeconds >= 300 ? "about 10 minutes on a laptop" : "usually under a minute";

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Data-quality agent</h1>
          <p>Finds problems in an hourly energy CSV, fixes them with safe tools, verifies the fixes and writes a report.</p>
        </div>
        <span className="badge good"><span className="dot" />Never runs code written by the LLM</span>
      </div>

      <div className="agent-layout">
        <aside className="panel">
          <h2>1 · Choose data</h2>
          <p className="hint" style={{ marginTop: -6 }}>Each sample is a year of real German data with known problems planted in it.</p>
          <div className="samples">
            {samples.map((s) => (
              <button key={s} aria-pressed={!file && sample === s} title={s} onClick={() => { setFile(null); setSample(s); }}>
                {s.match(/\d+/)?.[0] ?? s}
              </button>
            ))}
          </div>
          <div className="or">or upload your own</div>
          <div className={`drop${over ? " over" : ""}${file ? " has-file" : ""}`} role="button" tabIndex={0}
               onClick={() => fileInput.current.click()} onKeyDown={(e) => e.key === "Enter" && fileInput.current.click()}
               onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
               onDrop={(e) => { e.preventDefault(); setOver(false); pickFile(e.dataTransfer.files[0]); }}>
            {file ? <><b>{file.name}</b> · {fmt(file.size / 1024)} KB <br /><span className="small">click to change</span></>
                  : <>Drop a CSV here or <u>browse</u><br /><span className="small">needs a <code>utc_timestamp</code> column{config ? `, up to ${config.maxUploadMb} MB` : ""}</span></>}
          </div>
          <input ref={fileInput} type="file" accept=".csv" hidden onChange={(e) => pickFile(e.target.files[0])} />
          {file && <button className="btn btn-ghost" style={{ marginTop: 8, padding: "5px 10px", fontSize: 13 }} onClick={() => setFile(null)}>Use a sample instead</button>}

          <h2 style={{ marginTop: 22 }}>2 · Choose mode</h2>
          <div className="mode">
            <label>
              <input type="radio" name="mode" checked={!useLlm} onChange={() => setUseLlm(false)} />
              <div><strong>Rules only</strong><span>Detectors + fixed rules. A few seconds.</span></div>
            </label>
            <label className={llm && !llm.available ? "disabled" : ""}>
              <input type="radio" name="mode" checked={useLlm} disabled={llm && !llm.available} onChange={() => setUseLlm(true)} />
              <div>
                <strong>AI agent <span className="badge info" style={{ marginLeft: 4 }}>{llmLabel}</span></strong>
                <span>
                  {llm && !llm.available
                    ? (llm.runsLeftToday === 0 ? "Today's free AI runs are used up. Try rules only." : "No LLM configured on this server.")
                    : `The LLM judges findings, plans fixes and writes the report; ${llmTime}.`}
                  {llm?.runsLeftToday > 0 && ` ${llm.runsLeftToday} free runs left today.`}
                </span>
              </div>
            </label>
          </div>
          <button className="btn btn-primary run-btn" onClick={run} disabled={running || (!file && !sample)}>
            {running ? `Running… ${job.elapsedS} s` : "Run agent"}
          </button>
          {error && <p className="notice" style={{ marginTop: 12 }}>{error}</p>}
        </aside>

        <div className="stack">
          {job ? (
            <div className="panel">
              <div className="panel-head">
                <h2>{running ? "Working…" : job.status === "done" ? "Finished" : "Run failed"}</h2>
                <span className="muted small">{job.model ? `AI agent · ${job.model}` : "Rules only"} · {job.elapsedS} s</span>
              </div>
              <LiveSteps job={job} steps={steps} />
              {job.status === "failed" && <pre className="notice" style={{ marginTop: 12 }}>{job.error}</pre>}
            </div>
          ) : (
            <div className="panel empty-state">
              <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="#257de0" strokeWidth="1.6" strokeLinecap="round" aria-hidden="true">
                <path d="M3 3v18h18" /><path d="M7 14l3-3 2 2 5-6" /><circle cx="17" cy="7" r="1.5" fill="#257de0" />
              </svg>
              <h2>Pick a file and press Run</h2>
              <p>The agent looks for six kinds of problem:</p>
              <ul className="chips">
                {["Missing hours", "Duplicate rows", "Spikes", "Unit errors (MW as GW)", "Stuck sensors", "Negative output"].map((t) => <li key={t}>{t}</li>)}
              </ul>
            </div>
          )}
          {job?.status === "done" && job.log && <Results job={job} />}
        </div>
      </div>
    </>
  );
}
