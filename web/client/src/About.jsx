import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AXIS, ChartTooltip, GRID, Legend, PIPELINES } from "./charts.jsx";
import { HardTest } from "./Home.jsx";
import { evalTotal, fmt, isRules, pct, useResults } from "./models.js";

const RUN_NAMES = { rules_only: "Rules only", agent_ollama_qwen3_8b: "AI agent (qwen3:8b, local)" };
const STACK = ["Python", "pandas", "NumPy", "scikit-learn", "XGBoost", "LangGraph", "LangChain", "Pydantic",
  "SQLite", "Matplotlib", "pytest", "React", "Node.js", "Docker"];
const TYPE_LABEL = { missing_block: "Missing data", duplicate: "Duplicate", spike: "Spike", unit_error: "Unit error", stuck: "Stuck value", negative: "Negative" };

// A simple left-to-right system diagram in HTML.
function Flow({ title, steps }) {
  return (
    <div className="flow">
      <div className="flow-title">{title}</div>
      <ol className="flow-steps">
        {steps.map(([name, detail]) => (
          <li key={name}><strong>{name}</strong><span>{detail}</span></li>
        ))}
      </ol>
    </div>
  );
}

// False alarms per problem type in the hard test: where the AI's judgement helped, and where it did not.
function FalseAlarmsByType({ hardRuns }) {
  const rules = hardRuns?.find(isRules), ai = hardRuns?.find((r) => !isRules(r));
  if (!rules || !ai) return null;
  const aiFa = (type) => ai.table.find((a) => a.type === type)?.false_alarms ?? 0;
  const data = rules.table.filter((r) => r.type !== "all" && (r.false_alarms || aiFa(r.type)))
    .map((r) => ({ type: TYPE_LABEL[r.type] ?? r.type, rules: r.false_alarms, ai: aiFa(r.type) }));
  return (
    <div className="panel">
      <div className="panel-head"><h2>False alarms by problem type</h2><span className="muted small">hard test</span></div>
      <p className="panel-sub">Stuck values: solar is zero every night. Spikes: real wind ramps. Unit errors: real calm days.
        Calm days are the AI's weak spot: it often missed that wind speed had dropped too.</p>
      <Legend items={[{ label: PIPELINES.rules.label, color: PIPELINES.rules.color }, { label: PIPELINES.ai.label, color: PIPELINES.ai.color }]} />
      <ResponsiveContainer width="100%" height={210}>
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 40, bottom: 0, left: 0 }} barGap={2} barCategoryGap="24%">
          <CartesianGrid {...GRID} horizontal={false} />
          <XAxis type="number" allowDecimals={false} {...AXIS} />
          <YAxis type="category" dataKey="type" width={96} {...AXIS} axisLine={false} />
          <Tooltip cursor={{ fill: "rgba(15,34,56,0.04)" }} content={<ChartTooltip valueFormatter={(v) => `${fmt(v)} false alarms`} />} />
          <Bar dataKey="rules" name={PIPELINES.rules.label} fill={PIPELINES.rules.color} radius={[0, 4, 4, 0]} isAnimationActive={false}>
            <LabelList dataKey="rules" position="right" fill="#5f6670" fontSize={11} />
          </Bar>
          <Bar dataKey="ai" name={PIPELINES.ai.label} fill={PIPELINES.ai.color} radius={[0, 4, 4, 0]} isAnimationActive={false}>
            <LabelList dataKey="ai" position="right" fill="#5f6670" fontSize={11} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export default function About() {
  const { evalRuns, hardRuns } = useResults();

  return (
    <>
      <div className="page-head">
        <div>
          <h1>How it works</h1>
          <p>The system, the ideas behind it, and how it was tested.</p>
        </div>
      </div>

      <div className="panel section-gap">
        <div className="panel-head"><h2>System overview</h2><span className="muted small">two pipelines, one repo</span></div>
        <div className="flows">
          <Flow title="Wind forecaster" steps={[
            ["Data", "OPSD generation + ERA5 weather, 2015–2020"],
            ["Features", "lags ≥ 48 h, rolling stats, calendar, wind speed and speed³"],
            ["Models", "XGBoost + P10/P50/P90 quantiles, vs two baselines"],
            ["Evaluate", "time split, test on 2020; MAE, RMSE, nMAE, coverage"],
            ["Store", "forecasts and metrics in SQLite"],
          ]} />
          <Flow title="Data-quality agent (LangGraph)" steps={[
            ["Inspect", "tested detectors find gaps, spikes, unit errors…"],
            ["Diagnose", "the LLM judges each finding: real or normal?"],
            ["Plan", "one action per issue from a fixed list of 8"],
            ["Apply", "Python applies it, then re-runs every detector"],
            ["Report", "the LLM writes the summary from tool outputs"],
          ]} />
        </div>
      </div>

      <div className="about-grid section-gap">
        <div className="panel">
          <h3>Why forecast wind?</h3>
          <p>Bids for every hour of tomorrow close around noon today. Wind output can't be controlled, so traders need a
            forecast. Every MW of error is settled at often expensive imbalance prices.</p>
        </div>
        <div className="panel">
          <h3>No peeking at the future</h3>
          <p>Each forecast uses only generation data at least 48 hours old. The data is split by time (train 2015–18,
            tune on 2019, test on 2020), never shuffled, so the test year is truly unseen.</p>
        </div>
        <div className="panel">
          <h3>Physics in the features</h3>
          <p>The power in the wind grows with wind speed cubed, until the turbines hit full power and flatten out.
            The model gets wind speed and its cube, plus lags, rolling averages and the calendar.</p>
        </div>
        <div className="panel">
          <h3>Beat the baselines</h3>
          <p>A model only counts if it beats naive guesses: <i>persistence</i> (same as 48 h ago) and <i>seasonal naive</i>{" "}
            (same as a week ago). XGBoost cuts persistence's error by 79%.</p>
        </div>
        <div className="panel">
          <h3>Honest about weather</h3>
          <p>The model was given actual (ERA5) weather in place of a weather forecast, so 79% is an upper bound.
            Without weather it is 11% better. A real system would land in between.</p>
        </div>
        <div className="panel">
          <h3>A safe agent</h3>
          <p>The LLM never writes code. It can only request one of the detector functions and pick from 8 fixed
            cleaning actions. It refers to problems by ID, so the code fills in the exact columns and times.</p>
        </div>
      </div>

      <h2 className="section-title">How the agent was tested</h2>
      <div className="panel section-gap">
        <div className="panel-head"><h2>Standard test: 10 broken files, 84 planted problems</h2>
          <span className="muted small">detection vs the logged ground truth</span></div>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Mode</th><th className="num">Found</th><th className="num">Recall</th><th className="num">Precision</th>
              <th className="num">Fixed correctly</th><th className="num">Median time per file</th></tr></thead>
            <tbody>
              {(evalRuns ?? []).map((run) => {
                const all = evalTotal(run);
                return (
                  <tr key={run.label}>
                    <td><b>{RUN_NAMES[run.label] ?? run.label}</b></td>
                    <td className="num">{all ? `${all.detected} / ${all.truth}` : "–"}</td>
                    <td className="num">{pct(all?.recall)}</td>
                    <td className="num">{pct(all?.precision)}</td>
                    <td className="num">{pct(all?.fixed_correctly)}</td>
                    <td className="num">{fmt(run.runtime_median_s, 1)} s</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="hint">Clear-cut problems: fixed rules already catch them all, so this test can't show what an LLM adds.
          The AI agent here ran on a local 8B model on a laptop CPU, which explains the time.</p>
      </div>

      <div className="grid-2 section-gap">
        <HardTest hardRuns={hardRuns} />
        <FalseAlarmsByType hardRuns={hardRuns} />
      </div>

      <div className="about-grid">
        <div className="panel span-2">
          <h3>Limitations</h3>
          <ul>
            <li>Historical public data (Open Power System Data), ending September 2020.</li>
            <li>Actual weather stands in for weather forecasts, so the accuracy is optimistic.</li>
            <li>Planted problems are cleaner than real-world ones. Even in the hard test, most of the AI's alarms were false, so a human should review its work.</li>
            <li>The P10–P90 range is widened by one fixed amount, set on 2019, so it doesn't widen on harder days.</li>
            <li>Not a trading strategy.</li>
          </ul>
        </div>
        <div className="panel">
          <h3>Built with</h3>
          <ul className="chips">{STACK.map((s) => <li key={s}>{s}</li>)}</ul>
        </div>
      </div>
    </>
  );
}
