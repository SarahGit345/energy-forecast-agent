// Backend tests with Node's built-in test runner:  npm test
// They use a tiny SQLite file and a fake agent, so no Python or LLM is needed.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";
import { createApp } from "./app.js";

function makeDb() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "efa-"));
  const dbPath = path.join(dir, "f.sqlite");
  const db = new DatabaseSync(dbPath);
  db.exec(`CREATE TABLE forecasts (utc_timestamp TEXT, model TEXT, actual_mw REAL, forecast_mw REAL);
           CREATE TABLE metrics (model TEXT, split TEXT, mae_mw REAL, rmse_mw REAL, nmae_capacity_pct REAL, nmae_mean_pct REAL, created_at TEXT);
           INSERT INTO forecasts VALUES ('2020-01-01T00:00:00Z','xgboost',100,110), ('2020-01-01T00:00:00Z','persistence',100,80),
                                        ('2020-01-02T00:00:00Z','xgboost',200,190), ('2020-01-03T00:00:00Z','xgboost',300,300);
           INSERT INTO metrics VALUES ('xgboost','test',10,12,1.5,5,'now');`);
  db.close();
  return { dir, dbPath };
}

async function withServer(options, fn) {
  const server = createApp(options).listen(0);
  const base = `http://localhost:${server.address().port}`;
  try { await fn(base); } finally { server.close(); }
}

test("forecasts are returned wide and filtered by date (end date included)", async () => {
  const { dir, dbPath } = makeDb();
  await withServer({ dbPath, runsDir: dir }, async (base) => {
    const rows = await (await fetch(`${base}/api/forecasts?start=2020-01-01&end=2020-01-02`)).json();
    assert.equal(rows.length, 2);
    assert.deepEqual(rows[0], { t: "2020-01-01T00:00:00Z", actual: 100, xgboost: 110, persistence: 80 });
    const metrics = await (await fetch(`${base}/api/metrics`)).json();
    assert.equal(metrics[0].mae_mw, 10);
  });
});

test("P10/P90 ranges are merged into the hourly rows when present", async () => {
  const { dir, dbPath } = makeDb();
  const db = new DatabaseSync(dbPath);
  db.exec(`CREATE TABLE forecast_intervals (utc_timestamp TEXT, model TEXT, actual_mw REAL, p10_mw REAL, p50_mw REAL, p90_mw REAL);
           CREATE TABLE interval_metrics (model TEXT, split TEXT, coverage_pct REAL, width_mw REAL, pinball_mw REAL, hours INTEGER);
           INSERT INTO forecast_intervals VALUES ('2020-01-01T00:00:00Z','xgboost',100,90,105,130);
           INSERT INTO interval_metrics VALUES ('xgboost','test',79.8,5740,570,6576);`);
  db.close();
  await withServer({ dbPath, runsDir: dir }, async (base) => {
    const rows = await (await fetch(`${base}/api/forecasts?start=2020-01-01&end=2020-01-02`)).json();
    assert.equal(rows[0].xgboost_p10, 90);
    assert.equal(rows[0].xgboost_p90, 130);
    assert.equal(rows[1].xgboost_p10, undefined);
    const m = await (await fetch(`${base}/api/intervals/metrics`)).json();
    assert.equal(m[0].coverage_pct, 79.8);
  });
});

test("error by month is grouped in SQL", async () => {
  const { dir, dbPath } = makeDb();
  await withServer({ dbPath, runsDir: dir }, async (base) => {
    const rows = await (await fetch(`${base}/api/error-by-month`)).json();
    assert.equal(rows.length, 1);
    assert.equal(rows[0].month, "2020-01");
    assert.equal(rows[0].xgboost, (10 + 10 + 0) / 3);
    assert.equal(rows[0].persistence, 20);
  });
});

test("bad dates are rejected", async () => {
  const { dir, dbPath } = makeDb();
  await withServer({ dbPath, runsDir: dir }, async (base) => {
    const res = await fetch(`${base}/api/forecasts?start=2020-01-01';DROP TABLE forecasts;--&end=2020-01-02`);
    assert.equal(res.status, 400);
  });
});

test("missing database gives a clear message", async () => {
  await withServer({ dbPath: "nope.sqlite", runsDir: os.tmpdir() }, async (base) => {
    const res = await fetch(`${base}/api/range`);
    assert.equal(res.status, 404);
    assert.match((await res.json()).error, /forecast\.train/);
  });
});

test("agent run: upload is validated, job finishes, one run at a time", async () => {
  const { dir, dbPath } = makeDb();
  let release;
  const fakeAgent = ({ dir: runDir }) => new Promise((resolve) => {
    release = () => {
      fs.writeFileSync(path.join(runDir, "cleaning_log.json"), JSON.stringify({ issues: [], log: [], unresolved: [], runtime_s: 1 }));
      fs.writeFileSync(path.join(runDir, "eda_report.md"), "# Report");
      resolve();
    };
  });
  await withServer({ dbPath, runsDir: dir, runAgent: fakeAgent }, async (base) => {
    const post = (body) => fetch(`${base}/api/agent/run`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    assert.equal((await post({ upload: { name: "x.csv", content: "time,value\n1,2" } })).status, 400);
    assert.equal((await post({ sample: "../../secret.csv" })).status, 400);

    const res = await post({ upload: { name: "x.csv", content: "utc_timestamp,value\n2020-01-01T00:00:00Z,1" } });
    assert.equal(res.status, 202);
    const { id } = await res.json();
    assert.equal((await post({ upload: { name: "y.csv", content: "utc_timestamp,v\n" } })).status, 409);

    release();
    await new Promise((r) => setTimeout(r, 50));
    const job = await (await fetch(`${base}/api/agent/jobs/${id}`)).json();
    assert.equal(job.status, "done");
    assert.equal(job.report, "# Report");
  });
});

test("agent evaluation summary and whitelisted figures", async () => {
  const { dir, dbPath } = makeDb();
  fs.writeFileSync(path.join(dir, "agent_eval_results.json"), JSON.stringify([
    { label: "rules_only", table: [{ type: "all", recall: 1 }], runtime_median_s: 2, runtime_p95_s: 3, per_file: [1, 2] }]));
  fs.writeFileSync(path.join(dir, "forecast_power_curve.png"), "png");
  fs.writeFileSync(path.join(dir, "secret.txt"), "no");
  await withServer({ dbPath, runsDir: dir, reportsDir: dir }, async (base) => {
    const runs = await (await fetch(`${base}/api/agent/eval`)).json();
    assert.equal(runs[0].label, "rules_only");
    assert.equal(runs[0].per_file, undefined);
    assert.equal((await fetch(`${base}/figures/forecast_power_curve.png`)).status, 200);
    assert.equal((await fetch(`${base}/figures/secret.txt`)).status, 404);
  });
});

test("public mode: config hides keys, limits runs per visitor and LLM runs per day", async () => {
  const { dir, dbPath } = makeDb();
  const env = { PUBLIC_MODE: "1", LLM_PROVIDER: "groq", GROQ_API_KEY: "secret", RUNS_PER_HOUR: "2", LLM_RUNS_PER_DAY: "1" };
  const runAgent = async ({ dir: out, onStep }) => { onStep("inspect"); onStep("report"); fs.writeFileSync(path.join(out, "x"), ""); };
  await withServer({ dbPath, runsDir: dir, reportsDir: dir, runAgent, env }, async (base) => {
    const cfg = await (await fetch(`${base}/api/config`)).json();
    assert.equal(cfg.publicMode, true);
    assert.equal(cfg.llm.model, "openai/gpt-oss-120b");
    assert.equal(cfg.llm.available, true);
    assert.ok(!JSON.stringify(cfg).includes("secret"));
    const sample = (await (await fetch(`${base}/api/samples`)).json())[0];
    const post = (body) => fetch(`${base}/api/agent/run`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const wait = () => new Promise((r) => setTimeout(r, 50));
    assert.equal((await post({ sample, useLlm: true })).status, 202);
    await wait();
    assert.equal((await post({ sample, useLlm: true })).status, 429); // LLM runs for today used up
    assert.equal((await post({ sample })).status, 202);
    await wait();
    assert.equal((await post({ sample })).status, 429); // 2 runs per hour for this visitor
  });
});
