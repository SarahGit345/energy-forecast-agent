// Node/Express backend.
//
// What it does:
//   GET  /api/range            first and last forecast timestamp
//   GET  /api/metrics          model metrics (validation and test) from SQLite
//   GET  /api/forecasts        hourly actual + forecasts (+ P10/P90 ranges) for a date range
//   GET  /api/intervals/metrics coverage, width and pinball loss of the P10-P90 ranges
//   GET  /api/error-by-month   average error per month and model (SQL GROUP BY)
//   GET  /api/agent/eval       agent evaluation results (?set=hard for the hard set)
//   GET  /api/config           which LLM is available and the limits in force
//   GET  /api/samples          the corrupted sample files you can run the agent on
//   POST /api/agent/run        start the Python data agent on a sample or an uploaded CSV
//   GET  /api/agent/jobs/:id   status and results of an agent run
//   /runs/...                  report charts and cleaned CSVs of agent runs
//
// The forecasts come from the SQLite file written by `python -m forecast.train`.
// The agent itself stays in Python: the server starts `python -m agent.run` as a
// separate process with a fixed list of arguments (spawn, no shell), so nothing
// a user sends can become a command.
//
// PUBLIC_MODE=1 (set on the hosted demo) adds limits so strangers cannot run up costs:
// smaller uploads, runs per visitor per hour, LLM runs per day, and old runs deleted.

import express from "express";
import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { fileURLToPath } from "node:url";

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
// Same .env as the Python code (keys stay on the server; the browser never sees them).
if (fs.existsSync(path.join(ROOT, ".env"))) process.loadEnvFile(path.join(ROOT, ".env"));
const PYTHON = process.env.PYTHON ?? (process.platform === "win32"
  ? path.join(ROOT, ".venv", "Scripts", "python.exe")
  : path.join(ROOT, ".venv", "bin", "python"));
const STEPS = ["inspect", "diagnose", "plan", "apply", "report"];
const SAMPLES_DIR = path.join(ROOT, "data", "synthetic");
const DIST_DIR = path.join(ROOT, "web", "dist");
const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;
const AGENT_TIMEOUT_MS = 30 * 60 * 1000; // an LLM run takes ~10 min on a laptop CPU

export function createApp({
  dbPath = path.join(ROOT, "data", "processed", "forecasts.sqlite"),
  runsDir = path.join(ROOT, "reports", "web_runs"),
  reportsDir = path.join(ROOT, "reports"),
  runAgent = runPythonAgent,
  env = process.env,
} = {}) {
  const PUBLIC = env.PUBLIC_MODE === "1";
  const limits = {
    maxUploadMb: Number(env.MAX_UPLOAD_MB ?? (PUBLIC ? 5 : 25)),
    maxRows: Number(env.MAX_ROWS ?? 50000),
    runsPerHourPerVisitor: Number(env.RUNS_PER_HOUR ?? (PUBLIC ? 10 : Infinity)),
    llmRunsPerDay: Number(env.LLM_RUNS_PER_DAY ?? (PUBLIC ? 15 : Infinity)), // Groq free tier: ~200k tokens a day
    keepRunsMinutes: Number(env.KEEP_RUNS_MINUTES ?? (PUBLIC ? 60 : Infinity)),
  };
  const provider = (env.LLM_PROVIDER ?? "ollama").toLowerCase();
  const defaults = { ollama: "qwen3:8b", groq: "openai/gpt-oss-120b", openai: "gpt-4o-mini", anthropic: "claude-haiku-5-5" };
  const model = env[`${provider.toUpperCase()}_MODEL`] ?? defaults[provider] ?? "";
  const keyNeeded = { groq: "GROQ_API_KEY", openai: "OPENAI_API_KEY", anthropic: "ANTHROPIC_API_KEY" }[provider];
  const llmConfigured = !keyNeeded || Boolean(env[keyNeeded]);

  const app = express();
  app.set("trust proxy", 1); // behind the host's proxy, req.ip is the visitor's address
  app.use(express.json({ limit: `${limits.maxUploadMb + 1}mb` }));
  const jobs = new Map(); // job id -> { status, step, stepsDone, startedAt, finishedAt, error, dir }
  const visitorRuns = new Map(); // ip -> start times in the last hour
  let llmDay = { date: "", count: 0 };

  const llmRunsLeft = () => {
    const today = new Date().toISOString().slice(0, 10);
    if (llmDay.date !== today) llmDay = { date: today, count: 0 };
    return limits.llmRunsPerDay - llmDay.count;
  };

  // Delete finished runs older than keepRunsMinutes, so a public server's disk never fills up.
  function cleanup() {
    if (!Number.isFinite(limits.keepRunsMinutes)) return;
    const cutoff = Date.now() - limits.keepRunsMinutes * 60000;
    for (const [id, job] of jobs) {
      if (job.status !== "running" && job.finishedAt < cutoff) {
        fs.rmSync(job.dir, { recursive: true, force: true });
        jobs.delete(id);
      }
    }
  }
  if (Number.isFinite(limits.keepRunsMinutes)) setInterval(cleanup, 5 * 60000).unref();

  function openDb() {
    if (!fs.existsSync(dbPath)) return null;
    return new DatabaseSync(dbPath, { readOnly: true });
  }

  function noData(res) {
    res.status(404).json({ error: "No forecasts yet. Run: python -m forecast.train" });
  }

  // ---------------------------------------------------------------- forecasts

  const hasTable = (db, name) =>
    !!db.prepare("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?").get(name);

  app.get("/api/range", (req, res) => {
    const db = openDb();
    if (!db) return noData(res);
    const row = db.prepare("SELECT MIN(utc_timestamp) AS start, MAX(utc_timestamp) AS end FROM forecasts").get();
    db.close();
    res.json(row);
  });

  app.get("/api/metrics", (req, res) => {
    const db = openDb();
    if (!db) return noData(res);
    const rows = db.prepare("SELECT * FROM metrics ORDER BY split, mae_mw").all();
    db.close();
    res.json(rows);
  });

  app.get("/api/forecasts", (req, res) => {
    const { start, end } = req.query;
    if (!DATE_RE.test(start ?? "") || !DATE_RE.test(end ?? "")) {
      return res.status(400).json({ error: "start and end must be dates like 2020-02-10" });
    }
    const db = openDb();
    if (!db) return noData(res);
    // Values are passed as parameters (?), never pasted into the SQL text.
    const rows = db.prepare(`
      SELECT utc_timestamp, model, actual_mw, forecast_mw
      FROM forecasts
      WHERE utc_timestamp >= ? AND utc_timestamp < date(?, '+1 day')
      ORDER BY utc_timestamp`).all(start, end);
    // P10/P90 ranges, if the probabilistic forecast has been run (forecast/quantiles.py).
    const bands = hasTable(db, "forecast_intervals") ? db.prepare(`
      SELECT utc_timestamp, model, p10_mw, p90_mw
      FROM forecast_intervals
      WHERE utc_timestamp >= ? AND utc_timestamp < date(?, '+1 day')`).all(start, end) : [];
    db.close();

    // Long table (one row per hour per model) -> wide (one row per hour).
    const byHour = new Map();
    for (const r of rows) {
      if (!byHour.has(r.utc_timestamp)) byHour.set(r.utc_timestamp, { t: r.utc_timestamp, actual: r.actual_mw });
      byHour.get(r.utc_timestamp)[r.model] = r.forecast_mw;
    }
    for (const b of bands) {
      const row = byHour.get(b.utc_timestamp);
      if (row) { row[`${b.model}_p10`] = b.p10_mw; row[`${b.model}_p90`] = b.p90_mw; }
    }
    res.json([...byHour.values()]);
  });

  app.get("/api/intervals/metrics", (req, res) => {
    const db = openDb();
    if (!db) return noData(res);
    const rows = hasTable(db, "interval_metrics")
      ? db.prepare("SELECT * FROM interval_metrics ORDER BY split, pinball_mw").all() : [];
    db.close();
    res.json(rows);
  });

  // -------------------------------------------------------------------- agent

  function listSamples() {
    if (!fs.existsSync(SAMPLES_DIR)) return [];
    return fs.readdirSync(SAMPLES_DIR).filter((f) => /^corrupt_\d{2}\.csv$/.test(f)).sort();
  }

  app.get("/api/samples", (req, res) => res.json(listSamples()));

  app.get("/api/config", (req, res) => {
    res.json({
      publicMode: PUBLIC,
      llm: { provider, model, available: llmConfigured && llmRunsLeft() > 0, runsLeftToday: Number.isFinite(limits.llmRunsPerDay) ? llmRunsLeft() : null,
        expectedSeconds: provider === "ollama" ? 600 : 60 },
      maxUploadMb: limits.maxUploadMb,
      maxRows: limits.maxRows,
      steps: STEPS,
    });
  });

  app.post("/api/agent/run", (req, res) => {
    const { sample, upload, useLlm = false } = req.body ?? {};
    // One run at a time: a laptop fits one LLM in memory, and a free server has little CPU.
    if ([...jobs.values()].some((j) => j.status === "running")) {
      return res.status(409).json({ error: "The agent is busy with another run. Try again in a minute." });
    }
    const hourAgo = Date.now() - 3600000;
    const mine = (visitorRuns.get(req.ip) ?? []).filter((t) => t > hourAgo);
    if (mine.length >= limits.runsPerHourPerVisitor) {
      return res.status(429).json({ error: `Limit reached: ${limits.runsPerHourPerVisitor} runs per hour. Try again later.` });
    }
    if (useLlm && !llmConfigured) return res.status(400).json({ error: "No LLM is configured on this server." });
    if (useLlm && llmRunsLeft() <= 0) {
      return res.status(429).json({ error: "Today's free LLM runs are used up. Run with rules only, or come back tomorrow." });
    }

    const id = crypto.randomUUID();
    const dir = path.join(runsDir, id);
    fs.mkdirSync(dir, { recursive: true });

    let input;
    if (sample) {
      if (!listSamples().includes(sample)) return res.status(400).json({ error: "Unknown sample" });
      input = path.join(SAMPLES_DIR, sample);
    } else if (upload?.content) {
      const content = String(upload.content);
      const firstLine = content.split(/\r?\n/, 1)[0];
      if (!firstLine.split(",").map((c) => c.trim().replace(/^"|"$/g, "")).includes("utc_timestamp")) {
        return res.status(400).json({ error: "The CSV needs a utc_timestamp column" });
      }
      if (Buffer.byteLength(content) > limits.maxUploadMb * 1024 * 1024) {
        return res.status(413).json({ error: `File too large (limit ${limits.maxUploadMb} MB)` });
      }
      if (content.split("\n").length - 1 > limits.maxRows) {
        return res.status(413).json({ error: `Too many rows (limit ${limits.maxRows.toLocaleString("en-US")})` });
      }
      input = path.join(dir, "input.csv"); // our own file name, never the user's
      fs.writeFileSync(input, content);
    } else {
      return res.status(400).json({ error: "Send a sample name or an uploaded CSV" });
    }

    cleanup();
    visitorRuns.set(req.ip, [...mine, Date.now()]);
    if (useLlm) llmDay.count += 1;
    const job = { status: "running", step: null, stepsDone: [], startedAt: Date.now(), finishedAt: null, error: null,
      dir, useLlm: Boolean(useLlm), model: useLlm ? `${provider}:${model}` : null };
    jobs.set(id, job);
    // Every step before the current one is done (a second plan/apply round moves back, which is shown honestly).
    const onStep = (step) => { job.step = step; job.stepsDone = STEPS.slice(0, Math.max(0, STEPS.indexOf(step))); };
    runAgent({ input, dir, useLlm: Boolean(useLlm), onStep })
      .then(() => { job.status = "done"; job.stepsDone = [...STEPS]; job.step = null; })
      .catch((err) => { job.status = "failed"; job.error = String(err.message ?? err).slice(-2000); })
      .finally(() => { job.finishedAt = Date.now(); });

    res.status(202).json({ id });
  });

  app.get("/api/agent/jobs/:id", (req, res) => {
    const job = jobs.get(req.params.id);
    if (!job) return res.status(404).json({ error: "No such job" });
    const out = {
      status: job.status,
      useLlm: job.useLlm,
      model: job.model,
      step: job.step,
      stepsDone: job.stepsDone,
      elapsedS: Math.round(((job.finishedAt ?? Date.now()) - job.startedAt) / 1000),
      error: job.error,
    };
    if (job.status === "done") {
      const read = (f) => fs.readFileSync(path.join(job.dir, f), "utf-8");
      const charts = fs.existsSync(path.join(job.dir, "charts"))
        ? fs.readdirSync(path.join(job.dir, "charts")).filter((f) => f.endsWith(".png"))
        : [];
      const cleaned = fs.readdirSync(job.dir).find((f) => f.endsWith("_clean.csv"));
      out.log = JSON.parse(read("cleaning_log.json"));
      out.report = read("eda_report.md");
      out.base = `/runs/${req.params.id}/`;
      out.charts = charts.map((c) => `${out.base}charts/${c}`);
      out.cleanedCsv = cleaned ? `${out.base}${cleaned}` : null;
    }
    res.json(out);
  });

  app.use("/runs", express.static(runsDir));

  // ------------------------------------------- saved results for the Overview and Method pages

  // Agent evaluation summary (written by python -m eval.evaluate_agent); per-file detail left out.
  // ?set=hard returns the hard evaluation (subtle problems + real decoys, high-sensitivity detectors).
  app.get("/api/agent/eval", (req, res) => {
    const hard = req.query.set === "hard";
    const file = path.join(reportsDir, hard ? "agent_eval_hard_results.json" : "agent_eval_results.json");
    if (!fs.existsSync(file)) {
      return res.status(404).json({ error: `No evaluation yet. Run: python -m eval.evaluate_agent${hard ? " --hard" : ""}` });
    }
    const runs = JSON.parse(fs.readFileSync(file, "utf8"));
    res.json(runs.map(({ label, table, runtime_median_s, runtime_p95_s, damaged_cells, per_file }) => ({
      label, table, runtime_median_s, runtime_p95_s, damaged_cells: damaged_cells ?? null, files: per_file?.length ?? null,
    })));
  });

  // Average error per month and model, computed in SQL (the same query as in the README).
  app.get("/api/error-by-month", (req, res) => {
    const db = openDb();
    if (!db) return noData(res);
    const rows = db.prepare(`
      SELECT substr(utc_timestamp, 1, 7)          AS month,
             model,
             AVG(ABS(forecast_mw - actual_mw))    AS mae_mw,
             COUNT(*)                             AS hours
      FROM forecasts
      WHERE actual_mw IS NOT NULL AND forecast_mw IS NOT NULL
      GROUP BY month, model
      ORDER BY month`).all();
    db.close();
    const byMonth = new Map();
    for (const r of rows) {
      if (!byMonth.has(r.month)) byMonth.set(r.month, { month: r.month });
      byMonth.get(r.month)[r.model] = r.mae_mw;
    }
    res.json([...byMonth.values()]);
  });

  // Only these four charts from reports/ are public; nothing else in that folder is served.
  const FIGURES = new Set(["forecast_error_by_hour_month.png", "forecast_feature_importance.png",
    "forecast_power_curve.png", "forecast_sample_weeks.png"]);
  app.get("/figures/:name", (req, res) => {
    const file = path.join(reportsDir, req.params.name);
    if (!FIGURES.has(req.params.name) || !fs.existsSync(file)) return res.status(404).end();
    res.sendFile(file);
  });

  // ---------------------------------------------------- built React app (npm run build)

  if (fs.existsSync(DIST_DIR)) {
    app.use(express.static(DIST_DIR));
    app.get(/^\/(?!api|runs|figures).*/, (req, res) => res.sendFile(path.join(DIST_DIR, "index.html")));
  }
  return app;
}

/** Start `python -m agent.run` and resolve when it finishes. Reports each graph step via onStep. */
function runPythonAgent({ input, dir, useLlm, onStep = () => {} }) {
  const args = ["-m", "agent.run", "--file", input, "--out", dir, "--clean-dir", dir];
  if (!useLlm) args.push("--no-llm");
  return new Promise((resolve, reject) => {
    const child = spawn(PYTHON, args, {
      cwd: ROOT, env: { ...process.env, AGENT_PROGRESS: "1", PYTHONUNBUFFERED: "1" },
    });
    let stderr = "";
    let buffer = "";
    const timer = setTimeout(() => child.kill(), AGENT_TIMEOUT_MS);
    child.stdout.on("data", (chunk) => {
      buffer += chunk;
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop();
      for (const line of lines) {
        const m = line.match(/^\[step\] (\w+)/);
        if (m) onStep(m[1]);
      }
    });
    child.stderr.on("data", (chunk) => { stderr = (stderr + chunk).slice(-20000); });
    child.on("error", (err) => { clearTimeout(timer); reject(err); });
    child.on("close", (code) => {
      clearTimeout(timer);
      code === 0 ? resolve() : reject(new Error(stderr || `agent exited with code ${code}`));
    });
  });
}
