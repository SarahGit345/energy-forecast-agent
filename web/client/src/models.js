import { useEffect, useState } from "react";

// Same colours and names as the Python charts: colour follows the model, never its rank.
export const MODELS = {
  actual: { label: "Actual", color: "#191919" },
  xgboost: { label: "XGBoost", color: "#257de0" },
  persistence: { label: "Persistence (48 h)", color: "#f47230" },
  seasonal_naive: { label: "Seasonal naive (1 week)", color: "#00b894" },
  xgboost_no_weather: { label: "XGBoost, no weather", color: "#f2a600" },
};

export const FORECAST_MODELS = ["xgboost", "xgboost_no_weather", "persistence", "seasonal_naive"];

export const fmt = (x, digits = 0) =>
  x == null || Number.isNaN(x) ? "–" : x.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits });

export async function getJson(url, options) {
  const res = await fetch(url, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error ?? `Request failed (${res.status})`);
  return body;
}

// Saved results shown on the Home and How-it-works pages: test metrics, forecast ranges and the agent evaluations.
export function useResults() {
  const [state, setState] = useState({ metrics: null, evalRuns: null, hardRuns: null, bands: null, error: null });
  useEffect(() => {
    Promise.all([
      getJson("/api/metrics"),
      getJson("/api/agent/eval").catch(() => []),
      getJson("/api/agent/eval?set=hard").catch(() => []),
      getJson("/api/intervals/metrics").catch(() => []),
    ])
      .then(([metrics, evalRuns, hardRuns, bands]) => setState({ metrics, evalRuns, hardRuns, bands, error: null }))
      .catch((e) => setState({ metrics: [], evalRuns: [], hardRuns: [], bands: [], error: e.message }));
  }, []);
  return state;
}

export const isRules = (run) => run?.label?.startsWith("rules_only");

export const testMetric = (metrics, model) => metrics?.find((m) => m.split === "test" && m.model === model);
export const evalTotal = (run) => run?.table.find((r) => r.type === "all");
export const pct = (x, digits = 0) => (x == null ? "–" : `${fmt(x * 100, digits)}%`);
