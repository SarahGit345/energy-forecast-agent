// Shared chart pieces so every chart in the app looks and behaves the same.
// Colours follow the entity (a model, a pipeline), never its rank; text uses
// text colours, and a coloured swatch beside it carries the identity.

export const AXIS = { stroke: "#c2c7cf", tick: { fill: "#5f6670", fontSize: 12 }, tickLine: false };
export const GRID = { stroke: "#eef0f3" };

// The two pipelines compared in the agent evaluation.
export const PIPELINES = {
  rules: { label: "Rules only", color: "#9aa3ad" },
  ai: { label: "AI agent", color: "#257de0" },
};

// One tooltip for the whole app: title, then one row per series with swatch, name and value.
export function ChartTooltip({ active, payload, label, labelFormatter, valueFormatter, hideNames = [] }) {
  if (!active || !payload?.length) return null;
  const rows = payload.filter((p) => p.value != null && !hideNames.includes(p.name));
  if (!rows.length) return null;
  return (
    <div className="chart-tip">
      <div className="chart-tip-title">{labelFormatter ? labelFormatter(label, payload) : label}</div>
      {rows.map((p) => (
        <div key={p.dataKey?.toString() ?? p.name} className="chart-tip-row">
          <span className="swatch" style={{ background: p.color ?? p.payload?.fill ?? p.stroke }} />
          <span className="chart-tip-name">{p.name}</span>
          <span className="chart-tip-value">{valueFormatter ? valueFormatter(p.value, p) : p.value}</span>
        </div>
      ))}
    </div>
  );
}

// A small legend in HTML (clearer than the built-in one, and it wraps nicely).
export function Legend({ items }) {
  return (
    <ul className="legend">
      {items.map((it) => (
        <li key={it.label}>
          <span className={`swatch${it.kind === "band" ? " swatch-band" : ""}${it.kind === "dash" ? " swatch-dash" : ""}`}
                style={{ background: it.kind === "dash" ? undefined : it.color, borderColor: it.color }} />
          {it.label}
        </li>
      ))}
    </ul>
  );
}

// A thin progress-style bar for KPI cards: value out of a maximum, with an optional target tick.
export function Meter({ value, max = 1, color = "#257de0", target }) {
  const w = Math.max(0, Math.min(1, value / max)) * 100;
  return (
    <div className="meter" aria-hidden="true">
      <div className="meter-fill" style={{ width: `${w}%`, background: color }} />
      {target != null && <div className="meter-target" style={{ left: `${(target / max) * 100}%` }} />}
    </div>
  );
}
