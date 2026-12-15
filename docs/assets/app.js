/* Interactive results of the EV share forecasting project.
   Data: window.SITE_DATA, written by docs/scripts/export_data.py from DE/ and IT/results. */
"use strict";

const D = window.SITE_DATA;
const C = D.countries;
const COUNTRIES = ["IT", "DE"];
const COUNTRY_NAMES = { DE: "Germany", IT: "Italy" };
const TARGETS = ["bev_share", "phev_share", "hev_share"];
const TARGET_NAMES = { bev_share: "BEV", phev_share: "PHEV", hev_share: "HEV" };
const MODELS = ["seasonal_naive", "elasticnet", "lightgbm", "mistral"];
const ML_MODELS = ["elasticnet", "lightgbm"];
const MODEL_NAMES = { seasonal_naive: "Seasonal Naive", elasticnet: "ElasticNet", lightgbm: "LightGBM", mistral: "Mistral 7B" };
const MODEL_VAR = { seasonal_naive: "--baseline", elasticnet: "--series-1", lightgbm: "--series-2", mistral: "--series-3" };
const TARGET_VAR = { bev_share: "--series-1", phev_share: "--series-2", hev_share: "--series-3" };
const COUNTRY_VAR = { DE: "--series-1", IT: "--series-2" };
const DRIVERS = {
  cost_petrol_100km: ["Petrol running cost per 100 km", "EUR"],
  cost_diesel_100km: ["Diesel running cost per 100 km", "EUR"],
  cost_ev_100km: ["BEV running cost per 100 km", "EUR"],
  charging_points_per_100k: ["Public charging points per 100k inhabitants", "points"],
  incentive_amount_bev: ["Max public grant, BEV", "EUR"],
  incentive_amount_phev: ["Max public grant, PHEV", "EUR"],
  incentive_amount_hev: ["Max public grant, HEV", "EUR"],
};
const FEATURE_BASE = {
  bev_share: "BEV share", phev_share: "PHEV share", hev_share: "HEV share",
  cost_petrol_100km: "Petrol cost", cost_diesel_100km: "Diesel cost", cost_ev_100km: "BEV cost",
  charging_points_per_100k: "Charging points",
  incentive_amount_bev: "Grant BEV", incentive_amount_phev: "Grant PHEV", incentive_amount_hev: "Grant HEV",
  incentive_announced_bev: "Announced BEV", incentive_announced_phev: "Announced PHEV", incentive_announced_hev: "Announced HEV",
  month_sin: "Month (sin)", month_cos: "Month (cos)",
};
const PLOT_CONFIG = { displayModeBar: false, responsive: true };

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
// numbers pre-formatted for hover text (Plotly does not format customdata reliably)
const signed = (v) => (v === null || v === undefined ? "–" : (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2));
const fmtP = (p) => (p === null || p === undefined ? "–" : p < 0.001 ? "<0.001" : p.toFixed(3));
const monthLabel = (ym) => new Date(ym + "-01T00:00:00").toLocaleDateString("en-GB", { month: "short", year: "numeric" });
// pure string arithmetic on "YYYY-MM": no Date objects, so no time-zone shifts
const addMonths = (ym, k) => {
  const n = +ym.slice(0, 4) * 12 + (+ym.slice(5, 7) - 1) + k;
  return `${Math.floor(n / 12)}-${String((n % 12) + 1).padStart(2, "0")}`;
};
const by = (arr, key, asc = true) => [...arr].sort((a, b) => (asc ? 1 : -1) * ((a[key] ?? Infinity) - (b[key] ?? Infinity)));

function prettyFeature(name) {
  let rest = name, lag = "";
  const m = rest.match(/_lag(\d+)$/);
  if (m) { lag = ` (t−${m[1]})`; rest = rest.slice(0, m.index); }
  let diff = "";
  if (rest.endsWith("_diff1")) { diff = " Δ"; rest = rest.slice(0, -6); }
  else if (rest.endsWith("_diff2")) { diff = " Δ²"; rest = rest.slice(0, -6); }
  return (FEATURE_BASE[rest] || rest) + diff + lag;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "style") node.style.cssText = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) {
    if (c === null || c === undefined) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

/** Segmented control: options = [[value, label], ...]. */
function segmented(id, options, initial, onChange) {
  const root = $(id);
  root.replaceChildren();
  let value = initial;
  const buttons = options.map(([v, label]) => {
    const b = el("button", { type: "button", "aria-pressed": String(v === value) }, label);
    b.addEventListener("click", () => {
      value = v;
      buttons.forEach((x, i) => x.setAttribute("aria-pressed", String(options[i][0] === v)));
      onChange(v);
    });
    root.append(b);
    return b;
  });
  return () => value;
}

function layout(extra = {}) {
  const axis = { gridcolor: css("--grid"), linecolor: css("--axis"), tickcolor: css("--axis"), zeroline: false,
                 tickfont: { color: css("--text-secondary"), size: 11 }, title: { font: { size: 12, color: css("--text-secondary") } } };
  const base = {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: css("--font") || "sans-serif", color: css("--text-secondary"), size: 12 },
    margin: { l: 52, r: 16, t: 8, b: 36 },
    hoverlabel: { bgcolor: css("--surface-1"), bordercolor: css("--border"), font: { color: css("--text-primary"), size: 12 } },
    legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom", font: { color: css("--text-primary"), size: 12 } },
    showlegend: true,
  };
  const out = { ...base, ...extra };
  out.xaxis = { ...axis, ...(extra.xaxis || {}) };
  out.yaxis = { ...axis, ...(extra.yaxis || {}) };
  return out;
}

const draw = (id, traces, lay) => Plotly.react($(id), traces, lay, PLOT_CONFIG);

function table(id, columns, rows, opts = {}) {
  // columns: [{key, label, fmt?: (v,row)=>string|Node, left?: bool, sort?: bool}]
  const t = $(id);
  t.replaceChildren();
  const thead = el("thead");
  const tr = el("tr");
  columns.forEach((c) => {
    const th = el("th", { class: c.left ? "left" : "" }, c.label);
    if (opts.sortable) {
      if (opts.sort && opts.sort.key === c.key) th.classList.add("sorted", opts.sort.asc ? "asc" : "desc");
      th.addEventListener("click", () => opts.onSort(c.key));
    }
    tr.append(th);
  });
  thead.append(tr);
  const tbody = el("tbody");
  rows.forEach((r) => {
    const row = el("tr", { class: r._class || "" });
    columns.forEach((c) => {
      const v = c.fmt ? c.fmt(r[c.key], r) : r[c.key];
      row.append(el("td", { class: c.left ? "left" : "" }, v));
    });
    tbody.append(row);
  });
  t.append(thead, tbody);
}

const metricsOf = (cc) => C[cc].metrics.map((m) => ({ ...m, country: cc }));
const ALL_METRICS = COUNTRIES.flatMap(metricsOf);
const MAIN_METRICS = ALL_METRICS.filter((m) => ["none", "A", "B"].includes(m.config));
const metric = (cc, target, model, config) =>
  ALL_METRICS.find((m) => m.country === cc && m.target === target && m.model === model && m.config === (model === "seasonal_naive" ? "none" : config));

/** Share (%) of the total squared error produced by the three worst months. */
function top3Share(cc, target, model, config) {
  const cfg = model === "seasonal_naive" ? "none" : config;
  const sq = C[cc].forecasts.filter((f) => f.target === target && f.model === model && f.config === cfg)
    .map((f) => f.error ** 2).sort((a, b) => b - a);
  const total = sq.reduce((s, v) => s + v, 0);
  return total ? (100 * (sq[0] + sq[1] + sq[2])) / total : null;
}

/** Dotted vertical lines at the start of every incentive regime after `from` (YYYY-MM). */
function incentiveLines(cc, from) {
  const starts = [...new Set(regimesInRange(cc).map((r) => r.active_from.slice(0, 7)))].filter((d) => d >= from);
  return starts.map((d) => ({ type: "line", x0: d + "-01", x1: d + "-01", yref: "paper", y0: 0, y1: 1, layer: "below",
                              line: { color: css("--axis"), width: 1, dash: "dot" } }));
}

function modelLabel(model, config) {
  return model === "seasonal_naive" ? MODEL_NAMES[model] : `${MODEL_NAMES[model]} · ${config}`;
}
// null / undefined (the baseline has no test) must never count as significant: null < 0.05 is true in JS
const isSig = (p) => typeof p === "number" && p < 0.05;
function sigMark(p) {
  return isSig(p) ? el("span", { class: "sig", title: "p < 0.05" }, " ●") : null;
}

// ---------------------------------------------------------------------------
// derived facts (computed, never typed by hand)
// ---------------------------------------------------------------------------
const FACTS = (() => {
  const series = COUNTRIES.flatMap((cc) => TARGETS.map((t) => ({ cc, t })));
  const best = series.map(({ cc, t }) => {
    const cands = MAIN_METRICS.filter((m) => m.country === cc && m.target === t && m.model !== "seasonal_naive");
    const b = by(cands, "mase")[0];
    return { cc, t, ...b };
  });
  const mlBest = series.map(({ cc, t }) =>
    by(MAIN_METRICS.filter((m) => m.country === cc && m.target === t && ML_MODELS.includes(m.model)), "mase")[0]);
  const abPairs = [];
  COUNTRIES.forEach((cc) => TARGETS.forEach((t) => ["elasticnet", "lightgbm", "mistral"].forEach((model) => {
    const a = metric(cc, t, model, "A"), b = metric(cc, t, model, "B");
    if (a && b) abPairs.push({ cc, t, model, a: a.mase, b: b.mase, aMae: a.mae, bMae: b.mae });
  })));
  const selection = COUNTRIES.flatMap((cc) => C[cc].selection.map((s) => ({ ...s, country: cc })));
  const drivers = [...new Set(selection.map((s) => s.feature))];
  const sigDrivers = [...new Set(selection.filter((s) => s.evidence && s.evidence !== "none").map((s) => s.feature))];
  const mistral = series.map(({ cc, t }) => ({ cc, t, a: metric(cc, t, "mistral", "A"), b: metric(cc, t, "mistral", "B") }));
  const trained = MAIN_METRICS.filter((m) => ML_MODELS.includes(m.model));
  const r2 = trained.map((m) => m.r2_oos);
  const univariateBest = mlBest.filter((m) => m.config === "A").length;
  const top3DE = trained.filter((m) => m.country === "DE").map((m) => top3Share("DE", m.target, m.model, m.config));
  const top3IT = trained.filter((m) => m.country === "IT").map((m) => top3Share("IT", m.target, m.model, m.config));
  const featCount = Object.fromEntries(COUNTRIES.map((cc) => [cc, new Set(C[cc].selection.map((x) => x.feature)).size]));
  return { series, best, mlBest, abPairs, selection, drivers, sigDrivers, mistral, trained, r2, univariateBest, top3DE, top3IT, featCount };
})();

// ---------------------------------------------------------------------------
// 1. overview
// ---------------------------------------------------------------------------
function renderOverview() {
  const { mlBest, sigDrivers, featCount, r2, univariateBest, top3DE, top3IT, mistral } = FACTS;
  const range = [Math.min(...mlBest.map((m) => m.mase)), Math.max(...mlBest.map((m) => m.mase))];
  const mlSig = mlBest.filter((m) => isSig(m.dm_abs_p)).length;
  const r2Max = Math.max(...r2), r2Neg = r2.filter((v) => v < 0).length;
  const shock = [Math.min(...top3DE), Math.max(...top3DE)], shockIT = [Math.min(...top3IT), Math.max(...top3IT)];
  const featLabel = COUNTRIES.map((cc) => `${featCount[cc]} in ${COUNTRY_NAMES[cc]}`).join(", ");
  const kpis = [
    [String(D.meta.n_forecasts), `out-of-sample forecasts per series (${monthLabel(D.meta.first_forecast)} – ${monthLabel(D.meta.last_month)})`],
    [`${fmt(range[0])}–${fmt(range[1])}`, "MASE of the best trained model per series (below 1 = better than the Seasonal Naive)"],
    [`≤ ${fmt(r2Max)}`, "R²oos against a random walk with drift: little gain over \"last value plus trend\""],
    [`${sigDrivers.length}`, `exogenous features with significant evidence after BH correction (${featLabel})`],
    [`${Math.round(shock[0])}–${Math.round(shock[1])}%`, "of the German squared error comes from just three months"],
  ];
  $("kpis").replaceChildren(...kpis.map(([v, l]) => el("div", { class: "kpi" }, el("div", { class: "value" }, v), el("div", { class: "label" }, l))));

  const mA = mistral.map((m) => m.a.mase);
  const items = [
    ["Trained models beat the Seasonal Naive. ",
     `The best ElasticNet or LightGBM model reaches a MASE of ${fmt(range[0])}–${fmt(range[1])}, significantly better than the benchmark in ${mlSig} of 6 series (Diebold-Mariano on absolute errors).`],
    ["But they barely beat a random walk with drift. ",
     `R²oos is at most ${fmt(r2Max)} and negative in ${r2Neg} of ${r2.length} trained configurations: most of the gain comes from starting at the last observed value.`],
    ["History is enough one month ahead. ",
     `The best model is univariate (A) in ${univariateBest} of 6 series, and no running-cost, charging or incentive feature passes the Clark-West test after Benjamini-Hochberg correction.`],
    ["A few policy shocks dominate the German errors. ",
     `The three worst months carry ${Math.round(shock[0])}–${Math.round(shock[1])}% of the squared error of the German trained models, against ${Math.round(shockIT[0])}–${Math.round(shockIT[1])}% in Italy (about 29% expected for Gaussian errors).`],
    ["A prompted 7B LLM repeats last year's value. ",
     `Mistral scores a MASE of ${fmt(Math.min(...mA))}–${fmt(Math.max(...mA))}, close to the Seasonal Naive it implicitly copies; adding the features to the prompt mostly makes it worse.`],
  ];
  $("takeaways").replaceChildren(...items.map(([b, t]) => el("li", {}, el("b", {}, b), t)));
  $("footer-last").textContent = monthLabel(D.meta.last_month);
}

// ---------------------------------------------------------------------------
// 2. data
// ---------------------------------------------------------------------------
const dataState = { country: "IT", incentives: true };

function regimeColor(amount, max) {
  if (!amount) return css("--grid");
  const steps = ["--seq-1", "--seq-2", "--seq-3", "--seq-4"];
  return css(steps[Math.min(3, Math.floor((amount / max) * 3.999))]);
}

function regimesInRange(cc) {
  const first = D.meta.first_month + "-01", last = addMonths(D.meta.last_month, 1) + "-01";
  return C[cc].incentives
    .map((r) => ({ ...r, from: r.active_from < first ? first : r.active_from, to: !r.active_to || r.active_to > last ? last : r.active_to }))
    .filter((r) => r.from < r.to);
}

function renderData() {
  const cc = dataState.country;
  const lv = C[cc].levels;
  const x = lv.map((r) => r.date + "-01");
  const range = [D.meta.first_month + "-01", D.meta.last_month + "-01"];
  const traces = TARGETS.map((t) => ({
    x, y: lv.map((r) => r[t]), name: TARGET_NAMES[t], mode: "lines",
    line: { color: css(TARGET_VAR[t]), width: 2 }, hovertemplate: "%{y:.1f}%",
  }));
  const regimes = regimesInRange(cc);
  const maxBev = Math.max(...C.DE.incentives.concat(C.IT.incentives).map((r) => r.bev_public_max_eur || 0));
  const shapes = dataState.incentives ? regimes.filter((r) => r.bev_public_max_eur > 0).map((r) => ({
    type: "rect", xref: "x", yref: "paper", x0: r.from, x1: r.to, y0: 0, y1: 1, layer: "below",
    fillcolor: regimeColor(r.bev_public_max_eur, maxBev), opacity: 0.18, line: { width: 0 },
  })) : [];
  draw("chart-shares", traces, layout({
    hovermode: "x unified", shapes,
    yaxis: { title: { text: "share of new registrations (%)" }, ticksuffix: "%" },
    xaxis: { range, hoverformat: "%b %Y" },
  }));

  const strip = regimes.map((r) => {
    const months = [];
    for (let d = r.from.slice(0, 7); d + "-01" <= r.to; d = addMonths(d, 1)) months.push(d + "-15");
    const text = `<b>${r.name}</b><br>${r.active_from} → ${r.active_to || "ongoing"}<br>` +
      `BEV ${r.bev_public_max_eur ?? 0} € · PHEV ${r.phev_public_max_eur ?? 0} € · HEV ${r.hev_public_max_eur ?? 0} €<br>buyers: ${r.eligible_buyers}`;
    return { x: months, y: months.map(() => 0), mode: "lines", line: { color: regimeColor(r.bev_public_max_eur, maxBev), width: 18 },
             hovertemplate: text + "<extra></extra>", showlegend: false };
  });
  // thin surface gaps between regimes: draw boundaries
  const gaps = regimes.map((r) => ({ type: "line", x0: r.from, x1: r.from, y0: -1, y1: 1, line: { color: css("--surface-1"), width: 2 } }));
  draw("chart-regimes", strip, layout({
    hovermode: "closest", showlegend: false, shapes: gaps, margin: { l: 52, r: 16, t: 0, b: 4 },
    yaxis: { visible: false, range: [-1, 1], fixedrange: true }, xaxis: { range, showgrid: false, showticklabels: false, ticks: "" },
  }));

  const drv = $("driver-select").value;
  const [label, unit] = DRIVERS[drv];
  const isStep = drv.startsWith("incentive");
  draw("chart-driver", COUNTRIES.map((c) => ({
    x: C[c].levels.map((r) => r.date + "-01"), y: C[c].levels.map((r) => r[drv]), name: COUNTRY_NAMES[c], mode: "lines",
    line: { color: css(COUNTRY_VAR[c]), width: 2, shape: isStep ? "hv" : "linear" }, hovertemplate: `%{y:,.2f} ${unit}`,
  })), layout({ hovermode: "x unified", yaxis: { title: { text: `${label} (${unit})` } }, xaxis: { range, hoverformat: "%b %Y" } }));
}

function setupData() {
  $("data-span").textContent = `${monthLabel(D.meta.first_month)} to ${monthLabel(D.meta.last_month)}`;
  segmented("data-country", COUNTRIES.map((c) => [c, COUNTRY_NAMES[c]]), dataState.country, (v) => { dataState.country = v; renderData(); });
  $("data-incentives").addEventListener("change", (e) => { dataState.incentives = e.target.checked; renderData(); });
  const sel = $("driver-select");
  Object.entries(DRIVERS).forEach(([k, [label]]) => sel.append(el("option", { value: k }, label)));
  sel.addEventListener("change", renderData);
}

// ---------------------------------------------------------------------------
// 3. method
// ---------------------------------------------------------------------------
const FC_DATES = [...new Set(C.DE.forecasts.map((f) => f.date))].sort();
let originIdx = 0, playTimer = null;

function renderOrigin() {
  const target = FC_DATES[originIdx];
  const origin = addMonths(target, -1);
  $("origin-label").textContent = monthLabel(origin);
  const lv = C.DE.levels;
  const train = lv.filter((r) => r.date <= origin), future = lv.filter((r) => r.date > origin);
  const next = lv.find((r) => r.date === target);
  const preds = C.DE.forecasts.filter((f) => f.target === "bev_share" && f.model === "lightgbm" && f.config === "A" && f.date <= target);
  const range = [D.meta.first_month + "-01", D.meta.last_month + "-01"];
  draw("chart-origin", [
    { x: train.map((r) => r.date + "-01"), y: train.map((r) => r.bev_share), name: "training data (≤ T)", mode: "lines",
      line: { color: css("--series-1"), width: 2 }, hovertemplate: "%{y:.1f}%<extra>training</extra>" },
    { x: future.map((r) => r.date + "-01"), y: future.map((r) => r.bev_share), name: "future (unseen)", mode: "lines",
      line: { color: css("--axis"), width: 1.5 }, opacity: 0.6, hovertemplate: "%{y:.1f}%<extra>unseen</extra>" },
    { x: preds.map((f) => f.date + "-01"), y: preds.map((f) => f.y_pred), name: "LightGBM forecasts so far", mode: "markers",
      marker: { color: css("--series-2"), size: 6, line: { color: css("--surface-1"), width: 1 } }, hovertemplate: "%{y:.1f}%<extra>forecast</extra>" },
    { x: [target + "-01"], y: [next.bev_share], name: "month to forecast (T+1)", mode: "markers",
      marker: { symbol: "circle-open", size: 14, color: css("--text-primary"), line: { width: 2 } }, hovertemplate: "%{y:.1f}%<extra>T+1</extra>" },
  ], layout({
    hovermode: "closest", xaxis: { range, hoverformat: "%b %Y" }, yaxis: { ticksuffix: "%", title: { text: "BEV share (%)" } },
    shapes: [{ type: "line", x0: origin + "-01", x1: origin + "-01", yref: "paper", y0: 0, y1: 1, line: { color: css("--text-tertiary"), width: 1, dash: "dot" } }],
    annotations: [{ x: origin + "-01", y: 1, yref: "paper", text: "T", showarrow: false, xanchor: "right", xshift: -4, font: { color: css("--text-secondary") } }],
  }));
}

function setupMethod() {
  $("n-fc").textContent = D.meta.n_forecasts;
  const slider = $("origin-slider");
  slider.max = FC_DATES.length - 1;
  slider.addEventListener("input", () => { originIdx = +slider.value; renderOrigin(); });
  $("origin-play").addEventListener("click", () => {
    if (playTimer) { clearInterval(playTimer); playTimer = null; $("origin-play").textContent = "▶ Play"; return; }
    if (originIdx >= FC_DATES.length - 1) originIdx = 0;
    $("origin-play").textContent = "❚❚ Pause";
    playTimer = setInterval(() => {
      originIdx += 1; slider.value = originIdx; renderOrigin();
      if (originIdx >= FC_DATES.length - 1) { clearInterval(playTimer); playTimer = null; $("origin-play").textContent = "▶ Play"; }
    }, 180);
  });
}

// ---------------------------------------------------------------------------
// 4. forecast explorer
// ---------------------------------------------------------------------------
// Mistral starts hidden to keep the first view readable; one click adds it
const fx = { country: "DE", target: "bev_share", config: "A", models: new Set(["seasonal_naive", "elasticnet", "lightgbm"]) };

function renderForecasts() {
  const { country: cc, target: t, config } = fx;
  $("fx-title").textContent = `${COUNTRY_NAMES[cc]} · ${TARGET_NAMES[t]} share: actual vs one-month-ahead forecast`;
  const lv = C[cc].levels.filter((r) => r.date >= addMonths(D.meta.first_forecast, -18));
  const answers = new Map(C[cc].mistral_answers.filter((a) => a.target === t && a.config === config).map((a) => [a.date, a]));
  const traces = [{
    x: lv.map((r) => r.date + "-01"), y: lv.map((r) => r[t]), name: "Actual", mode: "lines+markers",
    line: { color: css("--actual"), width: 2 }, marker: { size: 4 }, hovertemplate: "<b>%{y:.2f}%</b>",
  }];
  MODELS.filter((m) => fx.models.has(m)).forEach((m) => {
    const cfg = m === "seasonal_naive" ? "none" : config;
    const rows = C[cc].forecasts.filter((f) => f.target === t && f.model === m && f.config === cfg);
    const tr = {
      x: rows.map((f) => f.date + "-01"), y: rows.map((f) => f.y_pred), name: modelLabel(m, config), mode: "lines",
      line: { color: css(MODEL_VAR[m]), width: 2, dash: m === "seasonal_naive" ? "dash" : "solid" },
      hovertemplate: "%{y:.2f}%  (err %{customdata})", customdata: rows.map((f) => signed(f.error)),
    };
    if (m === "mistral") {
      tr.customdata = rows.map((f) => signed(f.error) + (answers.get(f.date)?.fallback ? " · fallback to naive" : ""));
    }
    traces.push(tr);
  });
  draw("chart-fx", traces, layout({
    hovermode: "x unified", yaxis: { ticksuffix: "%", title: { text: `${TARGET_NAMES[t]} share (%)` } },
    xaxis: { hoverformat: "%b %Y" },
    shapes: [...incentiveLines(cc, lv[0].date), { type: "line", x0: D.meta.first_forecast + "-01", x1: D.meta.first_forecast + "-01", yref: "paper", y0: 0, y1: 1,
               line: { color: css("--text-tertiary"), width: 1.5, dash: "dash" } }],
    annotations: [{ x: D.meta.first_forecast + "-01", y: 1, yref: "paper", text: "first forecast", showarrow: false, xanchor: "left", xshift: 4,
                    font: { size: 11, color: css("--text-tertiary") } }],
  }));

  const rolling = C[cc].rolling;
  draw("chart-rolling", MODELS.filter((m) => fx.models.has(m)).map((m) => {
    const cfg = m === "seasonal_naive" ? "none" : config;
    const rows = rolling.filter((r) => r.target === t && r.model === m && r.config === cfg && r.rolling_rmse !== null);
    return { x: rows.map((r) => r.date + "-01"), y: rows.map((r) => r.rolling_rmse), name: modelLabel(m, config), mode: "lines",
             line: { color: css(MODEL_VAR[m]), width: 2, dash: m === "seasonal_naive" ? "dash" : "solid" }, hovertemplate: "%{y:.2f} pp" };
  }), layout({ hovermode: "x unified", showlegend: false, shapes: incentiveLines(cc, D.meta.first_forecast),
               yaxis: { title: { text: "RMSE (pp)" }, rangemode: "tozero" }, xaxis: { hoverformat: "%b %Y" } }));

  const rows = MODELS.filter((m) => fx.models.has(m)).map((m) => ({ model: m, ...metric(cc, t, m, config), top3: top3Share(cc, t, m, config) }));
  const bestMase = Math.min(...rows.map((r) => r.mase));
  rows.forEach((r) => { if (r.mase === bestMase) r._class = "best"; });
  table("table-fx", [
    { key: "model", label: "Model", left: true, fmt: (m) => el("span", {}, el("span", { class: "swatch", style: `background:${css(MODEL_VAR[m])}` }), modelLabel(m, config)) },
    { key: "mae", label: "MAE", fmt: (v) => fmt(v) }, { key: "rmse", label: "RMSE", fmt: (v) => fmt(v) },
    { key: "mase", label: "MASE", fmt: (v) => fmt(v) }, { key: "r2_oos", label: "R²oos", fmt: (v) => fmt(v) },
    { key: "top3", label: "Top 3", fmt: (v) => fmt(v, 0) + "%" },
    { key: "dm_abs_p", label: "DM p", fmt: (v) => (v === undefined || v === null ? "ref." : el("span", {}, fmtP(v), sigMark(v))) },
  ], rows);
}

function setupForecasts() {
  segmented("fx-country", COUNTRIES.map((c) => [c, COUNTRY_NAMES[c]]), fx.country, (v) => { fx.country = v; renderForecasts(); });
  segmented("fx-target", TARGETS.map((t) => [t, TARGET_NAMES[t]]), fx.target, (v) => { fx.target = v; renderForecasts(); });
  segmented("fx-config", [["A", "A · history"], ["B", "B · + features"]], fx.config, (v) => { fx.config = v; renderForecasts(); });
  const box = $("fx-models");
  MODELS.forEach((m) => {
    const input = el("input", { type: "checkbox" });
    input.checked = fx.models.has(m);
    input.addEventListener("change", () => { input.checked ? fx.models.add(m) : fx.models.delete(m); renderForecasts(); });
    const key = el("span", { class: "key" + (m === "seasonal_naive" ? " dash" : ""), "data-var": MODEL_VAR[m] });
    box.append(el("label", {}, input, key, MODEL_NAMES[m]));
  });
}

function paintKeys() {
  document.querySelectorAll(".key[data-var]").forEach((k) => { k.style.background = css(k.dataset.var); });
}

// ---------------------------------------------------------------------------
// 5. leaderboard
// ---------------------------------------------------------------------------
const lb = { metric: "mase", test: "dm_abs_p", country: "all", target: "all", sort: { key: "mase", asc: true } };
const LB_ROWS = [["seasonal_naive", "none"], ["elasticnet", "A"], ["elasticnet", "B"], ["lightgbm", "A"], ["lightgbm", "B"], ["mistral", "A"], ["mistral", "B"]];

function renderHeatmap() {
  const isMase = lb.metric === "mase";
  const cols = FACTS.series;
  const colLabels = cols.map(({ cc, t }) => `${cc} · ${TARGET_NAMES[t]}`);
  const rowLabels = LB_ROWS.map(([m, c]) => modelLabel(m, c));
  // MASE: 1 = benchmark, lower is better. R2oos: 0 = benchmark, higher is better; colours clipped to [-1, 1]
  const goodness = (r) => (isMase ? 1 - r.mase : Math.max(-1, Math.min(1, r.r2_oos)));
  // R2oos: mark only a positive R2 with Clark-West p < 0.05 (a small p on a negative R2 is not a gain)
  const pOf = (r) => (isMase ? r[lb.test] : r.r2_oos > 0 ? r.r2_oos_p : null);
  const z = [], hover = [], annotations = [];
  LB_ROWS.forEach(([m, c], i) => {
    z.push([]); hover.push([]);
    cols.forEach(({ cc, t }, j) => {
      const r = metric(cc, t, m, c);
      const p = pOf(r);
      z[i].push(goodness(r));
      hover[i].push(`<b>${rowLabels[i]}</b><br>${COUNTRY_NAMES[cc]} · ${TARGET_NAMES[t]}<br>MASE ${fmt(r.mase)} · R²oos ${fmt(r.r2_oos)} · MAE ${fmt(r.mae)} pp` +
                     (p === undefined || p === null ? "" : `<br>${isMase ? "DM" : "Clark-West"} p ${fmtP(p)}`));
      const strong = Math.abs(goodness(r)) > 0.6;  // white text only on the deepest cells
      annotations.push({ x: colLabels[j], y: rowLabels[i], text: fmt(isMase ? r.mase : r.r2_oos) + (isSig(p) ? " ●" : ""), showarrow: false,
                         font: { size: 12, color: strong ? "#ffffff" : css("--text-primary") } });
    });
  });
  $("lb-title").textContent = isMase ? "MASE: vs the Seasonal Naive" : "R²oos: vs a random walk with drift";
  $("lb-note").textContent = isMase
    ? "● Diebold-Mariano p < 0.05 (HLN-corrected, one-sided). On squared errors several German models lose significance: the squared loss is dominated by a few shock months."
    : "Colours clipped at −1. ● positive and Clark-West p < 0.05 against the drift benchmark. Almost all trained models are at or below zero: they gain on the Seasonal Naive mostly by starting from the last observed value.";
  $("lb-test").style.display = isMase ? "" : "none";
  draw("chart-heatmap", [{
    type: "heatmap", x: colLabels, y: rowLabels, z, zmin: -1, zmax: 1, xgap: 2, ygap: 2,
    colorscale: [[0, css("--div-bad")], [0.5, css("--div-mid")], [1, css("--div-good")]],
    text: hover, hovertemplate: "%{text}<extra></extra>", showscale: false,
  }], layout({ showlegend: false, annotations, margin: { l: 130, r: 10, t: 8, b: 40 },
              yaxis: { autorange: "reversed", showgrid: false, linecolor: "rgba(0,0,0,0)" }, xaxis: { showgrid: false, side: "bottom", linecolor: "rgba(0,0,0,0)" } }));
}

function renderLbTable() {
  let rows = MAIN_METRICS.filter((m) => (lb.country === "all" || m.country === lb.country) && (lb.target === "all" || m.target === lb.target))
    .map((m) => ({ ...m, modelName: modelLabel(m.model, m.config), targetName: TARGET_NAMES[m.target] }));
  const k = lb.sort.key;
  rows.sort((a, b) => {
    const va = a[k], vb = b[k];
    const r = typeof va === "string" ? va.localeCompare(vb) : (va ?? Infinity) - (vb ?? Infinity);
    return lb.sort.asc ? r : -r;
  });
  table("table-lb", [
    { key: "country", label: "Country", left: true }, { key: "targetName", label: "Target", left: true },
    { key: "modelName", label: "Model", left: true, fmt: (v, r) => el("span", {}, el("span", { class: "swatch", style: `background:${css(MODEL_VAR[r.model])}` }), v) },
    { key: "mae", label: "MAE", fmt: (v) => fmt(v) }, { key: "rmse", label: "RMSE", fmt: (v) => fmt(v) },
    { key: "mase", label: "MASE", fmt: (v) => fmt(v) }, { key: "bias", label: "Bias", fmt: (v) => fmt(v) },
    { key: "r2_oos", label: "R²oos", fmt: (v) => fmt(v) }, { key: "da", label: "DA %", fmt: (v) => fmt(v, 0) },
    { key: lb.test, label: lb.test === "dm_abs_p" ? "DM p (abs)" : "DM p (sq)", fmt: (v) => (v === null || v === undefined ? el("span", { class: "muted" }, "ref.") : el("span", {}, fmtP(v), sigMark(v))) },
  ], rows, { sortable: true, sort: lb.sort, onSort: (key) => { lb.sort = { key, asc: lb.sort.key === key ? !lb.sort.asc : true }; renderLbTable(); } });
}

function setupLeaderboard() {
  segmented("lb-metric", [["mase", "MASE"], ["r2", "R²oos"]], lb.metric, (v) => { lb.metric = v; renderHeatmap(); });
  segmented("lb-test", [["dm_abs_p", "DM: absolute errors"], ["dm_p", "DM: squared errors"]], lb.test, (v) => { lb.test = v; renderHeatmap(); renderLbTable(); });
  segmented("lb-country", [["all", "All"], ...COUNTRIES.map((c) => [c, c])], lb.country, (v) => { lb.country = v; renderLbTable(); });
  segmented("lb-target", [["all", "All"], ...TARGETS.map((t) => [t, TARGET_NAMES[t]])], lb.target, (v) => { lb.target = v; renderLbTable(); });
}

// ---------------------------------------------------------------------------
// 6. drivers
// ---------------------------------------------------------------------------
const drv = { cwModel: "lightgbm", cwDir: "add", impCountry: "IT", impTarget: "hev_share" };

function renderAB() {
  const pairs = FACTS.abPairs;
  const labels = pairs.map((p) => `${p.cc} · ${TARGET_NAMES[p.t]} · ${MODEL_NAMES[p.model]}`);
  const seg = (worse) => {
    const x = [], y = [];
    pairs.forEach((p, i) => { if ((p.b > p.a) === worse) { x.push(p.a, p.b, null); y.push(labels[i], labels[i], null); } });
    return { x, y, mode: "lines", line: { color: css(worse ? "--div-bad" : "--div-good"), width: 2 }, hoverinfo: "skip",
             name: worse ? "features made it worse" : "features helped" };
  };
  draw("chart-ab", [
    seg(true), seg(false),
    { x: pairs.map((p) => p.a), y: labels, mode: "markers", name: "A · history only",
      marker: { symbol: "circle-open", size: 9, color: css("--text-primary"), line: { width: 2 } },
      customdata: pairs.map((p) => fmt(p.aMae)), hovertemplate: "A: MASE %{x:.2f} · MAE %{customdata}<extra></extra>" },
    { x: pairs.map((p) => p.b), y: labels, mode: "markers", name: "B · + features",
      marker: { size: 9, color: pairs.map((p) => css(p.b > p.a ? "--div-bad" : "--div-good")), line: { color: css("--surface-1"), width: 2 } },
      customdata: pairs.map((p) => fmt(p.bMae)), hovertemplate: "B: MASE %{x:.2f} · MAE %{customdata}<extra></extra>" },
  ], layout({
    hovermode: "closest", margin: { l: 190, r: 16, t: 8, b: 40 },
    xaxis: { title: { text: "MASE (lower is better)" }, rangemode: "tozero" }, yaxis: { autorange: "reversed", showgrid: false },
    shapes: [{ type: "line", x0: 1, x1: 1, yref: "paper", y0: 0, y1: 1, line: { color: css("--text-tertiary"), width: 1, dash: "dot" } }],
    annotations: [{ x: 1, y: 1, yref: "paper", yanchor: "bottom", text: "naive", showarrow: false, font: { size: 11, color: css("--text-tertiary") } }],
  }));
}

function renderCW() {
  const sel = FACTS.selection.filter((s) => s.model === drv.cwModel);
  const features = [...new Set(sel.map((s) => s.feature))];
  const cols = FACTS.series;
  const colLabels = cols.map(({ cc, t }) => `${cc} · ${TARGET_NAMES[t]}`);
  const key = drv.cwDir === "add" ? "cw_add_p_adj" : "cw_remove_p_adj";
  const rawKey = drv.cwDir === "add" ? "cw_add_p" : "cw_remove_p";
  const z = [], text = [], annotations = [];
  features.forEach((f) => {
    const zr = [], tr = [];
    cols.forEach(({ cc, t }, j) => {
      const s = sel.find((x) => x.country === cc && x.target === t && x.feature === f);
      zr.push(s ? s[key] : null);
      tr.push(s ? `<b>${prettyFeature(f)}</b> → ${cc} ${TARGET_NAMES[t]}<br>adjusted p ${fmtP(s[key])} (raw ${fmtP(s[rawKey])})<br>MAE A ${fmt(s.mae_A)} → A+X ${fmt(s["mae_A+X"])}<br>MAE B−X ${fmt(s["mae_B-X"])} → B ${fmt(s.mae_B)}<br>evidence: ${s.evidence}` : "not in this country's feature set");
      annotations.push({ x: colLabels[j], y: prettyFeature(f), text: s ? fmt(s[key]) : "–", showarrow: false,
                         font: { size: 11, color: s && isSig(s[key]) ? "#ffffff" : css("--text-primary") } });
    });
    z.push(zr); text.push(tr);
  });
  const summary = COUNTRIES.map((cc) => {
    const rows = sel.filter((s) => s.country === cc);
    const testable = rows.filter((s) => typeof s.cw_add_p === "number").length;
    const nAdd = rows.filter((s) => isSig(s.cw_add_p)).length, nRem = rows.filter((s) => isSig(s.cw_remove_p)).length;
    const minAdj = Math.min(...rows.flatMap((s) => [s.cw_add_p_adj, s.cw_remove_p_adj]).filter((v) => typeof v === "number"));
    return `${COUNTRY_NAMES[cc]}: ${nAdd} add / ${nRem} remove raw p < 0.05 out of ${testable} (${fmt(testable * 0.05, 1)} expected by chance), smallest adjusted p ${fmtP(minAdj)}`;
  });
  $("cw-summary").textContent = `${MODEL_NAMES[drv.cwModel]}. ${summary.join(". ")}.`;
  draw("chart-cw", [{
    type: "heatmap", x: colLabels, y: features.map(prettyFeature), z, text, zmin: 0, zmax: 1, xgap: 2, ygap: 2, hoverongaps: false,
    colorscale: [[0, css("--seq-4")], [0.05, css("--seq-3")], [0.0501, css("--seq-2")], [0.2, css("--seq-1")], [1, css("--surface-2")]],
    hovertemplate: "%{text}<extra></extra>",
    colorbar: { title: { text: "adj. p", side: "right" }, thickness: 10, outlinewidth: 0, tickvals: [0, 0.05, 0.5, 1], tickfont: { color: css("--text-secondary") } },
  }], layout({ showlegend: false, annotations, margin: { l: 130, r: 10, t: 8, b: 40 },
              yaxis: { autorange: "reversed", showgrid: false, linecolor: "rgba(0,0,0,0)" }, xaxis: { showgrid: false, linecolor: "rgba(0,0,0,0)" } }));
}

function renderImportance() {
  const { impCountry: cc, impTarget: t } = drv;
  const imp = by(C[cc].importance.filter((r) => r.target === t && r.config === "B"), "gain_share", false).slice(0, 12).reverse();
  draw("chart-imp", [{
    type: "bar", orientation: "h", x: imp.map((r) => r.gain_share * 100), y: imp.map((r) => prettyFeature(r.feature)),
    marker: { color: css("--series-2") }, customdata: imp.map((r) => [fmt(r.gain_std * 100, 1), fmt(r.top3_share, 0)]),
    hovertemplate: "%{y}<br><b>%{x:.1f}%</b> of gain (sd %{customdata[0]})<br>in the top 3 at %{customdata[1]}% of origins<extra></extra>",
  }], layout({ showlegend: false, bargap: 0.35, margin: { l: 150, r: 16, t: 8, b: 36 }, xaxis: { ticksuffix: "%" }, yaxis: { showgrid: false } }));

  const coef = by(C[cc].coefficients.filter((r) => r.target === t && r.config === "B"), "abs_coef_mean", false).slice(0, 12).reverse();
  draw("chart-coef", [{
    type: "bar", orientation: "h", x: coef.map((r) => r.abs_coef_mean), y: coef.map((r) => prettyFeature(r.feature)),
    marker: { color: css("--series-1") }, customdata: coef.map((r) => [signed(r.coef_mean), fmt(r.nonzero_share, 0), fmt(r.sign_flip_share, 0)]),
    hovertemplate: "%{y}<br><b>|coef| %{x:.3f}</b> (mean coef %{customdata[0]})<br>non-zero at %{customdata[1]}% of origins · sign flips %{customdata[2]}%<extra></extra>",
  }], layout({ showlegend: false, bargap: 0.35, margin: { l: 150, r: 16, t: 8, b: 36 }, yaxis: { showgrid: false } }));
}

function setupDrivers() {
  const { abPairs, drivers, sigDrivers } = FACTS;
  const ml = abPairs.filter((p) => ML_MODELS.includes(p.model));
  const better = ml.filter((p) => p.b < p.a).length;
  const perCountry = COUNTRIES.map((cc) => {
    const p = ml.filter((x) => x.cc === cc);
    return `${p.filter((x) => x.bMae < x.aMae).length} of ${p.length} pairs in ${COUNTRY_NAMES[cc]}`;
  });
  $("drivers-intro").textContent =
    `Going from A to B lowers the MAE of ElasticNet and LightGBM in ${perCountry.join(" and ")}, and ${sigDrivers.length} of ${drivers.length} ` +
    `features pass the Clark-West test after Benjamini-Hochberg correction. The features help a little in Italy, where shocks are small and frequent, ` +
    `and usually hurt in Germany, where three policy breaks dominate the loss. One signal recurs in both countries: the BEV running cost added to LightGBM for the HEV share.`;
  segmented("cw-model", [["lightgbm", "LightGBM"], ["elasticnet", "ElasticNet"]], drv.cwModel, (v) => { drv.cwModel = v; renderCW(); });
  segmented("cw-dir", [["add", "Add to A"], ["remove", "Remove from B"]], drv.cwDir, (v) => { drv.cwDir = v; renderCW(); });
  segmented("imp-country", COUNTRIES.map((c) => [c, COUNTRY_NAMES[c]]), drv.impCountry, (v) => { drv.impCountry = v; renderImportance(); });
  segmented("imp-target", TARGETS.map((t) => [t, TARGET_NAMES[t]]), drv.impTarget, (v) => { drv.impTarget = v; renderImportance(); });
}

// ---------------------------------------------------------------------------
// 7. LLM
// ---------------------------------------------------------------------------
function renderLLM() {
  const { mistral, mlBest } = FACTS;
  const labels = mistral.map((m) => `${m.cc} · ${TARGET_NAMES[m.t]}`);
  draw("chart-llm", [
    { x: mistral.map((m) => m.a.mase), y: labels, mode: "markers", name: "Mistral · A",
      marker: { size: 11, color: css("--series-3"), line: { color: css("--surface-1"), width: 2 } },
      customdata: mistral.map((m) => fmtP(m.a.dm_abs_p)), hovertemplate: "Mistral A: MASE %{x:.2f} · DM p %{customdata}<extra></extra>" },
    { x: mistral.map((m) => m.b.mase), y: labels, mode: "markers", name: "Mistral · B",
      marker: { size: 11, symbol: "circle-open", color: css("--series-3"), line: { width: 2 } },
      customdata: mistral.map((m) => fmtP(m.b.dm_abs_p)), hovertemplate: "Mistral B: MASE %{x:.2f} · DM p %{customdata}<extra></extra>" },
    { x: mlBest.map((m) => m.mase), y: labels, mode: "markers", name: "best trained model",
      marker: { size: 10, symbol: "diamond", color: css("--text-primary"), line: { color: css("--surface-1"), width: 2 } },
      customdata: mlBest.map((m) => modelLabel(m.model, m.config)), hovertemplate: "%{customdata}: MASE %{x:.2f}<extra></extra>" },
  ], layout({
    hovermode: "closest", margin: { l: 80, r: 16, t: 8, b: 40 },
    xaxis: { title: { text: "MASE (lower is better)" }, range: [0, 1.25] }, yaxis: { autorange: "reversed", showgrid: false },
    shapes: [{ type: "line", x0: 1, x1: 1, yref: "paper", y0: 0, y1: 1, line: { color: css("--text-tertiary"), width: 1, dash: "dot" } }],
    annotations: [{ x: 1, y: 1, yref: "paper", yanchor: "bottom", text: "naive", showarrow: false, font: { size: 11, color: css("--text-tertiary") } }],
  }));
}

function setupLLM() {
  const { mistral } = FACTS;
  const lastValue = (cc, ym) => C[cc].levels.find((r) => r.date === addMonths(ym, -1));
  const dist = mistral.map(({ cc, t }) => {
    const mi = C[cc].forecasts.filter((f) => f.target === t && f.model === "mistral" && f.config === "A");
    const sn = new Map(C[cc].forecasts.filter((f) => f.target === t && f.model === "seasonal_naive").map((f) => [f.date, f.y_pred]));
    const mean = (fn) => mi.reduce((s, f) => s + Math.abs(fn(f)), 0) / mi.length;
    return { sn: mean((f) => f.y_pred - sn.get(f.date)), last: mean((f) => f.y_pred - lastValue(cc, f.date)[t]) };
  });
  const sigCountries = COUNTRIES.map((cc) => {
    const ok = mistral.filter((m) => m.cc === cc && isSig(m.a.dm_abs_p)).map((m) => TARGET_NAMES[m.t]);
    return `${ok.length ? ok.join(", ") : "no target"} in ${COUNTRY_NAMES[cc]}`;
  });
  const range = (k) => `${fmt(Math.min(...dist.map((d) => d[k])), 1)}–${fmt(Math.max(...dist.map((d) => d[k])), 1)}`;
  $("llm-intro").textContent =
    `Mistral 7B is never trained on our data: at each origin it reads the past values in a prompt and writes the next one. With history only (A) it is ` +
    `significantly better than the Seasonal Naive on ${sigCountries.join(" and ")}, but stays far behind the trained models. Its forecasts are on average ` +
    `${range("sn")} pp from last year's value and ${range("last")} pp from the last observed value: it essentially reproduces the seasonal pattern and does not ` +
    `follow jumps. Adding the features to the prompt dilutes rather than informs it.`;
  $("prompt").textContent = D.prompt_example.text;
  const fb = COUNTRIES.flatMap((cc) => C[cc].mistral_fallback);
  const nFb = fb.reduce((s, r) => s + r.fallback, 0), nCalls = fb.reduce((s, r) => s + r.calls, 0);
  $("llm-fallback").textContent = `Temperature 0, fixed seed, JSON answers: ${nCalls} calls, ${nFb} unreadable answer${nFb === 1 ? "" : "s"} replaced by the last value.`;
}

// ---------------------------------------------------------------------------
// theme, navigation, boot
// ---------------------------------------------------------------------------
function renderAll() {
  paintKeys();
  renderData(); renderOrigin(); renderForecasts(); renderHeatmap(); renderLbTable();
  renderAB(); renderCW(); renderImportance(); renderLLM();
}

function setupTheme() {
  const saved = localStorage.getItem("theme");
  const dark = saved ? saved === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("theme", next);
    renderAll();
  });
}

function setupNav() {
  const links = [...document.querySelectorAll(".nav a")];
  const obs = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id));
    });
  }, { rootMargin: "-40% 0px -55% 0px" });
  document.querySelectorAll("main section").forEach((s) => obs.observe(s));
}

function boot() {
  if (!window.Plotly) {
    document.querySelectorAll(".chart").forEach((c) => { c.textContent = "Charts need an internet connection (Plotly is loaded from a CDN)."; c.classList.add("note"); });
  }
  setupTheme(); setupNav();
  renderOverview(); setupData(); setupMethod(); setupForecasts(); setupLeaderboard(); setupDrivers(); setupLLM();
  if (window.Plotly) renderAll();
  else renderLbTable();
}

boot();
