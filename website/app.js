const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const fmt = (n, digits = 0) => Number(n || 0).toLocaleString("en-IN", { maximumFractionDigits: digits });
const compact = (n) => Intl.NumberFormat("en-IN", { notation: "compact", maximumFractionDigits: 1 }).format(Number(n || 0));
const moneyLakhs = (n) => `₹${(Number(n || 0) / 100000).toFixed(1)}L`;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const COLORS = { blue: "#4388bc", coral: "#da6c5b", green: "#65a88a", gold: "#e9ad57" };
const INPUT_ROUTES = { sales: ["demand", "coverage"], inventory: ["supply", "coverage"], context: ["season"], catalog: ["medicine"] };
let DATA;
let moduleIndex = 0;
let activeMedicine = "";
let currentRows = [];
let toastTimer;

async function loadData() {
  try {
    const response = await fetch("data/dashboard.json");
    if (!response.ok) throw new Error(`Dashboard data returned ${response.status}`);
    DATA = await response.json();
    activeMedicine = DATA.medicineSummary[0]?.medicine_id || "";
    initDashboard();
  } catch (error) {
    document.body.innerHTML = `<main class="load-error"><h1>Dashboard data not found</h1><p>${esc(error.message)}</p><p>Run <code>py -3.14 website/build_data.py</code>, then serve this folder with <code>py -m http.server 8000 --directory website</code>.</p></main>`;
  }
}

function initDashboard() {
  renderInputs();
  renderKpis();
  renderMedicineSelect();
  renderModelMetrics();
  renderFilters();
  renderPredictionTable();
  renderModule();
  drawDemandChart();
  bindEvents();
  requestAnimationFrame(drawRibbons);
  window.addEventListener("resize", () => requestAnimationFrame(drawRibbons));
}

function renderKpis() {
  const out = DATA.predictions.filter((r) => r.prediction.startsWith("OUT OF STOCK")).length;
  const risk = DATA.predictions.filter((r) => r.prediction.startsWith("AT RISK")).length;
  const ensemble = DATA.forecastMetrics.find((r) => r.method.startsWith("Ensemble"));
  const value = DATA.predictions.reduce((sum, row) => sum + Number(row.order_value_inr || 0), 0);
  $("#kpi-out").textContent = fmt(out);
  $("#kpi-risk").textContent = fmt(risk);
  $("#kpi-wape").textContent = `${(100 * (1 - ensemble.WAPE)).toFixed(1)}%`;
  $("#kpi-value").textContent = moneyLakhs(value);
}

function renderInputs() {
  const icons = { sales: "↗", inventory: "▤", context: "◉", catalog: "⌘" };
  $("#input-list").innerHTML = DATA.inputs.map((item) => `
    <button class="input-node trace-node" data-trace="${item.id}" data-inspect="${item.id}">
      <span class="node-symbol ${item.color}">${icons[item.id]}</span><span><b>${esc(item.name)}</b><small>${esc(item.count)} · ${esc(item.detail)}</small></span>
    </button>`).join("");
}

function renderMedicineSelect() {
  const select = $("#medicine-select");
  const options = DATA.medicineSummary.slice().sort((a, b) => b.pharmacies_out_within_7d - a.pharmacies_out_within_7d || b.pharmacies_at_risk_7d - a.pharmacies_at_risk_7d);
  select.innerHTML = options.map((m) => `<option value="${esc(m.medicine_id)}">${esc(m.medicine)}</option>`).join("");
  select.value = activeMedicine;
}

function renderModelMetrics() {
  const metrics = DATA.stockoutMetrics;
  const byName = (prefix) => metrics.find((m) => m.model.startsWith(prefix));
  const cover = byName("Rule: stock covers");
  const boost = byName("Gradient boosting, cost-tuned");
  const f1 = byName("Gradient boosting (ours)");
  const shown = [
    { name: "Gradient boosting", row: f1, best: true },
    { name: "Days of cover rule", row: cover },
    { name: "Logistic regression", row: byName("Logistic regression") },
    { name: "Reorder-point rule", row: byName("Rule: reorder point") },
  ];
  $("#model-bars").innerHTML = shown.map((m) => `
    <div class="model-row ${m.best ? "best" : ""}" tabindex="0" data-inspect="metrics" data-model="${esc(m.row.model)}">
      <span class="model-name">${esc(m.name)}</span><span class="model-bar-track"><i class="model-bar" style="width:${(100 * m.row.pr_auc / .62).toFixed(1)}%"></i></span><b class="model-score">${Number(m.row.pr_auc).toFixed(2)}</b>
    </div>`).join("");
  $("#model-f1").textContent = Number(f1.f1).toFixed(2);
  $("#model-recall").textContent = `${(100 * boost.recall).toFixed(1)}%`;
  $("#model-cost").textContent = `${(100 * (1 - boost.cost / cover.cost)).toFixed(1)}% lower`;
}

function renderModule() {
  const module = DATA.modules[moduleIndex];
  $("#module-counter").textContent = `${module.label} · ${moduleIndex + 1} OF ${DATA.modules.length}`;
  $("#core-stage-title").textContent = module.title;
  $("#module-description").textContent = module.description;
  $("#module-stat-label").textContent = module.statLabel;
  $("#module-stat-value").textContent = module.statValue;
  $("#module-stat-note").textContent = module.statNote;
  $("#pager-caption").textContent = ["Signal capture", "Feature design", "Risk scoring", "Demand outlook", "Store action"][moduleIndex];
  $("#matrix-title").textContent = {
    out: "Out-of-stock flags · medicines × states",
    risk: "Alerts · out + at-risk pairs",
    probability: "Highest predicted risk · 7-day score",
    forecast: "Forecast demand · Oct–Dec units",
    orders: "Reorder volume · units to 31 Dec",
  }[module.matrixMode];
  $("#output-stage-caption").textContent = {
    risk: "Ranked medicines · pharmacy alerts",
    forecast: "Ranked medicines · Oct–Dec demand",
    orders: "Ranked medicines · units to order",
  }[module.outputMode];
  renderComponents();
  drawRiskMatrix();
  renderOutputList();
  requestAnimationFrame(drawRibbons);
}

function renderComponents() {
  const labels = [
    { id: "demand", group: "sales", color: "blue", name: "Demand pattern" },
    { id: "supply", group: "inventory", color: "coral", name: "Stock & supply" },
    { id: "season", group: "context", color: "green", name: "Season & location" },
  ];
  $("#component-strip").innerHTML = labels.map((x) => `<button class="component-chip ${x.color} trace-node" data-trace="${x.group}" data-component="${x.id}" data-inspect="${x.id}"><i></i><b>${x.name}</b></button>`).join("");
}

function stateOrder() { return DATA.stateSummary.slice(0, 15).map((s) => s.state); }
function medicineOrder() {
  return DATA.medicineSummary.slice().sort((a, b) => b.pharmacies_out_within_7d - a.pharmacies_out_within_7d || b.pharmacies_at_risk_7d - a.pharmacies_at_risk_7d).slice(0, 15).map((m) => m.medicine);
}
function metricValue(row, mode) {
  if (mode === "out") return Number(row?.out7 || 0);
  if (mode === "risk") return Number(row?.out7 || 0) + Number(row?.risk7 || 0);
  if (mode === "probability") return Number(row?.max_prob_7d || 0);
  if (mode === "forecast") return Number(row?.forecastOctDec || 0);
  return Number(row?.units_to_order || 0);
}
function shortMedicine(name) {
  const parts = String(name).split(" ");
  return (parts[0] + (parts.length > 1 ? ` ${parts[1]}` : "")).slice(0, 16);
}

function drawRiskMatrix() {
  const svg = $("#risk-matrix");
  const states = stateOrder();
  const medicines = medicineOrder();
  const matrixRows = new Map(DATA.riskMatrix.map((row) => [`${row.medicine_id}|${row.state}`, row]));
  const mode = DATA.modules[moduleIndex].matrixMode;
  const values = DATA.riskMatrix.map((row) => metricValue(row, mode));
  const max = Math.max(...values, 1);
  const left = 143, top = 66, stepX = 15.6, stepY = 12.6, radius = 3.1;
  const width = 414, height = 260;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  let markup = `<text x="${left}" y="11" class="grid-axis-title">STATE →</text><text x="7" y="${top - 10}" class="grid-axis-title">MEDICINE ↓</text>`;
  states.forEach((state, column) => {
    const x = left + column * stepX;
    markup += `<text class="grid-label col-label" data-col="${esc(state)}" x="${x}" y="${top - 7}" transform="rotate(-53 ${x} ${top - 7})" text-anchor="start">${esc(state.length > 9 ? state.slice(0, 8) : state)}</text>`;
  });
  medicines.forEach((medicine, rowIndex) => {
    const y = top + rowIndex * stepY;
    const med = DATA.medicineSummary.find((x) => x.medicine === medicine);
    markup += `<text class="grid-label row-label" data-row="${esc(med?.medicine_id || "")}" x="${left - 9}" y="${y + 2.6}" text-anchor="end">${esc(shortMedicine(medicine))}</text>`;
    states.forEach((state, column) => {
      const x = left + column * stepX;
      const cell = matrixRows.get(`${med?.medicine_id}|${state}`) || {};
      const value = metricValue(cell, mode);
      const opacity = value ? .16 + .84 * Math.sqrt(value / max) : .045;
      const scaleRadius = value ? radius + 1.2 * Math.sqrt(value / max) : radius * .62;
      const trace = `<circle class="grid-dot" data-trace="all" data-row-id="${esc(med?.medicine_id || "")}" data-col-id="${esc(state)}" data-index="${rowIndex}" cx="${x}" cy="${y}" r="${scaleRadius.toFixed(1)}" fill="#31897d" fill-opacity="${opacity.toFixed(2)}" data-value="${value}" data-state="${esc(state)}" data-medicine="${esc(medicine)}" data-out="${Number(cell.out7 || 0)}" data-risk="${Number(cell.risk7 || 0)}" data-prob="${Number(cell.max_prob_7d || 0)}" data-units="${Number(cell.units_to_order || 0)}" data-forecast="${Number(cell.forecastOctDec || 0)}" />`;
      markup += trace;
    });
  });
  svg.innerHTML = markup;
  $$(".grid-dot", svg).forEach((dot) => {
    dot.addEventListener("mouseenter", (event) => showMatrixTooltip(dot, event));
    dot.addEventListener("mousemove", (event) => moveMatrixTooltip(event));
    dot.addEventListener("mouseleave", hideMatrixTooltip);
    dot.addEventListener("click", () => inspectMatrixPair(dot.dataset.state, dot.dataset.medicine));
  });
}

function showMatrixTooltip(dot, event) {
  const tooltip = $("#matrix-tooltip");
  const mode = DATA.modules[moduleIndex].matrixMode;
  const metricLabels = { out: "out within 7d", risk: "alerts in 7d", probability: "highest 7-day probability", forecast: "Oct–Dec demand", orders: "units to order" };
  let mainValue = mode === "probability" ? `${(Number(dot.dataset.value) * 100).toFixed(1)}%` : `${fmt(dot.dataset.value)} ${mode === "forecast" || mode === "orders" ? "units" : "pharmacies"}`;
  tooltip.innerHTML = `<b>${esc(dot.dataset.medicine)}</b><br>${esc(dot.dataset.state)} · ${metricLabels[mode]}: ${mainValue}<br><span>Out: ${dot.dataset.out} · At risk: ${dot.dataset.risk} · Order: ${fmt(dot.dataset.units)} units</span>`;
  tooltip.classList.add("visible");
  $$(".grid-label").forEach((label) => label.classList.toggle("highlight", label.dataset.row === dot.dataset.rowId || label.dataset.col === dot.dataset.colId));
  moveMatrixTooltip(event);
}
function moveMatrixTooltip(event) {
  const wrap = $(".matrix-wrap").getBoundingClientRect();
  const tooltip = $("#matrix-tooltip");
  tooltip.style.left = `${Math.min(event.clientX - wrap.left + 8, wrap.width - 236)}px`;
  tooltip.style.top = `${Math.max(8, Math.min(event.clientY - wrap.top + 9, wrap.height - 70))}px`;
}
function hideMatrixTooltip() {
  $("#matrix-tooltip").classList.remove("visible");
  $$(".grid-label").forEach((label) => label.classList.remove("highlight"));
}

function renderOutputList() {
  const mode = DATA.modules[moduleIndex].outputMode;
  let entries;
  if (mode === "forecast") {
    const totals = new Map();
    DATA.monthlyForecast.forEach((row) => totals.set(row.medicine_id, (totals.get(row.medicine_id) || 0) + row.forecast_units));
    entries = DATA.medicineSummary.map((m) => ({ ...m, outputValue: totals.get(m.medicine_id) || 0, label: "forecast units · Oct–Dec" })).sort((a, b) => b.outputValue - a.outputValue).slice(0, 5);
  } else if (mode === "orders") {
    entries = DATA.medicineSummary.map((m) => ({ ...m, outputValue: m.units_to_order, label: "units to order" })).sort((a, b) => b.outputValue - a.outputValue).slice(0, 5);
  } else {
    entries = DATA.medicineSummary.map((m) => ({ ...m, outputValue: m.pharmacies_out_within_7d + m.pharmacies_at_risk_7d, label: "pharmacies flagged" })).sort((a, b) => b.outputValue - a.outputValue).slice(0, 5);
  }
  const max = Math.max(...entries.map((x) => x.outputValue), 1);
  $("#output-list").innerHTML = entries.map((entry) => `
    <button class="output-item trace-node" data-trace="all" data-medicine-id="${esc(entry.medicine_id)}" data-inspect="medicine">
      <span class="output-head"><b class="output-name">${esc(entry.medicine)}</b><span class="output-value">${mode === "risk" ? `${entry.outputValue} / 30` : compact(entry.outputValue)}</span></span>
      <span class="bar-track"><i class="bar-fill" style="width:${Math.max(2, 100 * entry.outputValue / max).toFixed(1)}%"></i></span>
      <span class="output-sub">${mode === "risk" ? `${entry.pharmacies_out_within_7d} out · ${entry.pharmacies_at_risk_7d} at risk` : entry.label}</span>
    </button>`).join("");
}

function drawDemandChart() {
  const svg = $("#demand-chart");
  const medId = activeMedicine || DATA.medicineSummary[0].medicine_id;
  const medName = DATA.medicineSummary.find((m) => m.medicine_id === medId)?.medicine || "Medicine";
  const actual = DATA.monthlyActual.filter((x) => x.medicine_id === medId).sort((a, b) => a.month.localeCompare(b.month));
  const forecast = DATA.monthlyForecast.filter((x) => x.medicine_id === medId).sort((a, b) => a.month.localeCompare(b.month));
  const W = Math.max(500, Math.round(svg.clientWidth || 650)), H = Math.round(svg.clientHeight || 230);
  const pad = { l: 46, r: 17, t: 14, b: 29 }, plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
  const values = [...actual.map((x) => x.demand), ...forecast.map((x) => x.hi80)];
  const yMax = Math.ceil(Math.max(...values) / 1000) * 1000;
  const total = actual.length + forecast.length;
  const x = (i) => pad.l + plotW * i / Math.max(1, total - 1);
  const y = (v) => pad.t + plotH * (1 - Number(v || 0) / yMax);
  let markup = `<text class="chart-current-name" x="${pad.l}" y="10">${esc(medName)} · all 15 states</text>`;
  for (let i = 0; i <= 4; i++) {
    const val = yMax * i / 4, yy = y(val);
    markup += `<line class="axis-line" x1="${pad.l}" x2="${W - pad.r}" y1="${yy}" y2="${yy}"/><text class="axis-text" x="${pad.l - 7}" y="${yy + 3}" text-anchor="end">${compact(val)}</text>`;
  }
  [0, 12, 24, 36, 48, 56].forEach((index) => {
    if (index >= total) return;
    const label = String(2022 + Math.floor(index / 12));
    markup += `<text class="axis-text" x="${x(index)}" y="${H - 7}" text-anchor="middle">${label}</text>`;
  });
  const points = actual.map((row, i) => `${x(i)},${y(row.demand)}`);
  markup += `<path class="actual-path" d="M${points.join(" L")}"/>`;
  const start = Math.max(0, actual.length - 1);
  const fcPoints = [[x(start), y(actual.at(-1)?.demand || forecast[0]?.forecast_units || 0)], ...forecast.map((row, i) => [x(actual.length + i), y(row.forecast_units)])];
  if (forecast.length) {
    const upper = forecast.map((row, i) => `${x(actual.length + i)},${y(row.hi80)}`);
    const lower = forecast.slice().reverse().map((row, i) => `${x(actual.length + forecast.length - 1 - i)},${y(row.lo80)}`);
    markup += `<path class="forecast-band" d="M${upper.join(" L")} L${lower.join(" L")} Z"/>`;
    markup += `<path class="forecast-path" d="M${fcPoints.map((p) => p.join(",")).join(" L")}"/>`;
    forecast.forEach((row, i) => { const cx = x(actual.length + i), cy = y(row.forecast_units); markup += `<circle class="forecast-point" cx="${cx}" cy="${cy}" r="3.5"><title>${esc(row.month)} forecast: ${fmt(row.forecast_units)} units</title></circle>`; });
  }
  markup += `<text class="axis-text forecast-label" x="${W - pad.r}" y="${H - 7}" text-anchor="end">Oct · Nov · Dec forecast</text>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = markup;
}

function renderFilters() {
  const states = [...new Set(DATA.predictions.map((p) => p.state))].sort();
  $("#state-filter").insertAdjacentHTML("beforeend", states.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join(""));
}
function statusKind(value) {
  if (value.startsWith("OUT OF STOCK")) return "out";
  if (value.startsWith("AT RISK")) return "risk";
  if (value.startsWith("WILL RUN OUT")) return "runout";
  return "stock";
}
function statusShort(value) {
  const kind = statusKind(value);
  return { out: "Out · 7 days", risk: "At risk", runout: "Run-out forecast", stock: "In stock" }[kind];
}
function predictionSort(a, b) {
  const rank = { out: 0, risk: 1, runout: 2, stock: 3 };
  return rank[statusKind(a.prediction)] - rank[statusKind(b.prediction)] || Number(b.prob_stockout_next_7d) - Number(a.prob_stockout_next_7d);
}
function renderPredictionTable() {
  const state = $("#state-filter")?.value || "";
  const status = $("#status-filter")?.value || "";
  const query = ($("#search-input")?.value || "").trim().toLowerCase();
  const match = { out: (p) => statusKind(p.prediction) === "out", risk: (p) => statusKind(p.prediction) === "risk", runout: (p) => statusKind(p.prediction) === "runout", stock: (p) => statusKind(p.prediction) === "stock" };
  currentRows = DATA.predictions.filter((p) => (!state || p.state === state) && (!status || match[status](p)) && (!query || `${p.medicine} ${p.city} ${p.state} ${p.pharmacy_id}`.toLowerCase().includes(query))).sort(predictionSort);
  const visible = currentRows.slice(0, 50);
  $("#result-count").textContent = `${fmt(currentRows.length)} matches`;
  $("#prediction-rows").innerHTML = visible.map((p, index) => {
    const kind = statusKind(p.prediction), prob = Number(p.prob_stockout_next_7d || 0);
    return `<tr tabindex="0" data-row="${index}"><td>${esc(p.medicine)}</td><td>${esc(p.pharmacy_id)} · ${esc(p.city)}</td><td>${esc(p.state)}</td><td><span class="status-pill ${kind}" title="${esc(p.prediction)}">${esc(statusShort(p.prediction))}</span></td><td>${esc(p.runout_date_if_no_new_order)}</td><td>${esc(p.order_by)}</td><td>${fmt(p.units_to_order)}</td><td><span class="prob-cell">${(100 * prob).toFixed(0)}% <span class="prob-mini"><i style="width:${100 * prob}%"></i></span></span></td></tr>`;
  }).join("");
  $$("#prediction-rows tr").forEach((tr) => tr.addEventListener("click", () => inspectPrediction(currentRows[Number(tr.dataset.row)])));
}

function drawRibbons() {
  const shell = $("#pipeline-shell"), svg = $("#ribbon-layer");
  if (!shell || !DATA) return;
  const rect = shell.getBoundingClientRect();
  if (!rect.width || window.innerWidth <= 600) return;
  svg.setAttribute("viewBox", `0 0 ${rect.width} ${rect.height}`);
  const pos = (selector, side = "right", fraction = .5) => {
    const el = $(selector);
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return { x: (side === "right" ? r.right : r.left) - rect.left, y: r.top - rect.top + r.height * fraction };
  };
  const inputs = DATA.inputs.map((x) => ({ ...x, point: pos(`[data-trace="${x.id}"].input-node`) })).filter((x) => x.point);
  const modules = DATA.modules[moduleIndex];
  const output = pos(".output-stage", "left", .38);
  const matrixIn = pos(".matrix-wrap", "left", .5), matrixOut = pos(".matrix-wrap", "right", .5);
  const widthBase = 1.3 + 2.5 * modules.lineScale;
  const paths = [];
  const addCurve = (a, b, color, trace, width = widthBase, extra = "") => {
    if (!a || !b) return;
    const dx = Math.max(30, (b.x - a.x) * .48);
    paths.push(`<path class="ribbon ${color} ${extra}" data-trace="${trace}" stroke-width="${width.toFixed(1)}" d="M${a.x.toFixed(1)},${a.y.toFixed(1)} C${(a.x + dx).toFixed(1)},${a.y.toFixed(1)} ${(b.x - dx).toFixed(1)},${b.y.toFixed(1)} ${b.x.toFixed(1)},${b.y.toFixed(1)}"/>`);
  };
  const componentEls = $$(".component-chip");
  inputs.forEach((input) => {
    const routes = INPUT_ROUTES[input.id] || [];
    const color = input.color === "gold" ? "green" : input.color;
    routes.forEach((component) => {
      const target = componentEls.find((el) => el.dataset.component === component);
      addCurve(input.point, posElement(target, rect, "left", .5), color, input.id, widthBase * .88);
    });
    addCurve(input.point, matrixIn, "context", input.id, widthBase * .9, "bypass");
    const bypassEnd = { x: output?.x || rect.width - 5, y: Math.min(rect.height - 18, input.point.y + 50) };
    addCurve(input.point, bypassEnd, "context", input.id, widthBase * .7, "bypass");
  });
  componentEls.forEach((el) => {
    const group = el.dataset.trace;
    addCurve(posElement(el, rect, "right", .5), matrixIn, el.classList.contains("blue") ? "blue" : el.classList.contains("coral") ? "coral" : "green", group, widthBase * 1.1);
  });
  ["sales", "inventory", "context", "catalog"].forEach((group, i) => {
    const start = matrixOut ? { x: matrixOut.x, y: matrixOut.y + (i - 1.5) * 6 } : null;
    const end = output ? { x: output.x, y: output.y + (i - 1.5) * 48 } : null;
    addCurve(start, end, ["blue", "coral", "green", "green"][i], group, widthBase * (1 + i * .04));
  });
  svg.innerHTML = paths.join("");
}
function posElement(el, rect, side, fraction) {
  if (!el) return null;
  const r = el.getBoundingClientRect();
  return { x: (side === "right" ? r.right : r.left) - rect.left, y: r.top - rect.top + r.height * fraction };
}
function activateTrace(group) {
  const shell = $("#pipeline-shell");
  shell.classList.add("tracing");
  $$('[data-trace]', shell).forEach((el) => {
    const related = group === "all" || el.dataset.trace === group || (el.dataset.trace === "all" && group === "all");
    el.classList.toggle("is-focused", related);
    el.classList.toggle("is-dimmed", !related);
  });
}
function clearTrace() {
  const shell = $("#pipeline-shell");
  shell.classList.remove("tracing");
  $$('[data-trace]', shell).forEach((el) => el.classList.remove("is-focused", "is-dimmed"));
}

function bindEvents() {
  $$(".pager-btn").forEach((button) => button.addEventListener("click", () => {
    moduleIndex = (moduleIndex + Number(button.dataset.step) + DATA.modules.length) % DATA.modules.length;
    renderModule();
  }));
  $("#medicine-select").addEventListener("change", (event) => { activeMedicine = event.target.value; drawDemandChart(); });
  ["#search-input", "#state-filter", "#status-filter"].forEach((selector) => $(selector).addEventListener(selector === "#search-input" ? "input" : "change", renderPredictionTable));
  $("#jump-to-table").addEventListener("click", () => $("#reorders").scrollIntoView({ behavior: "smooth" }));
  ["#drawer-close", "#drawer-scrim"].forEach((selector) => $(selector).addEventListener("click", closeDrawer));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeDrawer();
    if (event.key === "ArrowLeft" && !$("#detail-drawer").classList.contains("open")) { moduleIndex = (moduleIndex + DATA.modules.length - 1) % DATA.modules.length; renderModule(); }
    if (event.key === "ArrowRight" && !$("#detail-drawer").classList.contains("open")) { moduleIndex = (moduleIndex + 1) % DATA.modules.length; renderModule(); }
  });
  document.addEventListener("pointerover", (event) => {
    const node = event.target.closest("[data-trace]");
    if (node && node.closest("#pipeline-shell")) activateTrace(node.dataset.trace);
  });
  document.addEventListener("pointerout", (event) => {
    if (event.target.closest("[data-trace]") && !event.relatedTarget?.closest("[data-trace]")) clearTrace();
  });
  document.addEventListener("click", (event) => {
    const inspectButton = event.target.closest("[data-inspect]");
    if (!inspectButton) return;
    const key = inspectButton.dataset.inspect;
    if (key === "medicine") inspectMedicine(inspectButton.dataset.medicineId);
    else if (["sales", "inventory", "context", "catalog", "demand", "supply", "coverage", "season", "inputs", "outputs", "metrics", "module", "about"].includes(key)) inspect(key, inspectButton.dataset.model || "");
  });
  $("#prediction-rows").addEventListener("keydown", (event) => { if (event.key === "Enter" && event.target.matches("tr")) event.target.click(); });
  $("#model-bars").addEventListener("click", (event) => { const row = event.target.closest("[data-model]"); if (row) inspect("metrics", row.dataset.model); });
}

function openDrawer(title, intro, rows = [], note = "") {
  $("#drawer-title").textContent = title;
  const detailRows = rows.map(([key, value]) => `<div class="detail-row"><span>${esc(key)}</span><b>${esc(value)}</b></div>`).join("");
  $("#drawer-content").innerHTML = `<p class="drawer-content-intro">${esc(intro)}</p><div class="detail-list">${detailRows}</div>${note ? `<p class="drawer-note">${esc(note)}</p>` : ""}`;
  $("#detail-drawer").classList.add("open");
  $("#detail-drawer").setAttribute("aria-hidden", "false");
  $("#drawer-close").focus();
}
function closeDrawer() {
  $("#detail-drawer").classList.remove("open");
  $("#detail-drawer").setAttribute("aria-hidden", "true");
}
function inspect(key, modelName = "") {
  const module = DATA.modules[moduleIndex];
  const metric = modelName ? DATA.stockoutMetrics.find((m) => m.model === modelName) : null;
  if (metric) return openDrawer(metric.model, "Held-out test metrics on Jul–8 Oct 2026. The validation split selected thresholds; the test split was not used for tuning.", [["Accuracy", `${(100 * metric.accuracy).toFixed(1)}%`], ["Precision", Number(metric.precision).toFixed(2)], ["Recall", `${(100 * metric.recall).toFixed(1)}%`], ["F1", Number(metric.f1).toFixed(2)], ["PR-AUC", Number(metric.pr_auc).toFixed(3)], ["ROC-AUC", Number(metric.roc_auc).toFixed(3)], ["Test cost", fmt(metric.cost)]]);
  const sources = {
    inputs: ["Input data", "Four source groups feed the nightly forecasting pipeline.", [["Sales history", "1,836,450 daily rows"], ["Stock and orders", "Opening stock, receipts, open orders"], ["Context", "State weather and delayed disease signals"], ["Catalog", "35 medicines, 30 pharmacies, 15 states"]], "The full data-quality checks are in src/audit.py; the earlier Codex v1 lead-time field is excluded because it leaks future deliveries."],
    sales: ["Sales history", "Daily sales plus unmet demand are used for demand forecasting; nightly classifier features only use known historical sales.", [["Daily rows", "1.84 million"], ["Date range", "1 Jan 2022 – 15 Oct 2026"], ["Leak-safe features", "Recent 7/28 day rates, trends, seasonal lag"]], "Unmet-demand labels are used to train monthly demand forecasts, never as classifier features."],
    inventory: ["Stock & orders", "The model sees inventory and orders known after store closing.", [["Inputs", "Closing stock, on-order quantity, open orders"], ["Arrival", "Expected lead-time and overdue days"], ["Delivery", "Last received lead and fill rate"]], "supplier_lead_days_observed from the old v1 dataset is not used."],
    context: ["Disease & weather", "Location signals account for seasonal demand differences.", [["Coverage", "15 states"], ["Signals", "Fever, malaria, diarrhoea, respiratory, heat, allergy"], ["Reporting lag", "7 days for disease signals"], ["Weather", "Daily temperature and rain"]], "Context indicators enter the forecast with a one-week reporting delay."],
    catalog: ["Medicine & location", "Medicine, state, city and pharmacy type describe the operating context.", [["Medicines", "35 essential medicine series"], ["Pharmacies", "30"], ["States", "15"], ["Store types", "Urban, tier 2, rural"]], "Medicine groups follow NLEM 2022 / Jan Aushadhi context."],
    demand: ["Demand pattern", "Sales pace and seasonal movement are used to estimate coverage and future demand.", [["Features", "7-day and 28-day sales rates, trend, seasonal ratio"], ["Signals", "Delayed disease reports, weather, calendar"], ["Forecast methods", "GBM, Holt–Winters, SARIMA ensemble"]], "The complete-month holdout is Oct 2025–Sep 2026; October 2026 demand is a forecast."],
    supply: ["Stock & supply", "Order quantities and arrival timing shape stockout risk.", [["Features", "On-order units, days to arrival, overdue days"], ["Feature importance", "Cover days is highest; z_7d is next"], ["Decision", "Run-out date and latest order date"]], "Feature importance is measured by permutation drop in test PR-AUC."],
    coverage: ["Stock coverage", "Estimated days of cover compares current inventory with recent demand pace.", [["Core feature", "cover_days"], ["Next week", "stock against 7-day expected demand"], ["Ordering", "stock and open order compared with expected arrival"]], "Higher model risk can also reflect delayed or partially filled orders."],
    season: ["Season & location", "Disease, weather and calendar features help capture local demand patterns.", [["Disease reporting delay", "7 days"], ["Forecast horizon", "Next 7 days"], ["Date window", "16–22 Oct 2026"]], "Season, weather and delayed disease indicators are model inputs."],
    metrics: ["Stockout model evaluation", "Time-based evaluation. Thresholds were selected from validation dates only.", [["Train", "Feb 2022 – Dec 2025"], ["Validation", "Jan – Jun 2026"], ["Test", "Jul – 8 Oct 2026 · 105,000 rows"], ["Class balance", "7.8% stockout labels"], ["Best PR-AUC", "0.569"], ["Cost threshold recall", "70.1%"], ["Cost reduction", "10.5% vs days-of-cover rule"]], "Most test days have no stockout, so accuracy should be read together with F1, PR-AUC and recall."],
    outputs: ["Pharmacy-level outputs", "The score file contains one row per pharmacy × medicine pair.", [["Pairs", "1,050"], ["Out within 7 days", "45"], ["At risk", "37"], ["Projected run-out by year-end", "947"], ["In stock through year-end", "21"]], "Each CSV row includes predicted probability, run-out date, order-by date, units to order and a short explanation."],
    module: [module.title, module.description, [["Module", `${moduleIndex + 1} of ${DATA.modules.length}`], ["Matrix", module.matrixMode], ["Current output view", module.outputMode], ["Flow", "Hover an input to trace its paths"]], "Use the arrow buttons or keyboard arrows to explore the project stages."],
  };
  const item = sources[key] || sources.module;
  openDrawer(item[0], item[1], item[2], item[3]);
}
function inspectMedicine(medicineId) {
  const med = DATA.medicineSummary.find((m) => m.medicine_id === medicineId);
  if (!med) return;
  const rows = [["Out within 7 days", fmt(med.pharmacies_out_within_7d)], ["At risk", fmt(med.pharmacies_at_risk_7d)], ["Reorder now", fmt(med.pharmacies_reorder_now)], ["Units to order", fmt(med.units_to_order)], ["Order value", `₹${fmt(med.order_value_inr)}`], ["Demand through 31 Dec", `${fmt(med.demand_to_31_dec, 0)} units`], ["December forecast vs Dec 2025", `${Number(med.dec_2026_vs_dec_2025_pct).toFixed(1)}%`]];
  openDrawer(med.medicine, "India summary for 30 pharmacies in the project dataset.", rows, "Select a state × medicine circle or a pharmacy row to inspect the store-level prediction.");
}
function inspectMatrixPair(state, medicine) {
  const med = DATA.medicineSummary.find((m) => m.medicine === medicine);
  const pair = DATA.riskMatrix.find((x) => x.state === state && x.medicine === medicine);
  const pharmacies = DATA.predictions.filter((p) => p.state === state && p.medicine === medicine).sort(predictionSort);
  const rows = pair ? [["Out within 7 days", fmt(pair.out7)], ["At risk", fmt(pair.risk7)], ["Highest 7-day probability", `${(100 * pair.max_prob_7d).toFixed(1)}%`], ["Units to order", fmt(pair.units_to_order)], ["Oct–Dec demand forecast", `${fmt(pair.forecastOctDec)} units`]] : [];
  const list = pharmacies.slice(0, 8).map((p) => `<div class="drawer-pair"><span><b>${esc(p.city)}</b> · ${esc(p.pharmacy_id)}</span><span>${esc(statusShort(p.prediction))} · ${(100 * Number(p.prob_stockout_next_7d)).toFixed(0)}%</span></div>`).join("");
  openDrawer(`${medicine} · ${state}`, "State × medicine cell from the nightly pharmacy-level output.", rows, `${fmt(pharmacies.length)} pharmacies in this state-medicine group. ${med ? `${fmt(med.units_to_order)} units are in the national reorder estimate.` : ""}`);
  if (list) $("#drawer-content").insertAdjacentHTML("beforeend", `<h3 class="drawer-section-title">PHARMACY DETAIL</h3><div class="drawer-pair-list">${list}</div>`);
}
function inspectPrediction(p) {
  if (!p) return;
  const rows = [["State / city", `${p.state} · ${p.city}`], ["Pharmacy", p.pharmacy_id], ["Status", p.prediction], ["Stock on 15 Oct", `${fmt(p.stock_on_15_oct)} units`], ["On order", `${fmt(p.on_order_units)} units`], ["7-day stockout probability", `${(100 * p.prob_stockout_next_7d).toFixed(1)}%`], ["Run-out date if not reordered", p.runout_date_if_no_new_order], ["Order by", p.order_by], ["Suggested order", `${fmt(p.units_to_order)} units`], ["Reason", p.reason]];
  openDrawer(p.medicine, "Pharmacy-level forecast from the 15 Oct 2026 snapshot.", rows, "Check against current inventory and supplier records before acting.");
}

loadData();
