"use strict";

const byId = id => document.getElementById(id);
const palette = ["#2563EB", "#059669", "#D97706", "#7C3AED", "#E11D48", "#0891B2", "#0F766E", "#4F46E5"];
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

function pointIndex(points, x, after = false) {
  let low = 0, high = points.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if (points[middle].x < x || (after && points[middle].x === x)) low = middle + 1;
    else high = middle;
  }
  return low;
}

function plotCanvas(canvas) {
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height) return null;
  const ratio = window.devicePixelRatio || 1;
  const pixelsWide = Math.round(width * ratio), pixelsHigh = Math.round(height * ratio);
  if (canvas.width !== pixelsWide) canvas.width = pixelsWide;
  if (canvas.height !== pixelsHigh) canvas.height = pixelsHigh;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(pixelsWide / width, 0, 0, pixelsHigh / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height, ratio };
}

function smoothValues(curve, weight) {
  if (weight === 0 || curve.points.length < 4) return null;
  if (curve.smoothing !== weight) {
    // Normalize the accumulated weight so the first samples aren't biased toward zero.
    let sum = 0, total = 0;
    curve.smoothed = curve.points.map(({ y }) => {
      sum = weight * sum + y;
      total = weight * total + 1;
      return sum / total;
    });
    curve.smoothing = weight;
  }
  return curve.smoothed;
}

function* curvePoints({ curve, first, last }, values, { xx, yy }) {
  const { points } = curve;
  const value = index => values ? values[index] : points[index].y;
  // Retain the first, last, and both extrema in each pixel column.
  for (let start = first; start < last;) {
    const column = Math.round(xx(points[start].x));
    let end = start, low = start, high = start;
    while (end + 1 < last && Math.round(xx(points[end + 1].x)) === column) {
      end++;
      if (value(end) < value(low)) low = end;
      if (value(end) > value(high)) high = end;
    }
    yield [xx(points[start].x), yy(value(start))];
    for (const index of [Math.min(low, high), Math.max(low, high)]) {
      if (start < index && index < end) yield [xx(points[index].x), yy(value(index))];
    }
    if (end > start) yield [xx(points[end].x), yy(value(end))];
    start = end + 1;
  }
}

function strokeCurve(ctx, item, values, axis, width, opacity) {
  const { curve, first, last } = item;
  if (last - first < 2) return;
  ctx.strokeStyle = curve.color;
  ctx.globalAlpha = opacity;
  ctx.lineWidth = width;
  ctx.setLineDash(curve.dash);
  ctx.beginPath();
  for (const point of curvePoints(item, values, axis)) ctx.lineTo(...point);
  ctx.stroke();
  ctx.setLineDash([]);
}

const hiddenSeriesHint = "All series hidden — click a legend item or Show all";

function svgElement(tag, attributes = {}, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text != null) node.textContent = text;
  return node;
}

function drawSvgGraph(svg, width, height, axis, ticks, labels, format) {
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  if (!axis) {
    svg.replaceChildren(svgElement("text", { x: width / 2, y: height / 2, "text-anchor": "middle",
      class: "chart-svg-empty" }, hiddenSeriesHint));
    return;
  }
  const { left, right, top, bottom, yy, visible } = axis;
  const grid = ticks.flatMap(y => [
    svgElement("path", { d: `M${left} ${yy(y)}H${right}`, class: "chart-svg-grid" }),
    svgElement("text", { x: left - 7, y: yy(y), "text-anchor": "end" }, format(y)),
  ]);
  const xLabels = labels.map(({ x, text }) => svgElement("text", { x, y: height - 11, "text-anchor": "middle" }, text));
  const area = svgElement("svg", { x: left, y: top - 3, width: right - left, height: bottom - top + 6,
    viewBox: `${left} ${top - 3} ${right - left} ${bottom - top + 6}`, class: "chart-svg-series" });
  function drawLine(item, values, opacity, weight) {
    const { curve, first, last } = item;
    if (last - first === 1) {
      const [[cx, cy]] = curvePoints(item, values, axis);
      area.append(svgElement("circle", { cx, cy, r: 3, fill: curve.color }));
      return;
    }
    const points = Array.from(curvePoints(item, values, axis), ([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`);
    area.append(svgElement("polyline", { points: points.join(" "), fill: "none", stroke: curve.color,
      "stroke-opacity": opacity, "stroke-width": weight, "stroke-dasharray": curve.dash.join(" ") || "none" }));
  }
  for (const item of visible) if (item.values) drawLine(item, null, .24, 1.1);
  for (const item of visible) drawLine(item, item.values, 1, item.values ? 2.2 : 2);
  svg.replaceChildren(...grid, ...xLabels, area);
}

function drawGraph(plot, curves, format, bounds, zoom, weight, svg = false) {
  const surface = svg ? plot.getBoundingClientRect() : plotCanvas(plot);
  if (!surface?.width || !surface.height) return null;
  const { ctx, width, height, ratio } = surface;
  if (!curves.length) {
    if (svg) {
      drawSvgGraph(plot, width, height, null);
      return null;
    }
    ctx.fillStyle = "#FCFAF6";
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = "#766D61";
    ctx.font = "12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(hiddenSeriesHint, width / 2, height / 2, width - 16);
    return null;
  }
  const dataMin = Math.min(...curves.map(({ points }) => points[0].x));
  const dataMax = Math.max(...curves.map(({ points }) => points.at(-1).x));
  let [min, max] = zoom ?? [dataMin, dataMax];
  if (min === max) { min -= .5; max += .5; }
  const visible = curves.flatMap(curve => {
    const { points } = curve;
    if (points[0].x > max || points.at(-1).x < min) return [];
    const start = pointIndex(points, min), end = pointIndex(points, max, true);
    return [{ curve, start, end, first: Math.max(0, start - 1), last: Math.min(points.length, end + 1),
      values: smoothValues(curve, weight) }];
  });
  let low = Infinity, high = -Infinity;
  for (const { curve, values, start, end, first, last } of visible) {
    for (let i = start < end ? start : first; i < (start < end ? end : last); i++) {
      const raw = curve.points[i].y, smoothed = values?.[i] ?? raw;
      low = Math.min(low, raw, smoothed);
      high = Math.max(high, raw, smoothed);
    }
  }
  if (bounds) [low, high] = bounds;
  else if (low === high) {
    const padding = Math.max(Math.abs(low) * .05, .0001);
    low -= padding;
    high += padding;
  }
  if (ctx) ctx.font = '10px ui-monospace, SFMono-Regular, monospace';
  const textWidth = text => ctx ? ctx.measureText(text).width : [...text].reduce((sum, char) => sum + (/[^\x00-\x7F]/.test(char) ? 10 : 6), 0);
  const ticks = Array.from({ length: 5 }, (_, i) => low + (high - low) * i / 4);
  const left = Math.min(width * .34, Math.max(38, ...ticks.map(y => textWidth(format(y)) + 9)));
  const right = width - 11, top = 9, bottom = height - 25;
  const xx = x => left + (x - min) / (max - min) * (right - left);
  const yy = y => bottom - (y - low) / (high - low) * (bottom - top);
  const axis = { min, max, dataMin, dataMax, left, right, top, bottom, xx, yy, visible };
  const columns = Math.min(5, Math.max(2, Math.floor((right - left) / 57)));
  const labels = Array.from({ length: columns }, (_, i) => {
    const x = min + (max - min) * i / (columns - 1);
    const text = compact(x), half = textWidth(text) / 2;
    return { x: clamp(xx(x), half + 1, width - half - 1), text };
  });
  if (svg) {
    drawSvgGraph(plot, width, height, axis, ticks, labels, format);
    return axis;
  }
  ctx.strokeStyle = "#E2E8F0";
  ctx.fillStyle = "#64748B";
  ctx.lineWidth = 1 / ratio;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const y of ticks) {
    const line = (Math.floor(yy(y) * ratio) + .5) / ratio;
    ctx.beginPath();
    ctx.moveTo(left, line);
    ctx.lineTo(right, line);
    ctx.stroke();
    ctx.fillText(format(y), left - 7, line, left - 7);
  }
  ctx.textAlign = "center";
  for (const { x, text } of labels) ctx.fillText(text, x, height - 11);
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top - 3, right - left, bottom - top + 6);
  ctx.clip();
  ctx.lineJoin = ctx.lineCap = "round";
  for (const item of visible) {
    if (item.values) strokeCurve(ctx, item, null, axis, 1.1, .24);
  }
  for (const item of visible) strokeCurve(ctx, item, item.values, axis, item.values ? 2.2 : 2, 1);
  ctx.restore();
  return axis;
}

const finite = Number.isFinite;
const number = (x, digits = 0) => finite(x) ? x.toLocaleString("zh-CN", { maximumFractionDigits: digits }) : "—";
const decimal = x => finite(x) && x !== 0 && Math.abs(x) < .001 ? x.toPrecision(3) : number(x, 3);
const compact = x => !finite(x) ? "—" : Math.abs(x) >= 1e6 ? number(x / 1e6, 2) + "M"
  : Math.abs(x) >= 1e3 ? number(x / 1e3, 1) + "k" : number(x, 2);
const percent = x => finite(x) ? `${number(x * 100, 1)}%` : "—";
const signed = x => finite(x) ? `${x > 0 ? "+" : ""}${decimal(x)}` : "—";
const pp = x => finite(x) ? `${signed(x * 100)} 个百分点` : "—";
const unit = (x, suffix) => finite(x) ? `${decimal(x)} ${suffix}` : "—";
const duration = x => !finite(x) ? "—" : x >= 86400 ? unit(x / 86400, "天")
  : x >= 3600 ? unit(x / 3600, "小时") : x >= 60 ? unit(x / 60, "分钟") : unit(x, "秒");
const clock = x => finite(x) && x >= 1e9 && x <= 8.64e12
  ? new Date(x * 1000).toLocaleString("zh-CN", { hour12: false }) : "—";
const withUnit = suffix => x => unit(x, suffix);
const deltaUnit = suffix => x => `${signed(x)} ${suffix}`;
const seedText = seed => seed == null ? "—" : typeof seed === "object" ? JSON.stringify(seed) : String(seed);
const axes = { steps: [0, "累计入训步数"], version: [2, "更新版本"], time: [3, "训练历时（小时）"] };
const pages = Object.fromEntries([...document.querySelectorAll("[data-tab]")].map(link => [link.dataset.tab, link]));
const streams = { metrics: "训练", eval: "评估", hardware: "硬件" };
const tabStreams = { compare: "metrics", coop: "metrics", train: "metrics", eval: "eval", systems: "hardware", insights: "eval" };
const hiddenArms = new Set();
const hiddenSeries = new Map();
const zooms = new Map();
const collapsedGroups = new Set();
const pairedSelections = [null, null];
let overview = { arms: [] };
let records = { arms: [] };
let runDetails = null;
let provenanceDiffs = false;
let insights = null;
let insightsError = null;
let plots = [];
let inspectorRequest = 0;
let pairRequest = 0;
let detailTrigger = null;
let expandedChart = null;
let pairCache = null;
let timer;
let busy = false;
let refreshQueued = false;
let pendingPage = false;
let archiveReturn = "compare";

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function card(title, classes = "") {
  const box = el("article", null, `card ${classes}`.trim());
  box.append(el("h3", title));
  return box;
}

const tone = index => `tone-${index % palette.length}`;
const dashboardArms = () => overview.arms.map((arm, index) => ({ arm, index }))
  .filter(({arm}) => currentTab() !== "coop" || arm.is_coop === true);
const visibleArms = () => dashboardArms().filter(({arm}) => !hiddenArms.has(arm.name));
const runName = index => overview.arms[index]?.name ?? `Run ${index + 1}`;
const markArm = (index, name = runName(index)) => el("span", name, `arm-label ${tone(index)}`);
const exportUrl = params => `/api/export?${new URLSearchParams(params)}`;
const currentTab = () => Object.hasOwn(pages, location.hash.slice(1)) ? location.hash.slice(1) : "compare";

async function api(path, params = {}) {
  const url = new URL(`/api/${path}`, location.origin);
  url.search = new URLSearchParams(params);
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function table(root, title, headers, items, scroll = false) {
  const box = card(title);
  const wrap = el("div", null, scroll ? "table-wrap history-scroll" : "table-wrap");
  wrap.tabIndex = 0;
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-label", title);
  const grid = el("table"), head = grid.createTHead().insertRow(), body = grid.createTBody();
  grid.setAttribute("aria-label", title);
  for (const label of headers) {
    const th = el("th", label);
    th.scope = "col";
    head.append(th);
  }
  const empty = el("p", "暂无记录", "empty");
  wrap.append(grid);
  box.append(wrap, empty);
  root.append(box);
  function setRows(rows, message = "暂无记录") {
    body.replaceChildren();
    for (const values of rows) {
      const row = body.insertRow();
      for (const v of values) row.insertCell().append(v ?? "—");
    }
    wrap.hidden = !rows.length;
    empty.hidden = Boolean(rows.length);
    empty.textContent = message;
  }
  setRows(items);
  return { box, setRows };
}

function graph(section, id, title, source, definitions, format = decimal, options = {}) {
  const mode = options.axis ?? byId("axis").value;
  const [coordinate, axisLabel] = axes[mode];
  const lineDashes = [[], [6, 3], [2, 3], [6, 3, 2, 3]];
  const curves = visibleArms().flatMap(({arm, index}) => {
    const data = records.arms.find(run => run.name === arm.name)?.chart_series ?? {};
    const fields = source === "eval" ? data.eval_ema ?? data.eval ?? {} : data[source] ?? {};
    const specs = typeof definitions === "function" ? definitions(fields) : definitions;
    return specs.map(([key, label], slot) => {
      return {
        id: JSON.stringify([arm.name, key]), label: `${arm.name} · ${label}`,
        color: palette[index % palette.length], tone: tone(index), dash: lineDashes[slot % lineDashes.length],
        points: (fields[key] ?? []).flatMap(point => {
          const [step, y, version] = point;
          const x = point[coordinate];
          return finite(x) && finite(y) ? [{ x, y, step, version, index }] : [];
        }).sort((a, b) => a.x - b.x),
      };
    }).filter(curve => curve.points.length);
  });
  if (!curves.length) return;

  const hidden = hiddenSeries.get(id) ?? new Set();
  hiddenSeries.set(id, hidden);
  const inspectStream = source === "eval" ? "eval" : source === "train" ? "metrics" : null;
  const zoomKey = `${id}:${mode}`;
  const plot = { id, title, axisLabel, mode, format, bounds: options.bounds, curves, hidden, inspectStream, zoomKey,
    svg: options.svg };
  const chart = chartCard(plot);
  section.append(chart.box);
  plots.push({ ...chart, search: [title, ...curves.map(curve => curve.label), ...(options.keys ?? [])].join(" ").toLowerCase() });
}

function pointHeader(point, mode) {
  const steps = x => Math.abs(x) >= 1e6 ? `${(x / 1e6).toFixed(2)}M 步` : `${number(x)} 步`;
  if (mode === "steps") return [steps(point.x), finite(point.version) ? `v${point.version}` : ""].filter(Boolean).join(" · ");
  if (mode === "version") return [`v${point.x}`, finite(point.step) ? steps(point.step) : ""].filter(Boolean).join(" · ");
  return [unit(point.x, "小时"), finite(point.version) ? `v${point.version}` : ""].filter(Boolean).join(" · ");
}

function nearestPoint({ curve, start, end }, x) {
  if (start === end) return -1;
  const index = clamp(pointIndex(curve.points, x, true) - 1, start, end - 1);
  const next = index + 1;
  return next < end && Math.abs(curve.points[next].x - x) < Math.abs(curve.points[index].x - x) ? next : index;
}

function chartCard(plot, expanded = false) {
  const { id, title, axisLabel, mode, format, bounds, curves, hidden, inspectStream, zoomKey, svg } = plot;
  const activeCurves = () => curves.filter(curve => !hidden.has(curve.id));
  const box = el("article", null, "card chart");
  const heading = el("div", null, "chart-title");
  const tools = el("div", null, "chart-tools");
  const toggleAll = el("button", null, "toggle-all");
  toggleAll.type = "button";
  const reset = el("button", "重置缩放", "reset-zoom");
  reset.type = "button";
  tools.append(el("small", axisLabel), toggleAll, reset);
  heading.append(el(expanded ? "span" : "h3", expanded ? null : title), tools);
  if (!expanded) {
    const expand = el("button", null, "expand-chart");
    expand.type = "button";
    expand.title = "展开图表";
    expand.setAttribute("aria-label", `展开图表：${title}`);
    expand.append(el("span", null, "expand-icon"));
    expand.addEventListener("click", () => openChart(plot, expand));
    tools.append(expand);
  }

  const frame = el("div", null, "chart-frame");
  const canvas = svg ? svgElement("svg", { class: "chart-svg", role: "img" }) : el("canvas");
  canvas.id = expanded ? `expanded-chart-${id}` : `chart-${id}`;
  canvas.tabIndex = 0;
  const instruction = inspectStream ? "，回车查看原始记录" : "";
  canvas.setAttribute("aria-label", `${title}。左右方向键选择数据点${instruction}。横向拖动缩放，双击重置缩放。`);
  const overlay = el("canvas", null, "chart-overlay");
  overlay.setAttribute("aria-hidden", "true");
  overlay.hidden = true;
  const tooltip = el("div", null, "chart-tooltip");
  tooltip.setAttribute("aria-hidden", "true");
  tooltip.hidden = true;
  const announcement = el("span", null, "sr-only");
  announcement.setAttribute("role", "status");
  frame.append(canvas, overlay, tooltip, announcement);

  const legend = el("div", null, "legend");
  const buttons = curves.map(curve => {
    const button = el("button");
    button.type = "button";
    button.append(el("span", null, `line-swatch ${curve.tone}${curve.dash.length ? " dashed" : ""}`), el("span", curve.label));
    if (curve.points.length === 1) button.append(el("span", format(curve.points[0].y), "legend-value"));
    button.title = curve.label;
    button.addEventListener("click", () => {
      if (hidden.has(curve.id)) hidden.delete(curve.id);
      else hidden.add(curve.id);
      clearSelection();
      draw();
    });
    legend.append(button);
    return button;
  });

  let axis = null, cursor = null, drag = null, clickTimer, dragged = false;
  function draw() {
    const active = activeCurves();
    const action = active.length ? "Hide all" : "Show all";
    toggleAll.textContent = action;
    toggleAll.setAttribute("aria-label", `${action} series in ${title}`);
    const zoom = zooms.get(zoomKey);
    if (zoom && active.length && !active.some(({ points }) => points[0].x <= zoom[1] && points.at(-1).x >= zoom[0])) zooms.delete(zoomKey);
    reset.hidden = !active.length || !zooms.has(zoomKey);
    buttons.forEach((button, index) => {
      button.setAttribute("aria-pressed", String(!hidden.has(curves[index].id)));
    });
    axis = drawGraph(canvas, active, format, bounds, zooms.get(zoomKey), Number(byId("smoothing").value), svg);
    if (!axis) {
      drag = null;
      clearTimeout(clickTimer);
    }
    if (cursor && !axis?.visible.some(item => item.curve === cursor.curve && cursor.index >= item.start && cursor.index < item.end)) cursor = null;
    paintInteraction();
  }

  function paintInteraction() {
    const selecting = drag && Math.abs(drag.x - drag.start) >= 5;
    overlay.hidden = !axis || (!cursor && !selecting);
    tooltip.hidden = true;
    if (overlay.hidden) return;
    const { ctx, ratio } = plotCanvas(overlay);
    const { left, right, top, bottom, xx, visible } = axis;
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top - 3, right - left, bottom - top + 6);
    ctx.clip();
    if (selecting) {
      const start = Math.min(drag.start, drag.x), width = Math.abs(drag.x - drag.start);
      ctx.fillStyle = "rgba(37, 99, 235, 0.12)";
      ctx.strokeStyle = "#2563EB";
      ctx.fillRect(start, top, width, bottom - top);
      ctx.strokeRect(start + .5, top + .5, width - 1, bottom - top - 1);
      ctx.restore();
      return;
    }

    const point = cursor.curve.points[cursor.index];
    const x = (Math.floor(xx(point.x) * ratio) + .5) / ratio;
    ctx.strokeStyle = "rgba(15, 23, 42, 0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.stroke();

    const rows = [], spoken = [];
    for (const curve of activeCurves()) {
      const item = visible.find(series => series.curve === curve);
      const index = curve === cursor.curve ? cursor.index : item ? nearestPoint(item, point.x) : -1;
      const row = el("div", null, "tooltip-row");
      const label = el("span", curve.label);
      const value = el("span", "—", "tooltip-value");
      if (index >= 0) {
        const sample = curve.points[index], smoothed = item.values?.[index];
        value.textContent = format(smoothed ?? sample.y);
        if (smoothed != null) value.append(el("span", ` (${format(sample.y)})`, "tooltip-raw"));
      }
      row.append(el("i", null, `line-swatch ${curve.tone}`), label, value);
      rows.push(row);
      spoken.push(`${curve.label} ${value.textContent}`);
    }
    ctx.restore();
    const header = pointHeader(point, mode);
    const list = el("div", null, "tooltip-rows");
    const rowsPerColumn = Math.floor((canvas.clientHeight - 38) / 21);
    list.style.setProperty("--tooltip-rows", Math.min(rowsPerColumn, rows.length));
    list.append(...rows);
    tooltip.replaceChildren(el("strong", header), list);
    tooltip.hidden = false;
    if (cursor.keyboard) announcement.textContent = [header, ...spoken].join(" · ");
    const gap = 12, padding = 4;
    const anchor = cursor.keyboard ? xx(point.x) : cursor.x;
    const y = cursor.keyboard ? top : cursor.y;
    const onRight = anchor + gap + tooltip.offsetWidth <= canvas.clientWidth - padding;
    const tooltipX = onRight ? anchor + gap : anchor - gap - tooltip.offsetWidth;
    tooltip.style.left = `${clamp(tooltipX, padding, canvas.clientWidth - tooltip.offsetWidth - padding)}px`;
    tooltip.style.top = `${clamp(y - 12, padding, canvas.clientHeight - tooltip.offsetHeight - padding)}px`;
  }

  function clearSelection() {
    cursor = null;
    announcement.textContent = "";
    paintInteraction();
  }
  function coordinates(event) {
    const rect = canvas.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  }
  function plotX(x) {
    return axis.min + (x - axis.left) / (axis.right - axis.left) * (axis.max - axis.min);
  }
  function selectPoint({ x, y }) {
    if (!axis || x < axis.left || x > axis.right || y < axis.top - 3 || y > axis.bottom + 3) {
      clearSelection();
      return;
    }
    cursor = null;
    let best = Infinity;
    const value = plotX(x);
    for (const item of axis.visible) {
      const index = nearestPoint(item, value);
      if (index < 0) continue;
      const point = item.curve.points[index];
      const distance = Math.hypot(axis.xx(point.x) - x, axis.yy(item.values?.[index] ?? point.y) - y);
      if (distance < best) {
        cursor = { curve: item.curve, index, x, y };
        best = distance;
      }
    }
    paintInteraction();
  }
  function inspect(selection) {
    const point = selection?.curve.points[selection.index];
    if (inspectStream && point && (finite(point.version) || finite(point.step))) {
      openDetail(point.index, inspectStream, point.version, point.step, canvas);
    }
  }
  function resetZoom() {
    if (!axis) return;
    clearTimeout(clickTimer);
    if (!zooms.delete(zoomKey)) return;
    if (document.activeElement === reset) canvas.focus({ preventScroll: true });
    clearSelection();
    draw();
  }
  toggleAll.addEventListener("click", () => {
    const hide = activeCurves().length > 0;
    for (const { id } of curves) {
      if (hide) hidden.add(id);
      else hidden.delete(id);
    }
    clearSelection();
    draw();
  });
  reset.addEventListener("click", resetZoom);
  canvas.addEventListener("dblclick", resetZoom);
  canvas.addEventListener("pointerdown", event => {
    if (event.button !== 0 || !event.isPrimary) return;
    dragged = false;
    if (!axis || axis.dataMin === axis.dataMax) return;
    const { x, y } = coordinates(event);
    if (x < axis.left || x > axis.right || y < axis.top || y > axis.bottom) return;
    drag = { pointer: event.pointerId, start: x, x };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", event => {
    const position = coordinates(event);
    if (drag && axis) {
      if (drag.pointer !== event.pointerId) return;
      drag.x = clamp(position.x, axis.left, axis.right);
      if (Math.abs(drag.x - drag.start) >= 5) {
        dragged = true;
        clearTimeout(clickTimer);
        clearSelection();
      } else paintInteraction();
    } else if (event.pointerType !== "touch") selectPoint(position);
  });
  canvas.addEventListener("pointerup", event => {
    if (!axis || drag?.pointer !== event.pointerId) return;
    const { x, start } = drag;
    drag = null;
    if (dragged && Math.abs(x - start) >= 5) {
      zooms.set(zoomKey, [plotX(Math.min(x, start)), plotX(Math.max(x, start))]);
      draw();
    } else paintInteraction();
  });
  canvas.addEventListener("lostpointercapture", () => {
    if (drag) { drag = null; clearSelection(); }
  });
  canvas.addEventListener("pointerleave", () => { if (!drag) clearSelection(); });
  canvas.addEventListener("blur", clearSelection);
  canvas.addEventListener("click", event => {
    clearTimeout(clickTimer);
    if (dragged || event.detail > 1) return;
    selectPoint(coordinates(event));
    const selection = cursor;
    if (selection && inspectStream) clickTimer = setTimeout(() => {
      if (canvas.isConnected) inspect(selection);
    }, 400);
  });
  canvas.addEventListener("keydown", event => {
    if (event.key === "Escape" && cursor) clearSelection();
    if (!["ArrowLeft", "ArrowRight", "Enter"].includes(event.key)) return;
    const item = axis?.visible.find(({ curve }) => curve === cursor?.curve)
      ?? axis?.visible.find(({ start, end }) => start < end);
    if (!item) return;
    event.preventDefault();
    const { curve, start, end } = item;
    const direction = event.key === "ArrowLeft" ? -1 : 1;
    const index = event.key === "Enter" ? cursor?.index ?? end - 1
      : cursor ? clamp(cursor.index + direction, start, end - 1) : direction < 0 ? end - 1 : start;
    cursor = { curve, index, keyboard: true };
    paintInteraction();
    if (event.key === "Enter") inspect(cursor);
  });
  box.append(heading, legend, frame);
  return { box, draw };
}

function filterPlots() {
  const query = byId("chart-filter").value.trim().toLowerCase();
  for (const { box, search } of plots) box.hidden = Boolean(query && !search.includes(query));
  for (const group of byId("content").querySelectorAll(".chart-group")) {
    const count = [...group.querySelector(".charts").children].filter(box => !box.hidden).length;
    group.hidden = count === 0;
    const badge = group.querySelector(".chart-count");
    badge.textContent = count;
    badge.setAttribute("aria-label", `${count} 张图表`);
  }
  for (const { box, draw } of plots) {
    if (!box.hidden && box.closest("details").open) draw();
  }
  const feedback = byId("chart-search-feedback");
  if (feedback) feedback.hidden = !query || plots.some(({ box }) => !box.hidden);
}

const winChart = ["eval-win", "Eval 通关率", "eval", [["win_rate", "通关"]], percent, { bounds: [0, 1] }];
const floorChart = ["eval-floor", "到达层数分布", "eval", [
  ["floor_mean", "均值"], ["floor_median", "中位"], ["floor_p90", "P90"], ["floor_max", "最远"]], withUnit("层")];
const trainFloor = ["train-floor", "训练到达层数", "train", [
  ["run_floor_mean", "均值"], ["floor_p90", "P90"], ["run_floor_max", "最远"]], withUnit("层")];
const throughput = ["throughput", "训练吞吐", "train", [["sps", "总步/秒"], ["sps_per_gpu", "步/秒/GPU"]], compact];
const stageTimes = ["stages", "批次阶段耗时", "train", [["t_collect", "采集"], ["t_ppo", "PPO 更新"],
  ["t_prep", "组批"], ["t_checkpoint", "检查点"], ["dt_version", "每版本墙钟"]], withUnit("秒")];
const valueEV = ["value-ev", "价值函数解释方差（EV）", "train", [["ev_combat", "战斗"], ["ev_macro", "全局"]]];
const klChart = ["kl", "策略变化（近似 KL）", "train", [["approx_kl", "近似 KL"]]];
const provenance = ["provenance", "本地与远程入训步数", "train", [["local_steps", "本地"], ["remote_used", "远程"]], compact];
const overlapTimes = ["overlap-time", "PPO 与采集重叠时间", "train", [["overlap_hidden_s", "被采集覆盖"],
  ["overlap_exposed_s", "未被采集覆盖"]], withUnit("秒")];
const overlapRate = ["overlap-rate", "PPO 耗时被采集覆盖的比例", "train", [["overlap_efficiency", "覆盖率"]], percent, { bounds: [0, 1] }];
const comparisonMetrics = [
  ["累计入训步数", "step", number, deltaUnit("步")], ["训练进度", "progress_pct", x => percent(x == null ? null : x / 100), x => pp(x / 100)],
  ["预计剩余时间", "eta_seconds", duration, deltaUnit("秒")],
  ["总吞吐", "sps", withUnit("步/秒"), deltaUnit("步/秒")], ["单卡吞吐", "sps_per_gpu", withUnit("步/秒/GPU"), deltaUnit("步/秒/GPU")],
  ["独立评估通关率", "win_rate", percent, pp], ["独立评估平均层数", "floor_mean", withUnit("层"), deltaUnit("层")],
  ["训练平均层数", "run_floor_mean", withUnit("层"), deltaUnit("层")], ["训练进二幕率", "run_reach_act2", percent, pp],
  ["训练进三幕率", "run_reach_act3", percent, pp], ["PPO 更新", "t_ppo", withUnit("秒"), deltaUnit("秒")],
  ["PPO 重叠覆盖率", "overlap_efficiency", percent, pp], ["失败重练通关率", "failure_restart_win_rate", percent, pp],
];

function charts(root, title, definitions) {
  const panel = el("div", null, "charts");
  const start = plots.length;
  for (const [id, label, stream, metrics, format, options] of definitions) {
    const keys = Array.isArray(metrics) ? metrics.map(([key]) => key) : [];
    graph(panel, id, label, stream, metrics, format, { keys, ...options });
  }
  if (!panel.childElementCount) return;
  const group = el("details", null, "chart-group");
  const summary = el("summary", title);
  const count = el("span", panel.childElementCount, "chart-count");
  count.setAttribute("aria-label", `${panel.childElementCount} 张图表`);
  summary.append(count);
  group.open = !collapsedGroups.has(title);
  group.append(summary, panel);
  root.append(group);
  const groupPlots = plots.slice(start);
  group.addEventListener("toggle", () => {
    if (!group.isConnected) return;
    if (group.open) {
      collapsedGroups.delete(title);
      for (const { box, draw } of groupPlots) if (!box.hidden) draw();
    } else collapsedGroups.add(title);
  });
}

function deltaBadge(text, positive) {
  const badge = el("span", text, "delta-badge");
  badge.dataset.positive = String(positive);
  return badge;
}

function renderOverview() {
  const shown = visibleArms();
  const pair = overview.comparison;
  const pairVisible = [0, 1].every(index => shown.some(item => item.index === index));
  const [a, b] = overview.arms;
  const tiles = [
    ["累计步数与预计剩余", arm => `${number(arm.step)}${finite(arm.step) ? " 步" : ""}`, arm => [
      `进度 ${percent(finite(arm.progress_pct) ? arm.progress_pct / 100 : null)} · 剩余 ${duration(arm.eta_seconds)}`]],
    ["训练吞吐", arm => unit(arm.sps, "步/秒"), arm => [`单卡 ${unit(arm.sps_per_gpu, "步/秒/GPU")}`]],
    ["独立评估通关率", arm => percent(arm.win_rate), arm => [`平均 ${unit(arm.floor_mean, "层")}`]],
    ["训练平均层数", arm => unit(arm.run_floor_mean, "层"), arm => [`二幕 ${percent(arm.run_reach_act2)} · 三幕 ${percent(arm.run_reach_act3)}`]],
    ["PPO 更新与采集重叠", arm => unit(arm.t_ppo, "秒"), arm => [`覆盖 ${percent(arm.overlap_efficiency)} · 未覆盖 ${unit(arm.overlap_exposed_s, "秒")}`]],
    ["失败重练通关率", arm => percent(arm.failure_restart_win_rate), arm => [
      `重练 ${number(arm.failure_restarts)} 次 · 失败池 ${number(arm.failure_pool_size)}`]],
  ];
  byId("overview").replaceChildren(...tiles.map(([title, value, details], tileIndex) => {
    const box = el("article", null, "tile");
    box.append(el("h3", title));
    const arms = tileIndex === 5 ? shown.filter(({arm}) => finite(arm.failure_restart_win_rate)) : shown;
    for (const {arm, index} of arms) {
      const item = el("div", null, `tile-run ${tone(index)}`);
      item.append(markArm(index), el("strong", value(arm)));
      for (const text of details(arm)) item.append(el("small", text));
      if (tileIndex === 0 && finite(arm.progress_pct)) {
        const meter = el("progress");
        meter.max = 100;
        meter.value = arm.progress_pct;
        meter.setAttribute("aria-label", `${runName(index)} 训练进度`);
        item.append(meter);
      }
      box.append(item);
    }
    if (!arms.length) box.append(el("small", "暂无记录"));
    if (pairVisible && tileIndex === 2 && pair && finite(pair.win_rate_diff)) {
      const badge = deltaBadge(pp(pair.win_rate_diff), pair.win_rate_diff > 0);
      badge.title = `共同种子通关率 · ${b.name} − ${a.name}`;
      box.append(badge);
    }
    const metric = { 2: ["floor_mean", "层"], 3: ["run_floor_mean", "层"], 4: ["t_ppo", "s"] }[tileIndex];
    if (pairVisible && metric && finite(a[metric[0]]) && finite(b[metric[0]])) {
      const [key, suffix] = metric, delta = b[key] - a[key];
      const badge = deltaBadge(`${signed(delta)} ${suffix}`, tileIndex !== 4 && delta > 0);
      badge.title = `${tileIndex === 2 ? "独立评估平均层数" : title} · ${b.name} − ${a.name}`;
      box.append(badge);
    }
    return box;
  }));
}

function renderCompare(root) {
  const visible = visibleArms();
  const both = [0, 1].every(index => visible.some(item => item.index === index));
  const a = overview.arms[0], b = overview.arms[1];
  charts(root, "评估与训练对比", [winChart, floorChart, trainFloor, throughput, stageTimes, valueEV, klChart]);
  table(root, "各组最新记录", ["指标", ...visible.map(({arm}) => arm.is_coop ? `${arm.name} · 2P Co-op` : arm.name),
    ...(both ? [`${b.name} − ${a.name}`] : [])],
    visible.length ? comparisonMetrics.map(([label, key, format, deltaFormat]) => {
      const cells = visible.map(({arm}) => format(arm[key]));
      if (!both) return [label, ...cells];
      const delta = finite(a[key]) && finite(b[key]) ? b[key] - a[key] : NaN;
      const positive = delta > 0 && key !== "t_ppo" && key !== "eta_seconds";
      return [label, ...cells, finite(delta) ? deltaBadge(deltaFormat(delta), positive) : "—"];
    }) : []);
}

const coopPlayers = (metric, suffix = "") => [0, 1].map(n => [`coop_p${n}_${metric}${suffix}`, `P${n}`]);
const coopWins = [["coop_both_alive_win_rate", "双人存活通关"], ["coop_single_survivor_win_rate", "单人存活通关"]];
const coopChartGroups = [
  ["团队通关与关卡推进", [
    ["team-win", "评估 · 团队通关率", "eval", [["win_rate", "团队通关"]], percent],
    ["both-win", "评估 · 双人存活通关率", "eval", [coopWins[0]], percent],
    ["carry-win", "评估 · 单人存活通关率", "eval", [coopWins[1]], percent],
    ["floor", "评估 · 平均到达层数", "eval", [["floor_mean", "平均层数"]], withUnit("层")],
    ["acts", "评估 · 到达第 2／3 幕的比例", "eval", [["reach_act2", "第 2 幕"], ["reach_act3", "第 3 幕"]], percent],
  ]],
  ["P0 与 P1 的存活、倒地与复活", [
    ["train-wins", "训练 · 双人存活与单人存活通关率", "train", coopWins, percent],
    ["survival", "训练 · P0 与 P1 结局存活率", "train", coopPlayers("alive_rate"), percent],
    ["hp", "训练 · P0 与 P1 结局生命值比例", "train", [...coopPlayers("hp_frac"), ["coop_team_hp_frac", "全队"]], percent],
    ["revives", "训练 · 每局战后复活次数", "train", [["coop_revives_mean", "复活"]], withUnit("次/局")],
    ["deaths", "训练 · P0 与 P1 每局倒地次数", "train", coopPlayers("deaths", "_mean"), withUnit("次/局")],
    ["combat-survival", "训练 · 战斗结束时的存活比例", "train", [
      ["coop_combats_both_alive_rate", "双人存活"], ["coop_combats_single_survivor_rate", "单人存活"]], percent],
  ]],
  ["P0 与 P1 的经济、牌组与行动节奏", [
    ["decks", "训练 · P0 与 P1 牌组大小", "train", coopPlayers("deck"), withUnit("张")],
    ["turns", "训练 · P0 与 P1 每局行动回合数", "train", coopPlayers("turns", "_mean"), withUnit("回合/局")],
    ["gold", "评估 · P0 与 P1 结局金币", "eval", coopPlayers("gold"), withUnit("金币")],
    ["policy", "训练 · 策略熵与近似 KL", "train", [["entropy", "策略熵"], ["approx_kl", "近似 KL"]], decimal],
    ["sps", "训练 · 每秒入训步数", "train", [["sps", "总吞吐"]], withUnit("步/秒")],
  ]],
];

const coopPlayerMetrics = [
  ["结局存活率", "alive_rate", percent], ["结局生命值比例", "hp_frac", percent],
  ["结局牌组大小", "deck", withUnit("张")], ["每局倒地次数", "deaths_mean", withUnit("次/局")],
];

function coopKpis(root, arms) {
  const tiles = [
    ["团队评估通关率", arm => percent(arm.win_rate), arm => `评估版本 ${number(arm.eval_version)} · ${unit(arm.eval_step, "步")}`],
    ["双人存活通关率", arm => percent(arm.coop_both_alive_win_rate), () => "占全部评估对局"],
    ["单人存活通关率", arm => percent(arm.coop_single_survivor_win_rate), () => "占全部评估对局"],
    ["平均到达层数", arm => unit(arm.floor_mean, "层"), arm => `第 2 幕 ${percent(arm.reach_act2)} · 第 3 幕 ${percent(arm.reach_act3)}`],
    ...coopPlayerMetrics.map(([label, key, format]) => [`P0 与 P1 ${label}`,
      arm => coopPlayers(key).map(([field]) => format(arm[field])).join(" / ")]),
    ["每局战后复活次数", arm => unit(arm.coop_revives_mean, "次/局")],
    ["战斗结束双人存活率", arm => percent(arm.coop_combats_both_alive_rate)],
    ["训练吞吐", arm => unit(arm.sps, "步/秒"), arm => `累计 ${unit(arm.train_step, "步")} · 版本 ${number(arm.train_version)}`],
  ];
  const grid = el("section", null, "coop-kpis");
  grid.setAttribute("aria-label", "双人运行最新评估与训练指标");
  for (const [title, value, detail] of tiles) {
    const tile = el("article", null, "tile");
    tile.append(el("h3", title));
    for (const {arm, index} of arms) {
      const row = el("div", null, `tile-run ${tone(index)}`);
      row.append(markArm(index), el("strong", value(arm)));
      if (detail) row.append(el("small", detail(arm)));
      tile.append(row);
    }
    grid.append(tile);
  }
  root.append(grid);
}

function coopSeedStrip(run, summary) {
  if (!summary?.seeds?.length) {
    run.append(el("p", "最近一次评估没有记录双人种子明细。", "muted"));
    return;
  }
  const unclassified = summary.wins - summary.both_alive_wins - summary.single_survivor_wins;
  const outcomes = [`通关 ${number(summary.wins)} 局`, `双人存活通关 ${number(summary.both_alive_wins)} 局`,
    `单人存活通关 ${number(summary.single_survivor_wins)} 局`];
  if (unclassified > 0) outcomes.push(`其余通关 ${number(unclassified)} 局`);
  run.append(el("p", [`最近评估 · ${number(summary.total)} 局有种子记录`, ...outcomes].join(" · "), "coop-seed-summary"));
  const strip = el("ul", null, "coop-seeds");
  strip.tabIndex = 0;
  strip.setAttribute("aria-label", `最近评估的 ${summary.seeds.length} 条种子明细，可横向滚动`);
  for (const seed of summary.seeds) {
    const survivalKnown = seed.p0_alive != null && seed.p1_alive != null;
    const result = seed.win == null ? "无结果" : !seed.win ? "未通关" : !survivalKnown ? "通关"
      : seed.p0_alive && seed.p1_alive ? "双人存活通关" : seed.p0_alive !== seed.p1_alive ? "单人存活通关" : "通关";
    const item = el("li", null, "coop-seed");
    item.dataset.win = String(seed.win);
    const life = alive => alive == null ? "—" : alive ? "存活" : "倒地";
    item.append(el("strong", `种子 ${seedText(seed.seed)}`), el("span", `${result} · ${unit(seed.floor, "层")}`),
      el("small", `P0 ${life(seed.p0_alive)} · P1 ${life(seed.p1_alive)}`),
      el("small", `复活 ${number(seed.revives)} 次 · P0 / P1 倒地 ${number(seed.p0_deaths)} / ${number(seed.p1_deaths)} 次`));
    strip.append(item);
  }
  if (summary.total > summary.seeds.length) run.append(el("small", `显示前 ${number(summary.seeds.length)} 条种子明细`));
  run.append(strip);
}

function coopSynergy(root, arms) {
  const title = "P0 与 P1 配合与种子结果";
  const panel = el("details", null, "card coop-synergy");
  panel.open = !collapsedGroups.has(title);
  panel.append(el("summary", title));
  for (const {arm, index} of arms) {
    const run = el("section", null, "coop-synergy-run");
    const heading = el("h3");
    heading.append(markArm(index));
    run.append(heading);
    const bars = el("div", null, "coop-bars");
    for (const [label, key, format] of coopPlayerMetrics) {
      const values = coopPlayers(key).map(([field]) => arm[field]);
      const max = format === percent ? 1 : Math.max(1, ...values.filter(finite));
      const row = el("div", null, "coop-bar-row");
      row.append(el("span", label));
      values.forEach((value, player) => {
        const cell = el("div", null, `coop-bar-player ${tone(player)}`);
        cell.append(el("span", `P${player} ${format(value)}`));
        if (finite(value)) {
          const bar = el("meter");
          bar.max = max;
          bar.value = value;
          bar.setAttribute("aria-hidden", "true");
          cell.append(bar);
        }
        row.append(cell);
      });
      bars.append(row);
    }
    run.append(bars);
    coopSeedStrip(run, arm.latest_eval_seed_coop);
    panel.append(run);
  }
  panel.addEventListener("toggle", () => {
    if (!panel.isConnected) return;
    if (panel.open) collapsedGroups.delete(title); else collapsedGroups.add(title);
  });
  root.append(panel);
}

function renderCoop(root) {
  const arms = visibleArms();
  if (!arms.length) {
    const empty = card(dashboardArms().length ? "双人运行已隐藏" : "等待双人训练记录", "coop-empty");
    const instructions = el("p", null, "muted");
    if (dashboardArms().length) instructions.textContent = "用上方的运行按钮显示要查看的双人实验。";
    else instructions.append("训练时使用 ", el("code", "--players 2"), "，并将该运行目录通过 ",
      el("code", "--arm NAME=PATH"), " 加入 Training Hub，或放到面板监视的实验目录下。");
    empty.append(instructions);
    root.append(empty);
    return;
  }
  coopKpis(root, arms);
  coopSynergy(root, arms);
  for (const [title, specs] of coopChartGroups) {
    charts(root, title, specs.map(([id, label, stream, fields, format]) => [
      `coop-${id}`, label, stream, fields, format, { svg: true, bounds: format === percent ? [0, 1] : undefined },
    ]));
  }
}

function renderTrain(root) {
  const byAct = key => [1, 2, 3].map(act => [key(act), `第 ${act} 幕`]);
  charts(root, "整局进展", [trainFloor, ["train-reach", "训练进幕与通关", "train", [
    ["run_reach_act2", "进二幕"], ["run_reach_act3", "进三幕"], ["run_win_rate", "通关"]], percent, { bounds: [0, 1] }],
    ["train-return", "整局回报与奖励项", "train", [
      ["run_return", "整局回报"], ["run_hp_shaped", "血量奖励"], ["run_dmg_shaped", "战损奖励"]]],
    ["train-hp", "生命值变化", "train", [["hp_delta", "平均生命值变化"]]],
    ["train-episodes", "完整对局、专项战斗与截断", "train", [
      ["run_episodes", "结束整局"], ["combat_episodes", "专项战斗"], ["stuck", "卡住／截断"]], number],
    ["train-rooms", "每局平均完成房间", "train", [["run_rooms_mean", "完成房间"]], withUnit("间")],
    ["train-room-coverage", "房间计数覆盖率", "train", [["run_rooms_coverage", "有房间记录的结束局"]], percent],
    ["train-run-time", "整局耗时", "train", [["run_seconds_median", "中位"], ["run_seconds_p90", "P90"]], withUnit("秒")],
  ]);
  charts(root, "战斗与局外决策", [
    ["actual-boss", "完整对局中的 Boss 胜率", "train", byAct(act => `actual_boss_act${act}_win_rate`), percent, { bounds: [0, 1] }],
    ["course-boss", "战斗课程 Boss 胜率", "train", byAct(act => `boss_act${act}_win_rate`), percent, { bounds: [0, 1] }],
    ["monster", "各幕普通战训练胜率", "train", byAct(act => `act${act}_monster`), percent, { bounds: [0, 1] }],
    ["elite", "各幕精英战训练胜率", "train", byAct(act => `act${act}_elite`), percent, { bounds: [0, 1] }],
    ["mixed-course", "混合课程胜率", "train", [["mix_monster", "普通战"], ["mix_elite", "精英战"]], percent, { bounds: [0, 1] }],
    ["potions", "药水使用与奖励", "train", [
      ["elite_pots", "每场精英战用药"], ["run_pot_wasted", "丢弃药水"], ["run_pot_cost", "药水奖励项"]]],
    ["deaths", "战斗死亡", "train", [["deaths_monster", "普通战"], ["deaths_elite", "精英战"], ["deaths_boss", "Boss"]], number],
    ["actions", "每批局外决策", "train", [
      ["actions_card_reward", "选牌"], ["actions_shop", "商店"], ["actions_event", "事件"],
      ["actions_rest_site", "休息点"], ["actions_map", "路线"], ["actions_rewards", "奖励"]], number],
  ]);
  charts(root, "课程与失败重练", [
    ["curriculum-progress", "课程自适应进度", "train", [["progress", "课程进度"]], percent, { bounds: [0, 1] }],
    ["failure-pool", "失败池与重练次数", "train", [["failure_pool_size", "失败池容量"], ["failure_restarts", "重练次数"]], compact],
    ["failure-win", "失败重练通关率", "train", [["failure_restart_win_rate", "通关"]], percent, { bounds: [0, 1] }],
  ]);
  charts(root, "PPO 与优化器", [
    ["loss", "策略与价值损失", "train", [["loss_pi", "策略"], ["loss_v", "战斗价值"], ["loss_v_macro", "全局价值"]]],
    ["entropy", "策略熵", "train", [["entropy", "战斗"], ["entropy_macro", "局外"], ["entropy_map", "路线"]]], klChart,
    ["clip", "PPO 裁剪比例", "train", [["clip_frac", "裁剪比例"]], percent, { bounds: [0, 1] }], valueEV,
    ["gradient", "梯度范数与裁剪", "train", [["grad_norm", "梯度范数"], ["grad_clip", "裁剪比例"]]],
    ["learning-rate", "优化器学习率", "train", [["lr_now", "Adam"], ["muon_lr", "Muon"]]],
    ["epochs", "学习轮次与非有限跳步", "train", [["epochs", "完成轮次"], ["nan_skipped", "非有限跳步"]], number],
    ["auxiliary-loss", "辅助头损失", "train", [["fh_loss", "未来预测"], ["phi_loss", "构筑价值"]]],
    ["prune-loss", "搜索监督损失", "train", [["prune_teacher_loss", "每次使用标签的平均损失"]]],
    ["prune-samples", "搜索监督样本数", "train", [
      ["prune_teacher_rows", "带正标签的决策步"], ["prune_teacher_uses", "标签使用次数"]], compact],
    ["prune-coverage", "搜索监督覆盖率", "train", [["prune_teacher_coverage", "正标签决策步占比"]], percent],
    ["optimizer-steps", "累计优化器更新次数", "train", [["optimizer_steps", "更新次数"]], compact],
  ]);
  charts(root, "吞吐与样本质量", [throughput,
    ["dt-version", "每版本墙钟耗时", "train", [["dt_version", "相邻版本间隔"]], withUnit("秒")],
    ["lag", "采集策略版本滞后", "train", [["lag", "平均滞后版本"]]],
    ["stale", "每批入训与过期样本", "train", [
      ["admitted", "入训"], ["stale_steps", "过期"], ["remote_used", "远端入训"]], compact],
    ["stale-ratio", "样本过期比例", "train", [["stale_frac", "过期比例"]], percent, { bounds: [0, 1] }],
    ["macro-fraction", "局外样本占比", "train", [["macro_frac", "局外占比"]], percent, { bounds: [0, 1] }], provenance,
  ]);
}

function entryButton(index, stream, row) {
  const label = finite(row.version) ? `v${row.version}` : `${number(row.step)} 步`;
  const button = el("button", label);
  button.type = "button";
  button.setAttribute("aria-label", `${runName(index)} ${label} 原始记录`);
  button.addEventListener("click", () => openDetail(index, stream, row.version, row.step, button));
  return button;
}

function openChart(plot, trigger) {
  inspectorRequest++;
  const dialog = byId("inspector");
  detailTrigger = trigger;
  expandedChart ??= { plot, ...chartCard(plot, true) };
  dialog.classList.add("chart-inspector");
  byId("back-to-chart").hidden = true;
  byId("inspector-source").textContent = "图表";
  byId("inspector-title").textContent = plot.title;
  byId("inspector-content").replaceChildren(expandedChart.box);
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
  byId("close-detail").focus({ preventScroll: true });
  expandedChart.draw();
}

async function openDetail(index, stream, version, step, trigger) {
  const request = ++inspectorRequest, dialog = byId("inspector"), root = byId("inspector-content");
  if (!expandedChart) detailTrigger = trigger;
  dialog.classList.remove("chart-inspector");
  byId("back-to-chart").hidden = !expandedChart;
  byId("inspector-source").textContent = `${runName(index)} · ${streams[stream]}`;
  byId("inspector-title").textContent = finite(version) ? `版本 v${version}` : `累计 ${number(step)} 步`;
  root.replaceChildren(el("p", "正在读取原始记录", "empty"));
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
  byId("close-detail").focus({ preventScroll: true });
  const params = { arm: index, stream };
  if (finite(version)) params.version = version;
  if (finite(step)) params.step = step;
  try {
    const raw = await api("detail", params);
    if (request !== inspectorRequest || !dialog.open) return;
    const row = { ...raw, ...raw.data, ...raw.metrics, ...raw.eval };
    root.replaceChildren();
    if (stream === "eval") {
      let seeds = row.seed_results;
      if (!Array.isArray(seeds) && row.per_seed && typeof row.per_seed === "object") {
        seeds = Object.entries(row.per_seed).map(([seed, episode]) => ({ seed, ...episode }));
      }
      if (!Array.isArray(seeds) && Array.isArray(row.eval_seeds ?? row.seeds) && Array.isArray(row.wins)) {
        seeds = (row.eval_seeds ?? row.seeds).map((seed, i) => ({ seed, win: row.wins[i], floor: row.floors?.[i] }));
      }
      if (!Array.isArray(seeds) && row.wins && !Array.isArray(row.wins) && typeof row.wins === "object") {
        seeds = Object.entries(row.wins).map(([seed, win]) => ({ seed, win, floor: row.floors?.[seed] }));
      }
      table(root, "逐种子结果", ["种子", "到达幕", "到达层", "完成房间", "结果"], (Array.isArray(seeds) ? seeds : []).map(item => [
        seedText(item?.seed), number(item?.act), number(item?.floor), number(item?.rooms),
        item?.win ? "通关" : item?.stuck ? "截断" : [false, 0].includes(item?.win) ? "失败" : "—",
      ]), true);
    }
    const detail = el("details");
    detail.open = stream === "metrics";
    detail.append(el("summary", "原始 JSON"), el("pre", JSON.stringify(raw, null, 2)));
    root.append(detail);
  } catch (error) {
    if (request === inspectorRequest && dialog.open) root.replaceChildren(el("p", `无法读取该记录 · ${error.message}`, "empty"));
  }
}

function pairedEval(root, arms) {
  const box = card("固定种子配对比较", "comparator");
  const controls = el("div", null, "controls");
  const entries = arms.filter(({arm}) => arm.eval_history.length);
  const selectors = ["基准", "候选"].map((label, side) => {
    const group = el("div", null, "compare-side");
    const arm = el("select"), version = el("select");
    arm.id = `pair-arm-${side}`;
    version.id = `pair-version-${side}`;
    for (const item of entries) arm.add(new Option(item.arm.name, item.arm.name));
    const fallback = entries[Math.min(side, entries.length - 1)]?.arm.name;
    arm.value = entries.some(item => item.arm.name === pairedSelections[side]?.arm) ? pairedSelections[side].arm : fallback ?? "";
    const armLabel = el("label", `${label}运行`), versionLabel = el("label", `${label}版本`);
    armLabel.append(arm);
    versionLabel.append(version);
    group.append(armLabel, versionLabel);
    controls.append(group);
    return { arm, version };
  });
  const summary = el("p", null, "muted");
  summary.setAttribute("role", "status");
  box.append(controls, summary);
  root.append(box);
  const result = table(root, "逐种子配对结果", ["种子", "基准层数", "基准通关", "候选层数", "候选通关", "层数差（候选 − 基准）", "结果"], [], true);
  const outcomes = { a_only: "仅基准通关", b_only: "仅候选通关", both_win: "都通关", both_lose: "都失败" };
  function fillVersions(side) {
    const { arm, version } = selectors[side];
    const history = entries.find(item => item.arm.name === arm.value)?.arm.eval_history ?? [];
    const options = history.map(row => {
      const name = finite(row.version) ? `v${row.version}` : `${number(row.step)} 步`;
      return new Option([name, finite(row.version) && finite(row.step) ? `${number(row.step)} 步` : "", row.weights, row.seed_set]
        .filter(Boolean).join(" · "), JSON.stringify([row.version ?? null, row.step ?? null]));
    });
    version.replaceChildren(...options);
    const saved = pairedSelections[side];
    if (saved?.arm === arm.value && options.some(option => option.value === saved.version)) version.value = saved.version;
    else if (side === 0 && entries.length === 1 && history.length > 1) version.selectedIndex = history.length - 1;
    arm.disabled = version.disabled = !options.length;
  }
  function renderResult(pair) {
    if (!pair) {
      summary.textContent = "这两次评估没有可配对的种子，或评估模式及权重类型不同。";
      result.setRows([], "没有配对结果");
      return;
    }
    const [low, high] = pair.win_rate_ci_95;
    summary.textContent = `${number(pair.matched_seeds)} 个共同种子 · 通关率差 ${pp(pair.win_rate_diff)} · `
      + `95% 重采样区间 [${pp(low)}, ${pp(high)}] · 精确 McNemar 检验 p = ${decimal(pair.mcnemar_p_value)} · `
      + `平均层数差 ${signed(pair.floor_mean_diff)} 层 · 仅候选通关 ${number(pair.b_only)} 局 · 仅基准通关 ${number(pair.a_only)} 局`;
    result.setRows(pair.per_seed_comparison.map(row => [seedText(row.seed), decimal(row.a_floor), row.a_win ? "是" : "否",
      decimal(row.b_floor), row.b_win ? "是" : "否", signed(row.delta_floor), outcomes[row.outcome]]));
  }
  async function compare() {
    const request = ++pairRequest;
    if (selectors.some(({version}) => !version.value)) {
      summary.textContent = "等待两次有种子记录的评估";
      return;
    }
    const params = {};
    selectors.forEach(({ arm, version }, side) => {
      const key = side === 0 ? "a" : "b";
      const [v, step] = JSON.parse(version.value);
      pairedSelections[side] = { arm: arm.value, version: version.value };
      params[`arm_${key}`] = entries.find(item => item.arm.name === arm.value).index;
      if (v !== null) params[`version_${key}`] = v;
      if (step !== null) params[`step_${key}`] = step;
    });
    const key = JSON.stringify([overview.updated_at, params]);
    if (pairCache?.key === key) {
      renderResult(pairCache.pair);
      return;
    }
    summary.textContent = "正在比较共同种子";
    result.setRows([], "正在计算");
    try {
      const response = await api("paired", params);
      if (request !== pairRequest) return;
      pairCache = { key, pair: response.comparison };
      renderResult(response.comparison);
    } catch (error) {
      if (request === pairRequest) {
        summary.textContent = `读取配对结果失败 · ${error.message}`;
        result.setRows([], "无法读取配对结果");
      }
    }
  }
  selectors.forEach(({arm, version}, side) => {
    fillVersions(side);
    arm.addEventListener("change", () => { fillVersions(side); compare(); });
    version.addEventListener("change", compare);
  });
  compare();
}

function renderEval(root) {
  charts(root, "固定种子评估曲线（EMA 与未标记权重的历史记录）", [
    ["eval-progress", "通关与进幕", "eval", [
      ["win_rate", "通关"], ["reach_act2", "进二幕"], ["reach_act3", "进三幕"]], percent, { bounds: [0, 1] }],
    floorChart,
    ["eval-milestones", "各幕里程碑", "eval", [
      ["reach_act1_boss", "到达一幕 Boss"], ["reach_act2", "进二幕"],
      ["reach_act2_boss", "到达二幕 Boss"], ["reach_act3", "进三幕"]], percent, { bounds: [0, 1] }],
    ["eval-counts", "评估局数与卡住局数", "eval", [["runs", "评估局数"], ["stuck", "卡住／截断"]], number],
    ["eval-rooms", "完成房间", "eval", [["rooms_mean", "均值"], ["rooms_p90", "P90"]], withUnit("间")],
  ]);
  const arms = visibleArms();
  const history = arms.flatMap(({arm, index}) => arm.eval_history.map(row => ({ row, index })));
  if (history.length) pairedEval(root, arms);
  history.sort((a, b) => (b.row.time ?? 0) - (a.row.time ?? 0) || (b.row.step ?? -1) - (a.row.step ?? -1)
    || (b.row.version ?? -1) - (a.row.version ?? -1) || a.index - b.index);
  table(root, "独立评估历史", ["组别", "版本", "累计入训", "评估时间", "胜局", "局数", "进二幕", "进三幕",
    "均层", "中位", "P90", "最远", "卡住"], history.map(({row, index}) => {
    const runs = row.runs ?? row.episodes;
    const wins = row.win_count ?? (finite(runs) && finite(row.win_rate) ? Math.round(runs * row.win_rate) : null);
    return [markArm(index), entryButton(index, "eval", row), number(row.step), clock(row.time), number(wins), number(runs),
      percent(row.reach_act2), percent(row.reach_act3), decimal(row.floor_mean), decimal(row.floor_median),
      decimal(row.floor_p90), number(row.floor_max), number(row.stuck)];
  }), true);
}

const insightActs = [1, 2, 3];
const insightRooms = { monster: "普通战", elite: "精英战", boss: "Boss" };
const insightRoomLabel = room => insightRooms[room] ?? ({ noncombat: "非战斗", unknown: "未知" })[room] ?? room;
const insightChoiceLabels = {
  heal: "回血", upgrade: "升级", skip: "跳过", card: "买牌", relic: "买遗物",
  potion: "买药水", purge: "删牌", leave: "离开",
};
const insightOrder = { room: "", encounters: "hardest", cards: "offered" };
const insightRate = (picked, offered) => offered > 0 ? picked / offered : null;
const insightTotal = (items, key) => items.reduce((sum, item) => sum + (item?.[key] ?? 0), 0);
const entityKinds = { encounters: "monster", cards: "card", relics: "relic", events: "event" };
let mediaPopover, mediaTrigger;

function mediaImage(src, className) {
  const image = el("img", null, className);
  image.loading = "lazy";
  image.decoding = "async";
  image.alt = "";
  image.referrerPolicy = "no-referrer";
  image.onerror = () => { image.hidden = true; };
  image.src = src;
  return image;
}

function hideMediaPopover() {
  if (!mediaTrigger) return;
  mediaTrigger.removeAttribute("aria-describedby");
  mediaTrigger = null;
  mediaPopover.hidden = true;
  mediaPopover.replaceChildren();
}

function showMediaPopover(cell, kind, title, {meta, desc}, artwork, event) {
  hideMediaPopover();
  if (!mediaPopover) {
    mediaPopover = el("div", null, "media-popover");
    mediaPopover.id = "insights-media-preview";
    mediaPopover.setAttribute("role", "tooltip");
    document.body.append(mediaPopover);
  }
  const heading = el("div", null, "entity-heading");
  heading.append(el("strong", title));
  if (meta) heading.append(el("span", meta, "entity-meta"));
  mediaPopover.append(heading);
  const bounds = cell.getBoundingClientRect();
  const x = event.type === "focus" ? bounds.right : event.clientX;
  const y = event.type === "focus" ? bounds.top : event.clientY;
  const position = () => {
    if (mediaTrigger !== cell) return;
    const {width, height} = mediaPopover.getBoundingClientRect();
    const margin = 8, gap = 12;
    const right = document.documentElement.clientWidth, bottom = document.documentElement.clientHeight;
    const left = x + gap + width <= right - margin ? x + gap : x - width - gap;
    const top = y + gap + height <= bottom - margin ? y + gap : y - height - gap;
    mediaPopover.style.left = `${clamp(left, margin, right - width - margin)}px`;
    mediaPopover.style.top = `${clamp(top, margin, bottom - height - margin)}px`;
  };
  if (artwork) {
    const image = mediaImage(artwork, "media-artwork");
    image.dataset.kind = kind;
    image.addEventListener("load", position);
    image.addEventListener("error", position);
    mediaPopover.append(image);
  }
  if (desc) mediaPopover.append(el("p", desc, "media-description"));
  mediaTrigger = cell;
  mediaPopover.hidden = false;
  cell.setAttribute("aria-describedby", mediaPopover.id);
  position();
}

function insightEntity(field, raw, entry = {}) {
  const kind = entityKinds[field];
  const title = [entry.event_name, entry.option_name].filter(Boolean).join(" · ") || entry.name || raw;
  const cell = el("div", null, "entity-cell");
  const images = kind === "monster" && entry.images?.length ? entry.images.slice(0, 2) : [entry.image];
  for (const image of images) {
    if (image) cell.append(mediaImage(image, `entity-thumb ${kind}`));
  }
  const text = el("div", null, "entity-text");
  const heading = el("div", null, "entity-heading");
  heading.append(el("strong", title));
  if (kind === "card" && entry.meta) heading.append(el("span", entry.meta, "entity-meta"));
  text.append(heading);
  if (title !== raw) text.append(el("small", raw, "entity-id"));
  cell.append(text);
  const artwork = entry.preview || entry.image || images[0];
  if (artwork || entry.desc) {
    cell.tabIndex = 0;
    const show = event => showMediaPopover(cell, kind, title, entry, artwork, event);
    const hide = () => { if (mediaTrigger === cell) hideMediaPopover(); };
    cell.addEventListener("mouseenter", show);
    cell.addEventListener("focus", show);
    cell.addEventListener("mouseleave", hide);
    cell.addEventListener("blur", hide);
  }
  return cell;
}

function insightRows(arms, items, key = "name") {
  const rows = new Map();
  arms.forEach(({data}, index) => {
    for (const item of items(data)) {
      if (!rows.has(item[key])) rows.set(item[key], { ...item, values: Array(arms.length).fill(null) });
      rows.get(item[key]).values[index] = item;
    }
  });
  return [...rows.values()];
}

function insightBar(index, rate, text) {
  if (!finite(rate)) return "—";
  const item = el("div", null, `insight-bar ${tone(index)}`);
  const label = el("div", null, "insight-bar-label");
  label.append(el("span", text), el("strong", percent(rate)));
  const meter = el("progress");
  meter.max = 1;
  meter.value = rate;
  meter.setAttribute("aria-hidden", "true");
  item.append(label, meter);
  return item;
}

function insightSort(box, key, selection, options) {
  const controls = el("div", null, "insight-section-head");
  const heading = box.querySelector("h3");
  heading.before(controls);
  controls.append(heading);
  const field = el("label", "排序", "control-field");
  const select = el("select");
  select.id = `insights-sort-${key}`;
  select.append(...options.map(([value, text]) => new Option(text, value)));
  select.value = selection;
  select.addEventListener("change", () => {
    insightOrder[key] = select.value;
    renderPage();
  });
  field.append(select);
  controls.append(field);
  return controls;
}

function renderInsights(root) {
  const windowSize = Number(byId("insights-window").value);
  if (!insights || insights.requestedWindow !== windowSize) {
    const status = el("p", insightsError ?? "正在读取评估明细", "empty");
    status.setAttribute("role", "status");
    root.append(status);
    return;
  }
  const { arms: payload, window: actualWindow, media } = insights.data;
  const arms = (overview.arms.length ? overview.arms : payload).map((arm, index) => ({
    arm, index, data: payload.find(run => run.name === arm.name) ?? {},
  })).filter(({arm}) => !hiddenArms.has(arm.name));
  if (!arms.length) {
    root.append(el("p", "请选择要显示的运行", "empty"));
    return;
  }
  const act = Number(byId("insights-act").value);
  const query = byId("insights-search").value.trim().toLowerCase();
  const matches = (...labels) => !query || labels.some(text => typeof text === "string" && text.toLowerCase().includes(query));
  const entityMedia = (field, name) => {
    const entries = media?.[field];
    if (entries && Object.hasOwn(entries, name)) return entries[name];
  };
  const entityCell = (field, name) => insightEntity(field, name, entityMedia(field, name));
  const matchEntity = (field, name, ...labels) => {
    const {name: localized, event_name, option_name} = entityMedia(field, name) ?? {};
    return matches(name, localized, event_name, option_name, ...labels);
  };
  if (actualWindow !== windowSize) {
    const windowText = actualWindow === 0 ? "全部评估" : `最近 ${number(actualWindow)} 次评估`;
    root.append(el("p", `数据服务返回的窗口为${windowText}。`, "insight-notice"));
  }
  const status = el("div", null, "insight-grid insight-status");
  for (const {arm, data, index} of arms) {
    const item = el("div", null, "card");
    const hasDetails = data.cards?.items?.length || data.cards?.screen_offered || data.relics?.items?.length ||
      data.relics?.screen_offered || data.events?.length || data.encounters?.length || data.deaths?.length ||
      Object.keys(data.deck_at ?? {}).length || Object.keys(data.rest ?? {}).length || Object.keys(data.shop ?? {}).length;
    item.append(el("strong", arm.name, `arm-label ${tone(index)}`));
    if (data.eval_count) {
      const version = finite(data.latest_eval_version) ? ` · 最新版本 v${number(data.latest_eval_version)}` : "";
      item.append(el("p", `汇总 ${number(data.eval_count)} 条评估记录${version}`, "muted"));
      if (!hasDetails) item.append(el("p", "该组的评估记录还没有选取、战斗或构筑明细。", "muted"));
    } else item.append(el("p", "该组还没有评估记录。首次评估写入后会在这里显示明细。", "muted"));
    status.append(item);
  }
  root.append(status);
  const a = arms.findIndex(({index}) => index === 0), b = arms.findIndex(({index}) => index === 1);
  const comparing = a >= 0 && b >= 0;
  const columns = label => arms.map(({arm}) => `${arm.name} ${label}`);
  const deltaColumns = comparing ? [`${arms[b].arm.name} − ${arms[a].arm.name}`] : [];
  const delta = (row, key) => {
    const left = row.values[a]?.[key], right = row.values[b]?.[key];
    return finite(left) && finite(right) ? right - left : null;
  };
  const deltaCells = (row, key) => comparing ? [pp(delta(row, key))] : [];
  const byName = (left, right) => left.name.localeCompare(right.name);
  const byActRoom = row => (!act || row.act === act) && (!insightOrder.room || row.room === insightOrder.room);
  const matchEncounter = row => matchEntity("encounters", row.name, row.key, insightRoomLabel(row.room));
  const actRoom = row => [row.act && `第 ${row.act} 幕`, insightRoomLabel(row.room)].filter(Boolean).join(" · ") || "—";
  const rate = (row, numerator, denominator) =>
    insightRate(insightTotal(row.values, numerator), insightTotal(row.values, denominator));
  const empty = "当前筛选条件下没有记录";

  const encounters = insightRows(arms, data => data.encounters ?? [], "key").filter(row => byActRoom(row) && matchEncounter(row));
  const encounterOrder = {
    hardest: (x, y) => rate(x, "wins", "total") - rate(y, "wins", "total"),
    easiest: (x, y) => rate(y, "wins", "total") - rate(x, "wins", "total"),
    count: (x, y) => insightTotal(y.values, "total") - insightTotal(x.values, "total"),
    delta: (x, y) => (delta(x, "win_rate") ?? Infinity) - (delta(y, "win_rate") ?? Infinity),
  };
  const encounterSort = !comparing && insightOrder.encounters === "delta" ? "hardest" : insightOrder.encounters;
  encounters.sort((x, y) => encounterOrder[encounterSort](x, y) || byName(x, y));
  const encounterTable = table(root, "关卡通关率排行", [
    "关卡名称", "幕 / 类型", ...columns("胜 / 总"), ...deltaColumns, ...columns("平均掉血"),
  ], [], true);
  encounterTable.setRows(encounters.map(row => [
    entityCell("encounters", row.name), actRoom(row), ...row.values.map((item, i) => insightBar(
      arms[i].index, item?.win_rate, `${number(item?.wins)} / ${number(item?.total)}`)),
    ...deltaCells(row, "win_rate"), ...row.values.map(item => finite(item?.avg_hp_delta) ? percent(-item.avg_hp_delta) : "—"),
  ]), empty);
  const encounterHead = insightSort(encounterTable.box, "encounters", encounterSort, [
    ["hardest", "胜率从低到高（最难）"], ["easiest", "胜率从高到低"], ["count", "按场次"],
    ...(comparing ? [["delta", "按胜率差"]] : []),
  ]);
  const roomControls = el("div", null, "insight-room-pills");
  roomControls.setAttribute("role", "group");
  roomControls.setAttribute("aria-label", "关卡类型");
  for (const [room, text] of [["", "全部"], ...Object.entries(insightRooms)]) {
    const button = el("button", text);
    button.type = "button";
    button.id = `insights-room-${room || "all"}`;
    button.setAttribute("aria-pressed", String(room === insightOrder.room));
    button.addEventListener("click", () => {
      insightOrder.room = room;
      renderPage();
    });
    roomControls.append(button);
  }
  roomControls.append(el("small", "平均掉血按最大生命值的比例计算。", "insight-room-note"));
  encounterHead.after(roomControls);

  const deaths = insightRows(arms, data => (data.deaths ?? []).filter(byActRoom), "key");
  const deathTotals = arms.map((_, i) => insightTotal(deaths.map(row => row.values[i]), "count"));
  const deathTable = table(root, "致死关卡榜（前 10 项）", ["关卡名称", "幕 / 类型", ...columns("死亡局数 / 占比")], []);
  deathTable.setRows(deaths.filter(matchEncounter)
    .sort((x, y) => insightTotal(y.values, "count") - insightTotal(x.values, "count") || byName(x, y))
    .slice(0, 10).map(row => [entityCell("encounters", row.name), actRoom(row), ...row.values.map((item, i) => item
      ? insightBar(arms[i].index, insightRate(item.count, deathTotals[i]), `${number(item.count)} 局`) : "—")]), empty);

  function offers(field, title, label, action) {
    const pick = (item, selectedAct) => {
      const offered = selectedAct ? item.acts_offered?.[selectedAct - 1] ?? 0 : item.offered;
      const picked = selectedAct ? item.acts_picked?.[selectedAct - 1] ?? 0 : item.picked;
      return { ...item, offered, picked, rate: insightRate(picked, offered) };
    };
    const items = insightRows(arms, data => (field === "events" ? data.events ?? [] : data[field]?.items ?? [])
      .filter(item => matchEntity(field, item.name)).map(item => pick(item, act)).filter(item => item.offered > 0));
    const byOffers = (x, y) => insightTotal(y.values, "offered") - insightTotal(x.values, "offered");
    const sort = field === "cards" && (comparing || insightOrder.cards !== "delta") ? insightOrder.cards : "offered";
    const order = {
      offered: byOffers,
      rate: (x, y) => rate(y, "picked", "offered") - rate(x, "picked", "offered"),
      delta: (x, y) => (delta(y, "rate") ?? -Infinity) - (delta(x, "rate") ?? -Infinity),
    };
    items.sort((x, y) => order[sort](x, y) || byOffers(x, y) || byName(x, y));
    const perAct = field === "cards" ? (act ? [act] : insightActs) : [];
    const grid = table(root, title, [label, ...columns(action), ...deltaColumns, ...perAct.map(i => `第 ${i} 幕抓率`)], [], true);
    grid.setRows(items.map(row => [
      entityCell(field, row.name), ...row.values.map((item, i) => insightBar(
        arms[i].index, item?.rate, `${number(item?.picked)} / ${number(item?.offered)}`)),
      ...deltaCells(row, "rate"), ...perAct.map(i => {
        const group = el("div", null, "insight-act-rate");
        arms.forEach(({arm, index}, j) => {
          const item = row.values[j] && pick(row.values[j], i);
          const line = el("span", `${arm.name} ${percent(item?.rate)}`, `arm-label ${tone(index)}`);
          if (item?.offered) line.title = `${number(item.picked)} 次抓取 / ${number(item.offered)} 次出现`;
          group.append(line);
        });
        return group;
      }),
    ]), empty);
    if (field === "cards") insightSort(grid.box, "cards", sort, [
      ["offered", "按出现次数"], ["rate", "按抓率"], ...(comparing ? [["delta", "按抓率差"]] : []),
    ]);
    if (field === "events") return;
    const summary = el("div", null, "insight-screens");
    for (const {arm, index, data} of arms) {
      const stats = data[field];
      const offered = act ? stats?.acts_screen_offered?.[act - 1] : stats?.screen_offered;
      const skipped = act ? stats?.acts_screen_skipped?.[act - 1] : stats?.screen_skipped;
      const label = field === "cards" ? "选牌界面" : "遗物界面";
      const text = offered ? `${label} ${number(offered)} 次 · 跳过率 ${percent(insightRate(skipped, offered))}` : `暂无${label}记录`;
      const chip = el("div", null, "insight-screen");
      chip.append(markArm(index, arm.name), el("span", text));
      summary.append(chip);
    }
    grid.box.querySelector(".table-wrap").before(summary);
  }

  offers("cards", "卡牌抓率排行", "卡牌", "抓 / 见");
  offers("relics", "遗物选取率排行", "遗物", "选 / 见");
  const choices = el("div", null, "insight-grid");
  root.append(choices);
  for (const [field, title] of [["rest", "休息点选择占比"], ["shop", "商店行为占比"]]) {
    const items = insightRows(arms, data => {
      const entries = Object.entries(data[field] ?? {});
      const samples = entries.map(([name, item]) => ({ name, count: act ? item.acts?.[act - 1] ?? 0 : item.count }));
      const total = insightTotal(samples, "count");
      return samples.filter(item => item.count).map(item => ({ ...item, fraction: insightRate(item.count, total) }));
    });
    const grid = table(choices, title, ["选择", ...columns("次数 / 占比")], []);
    const found = items.filter(row => matches(row.name, insightChoiceLabels[row.name]));
    grid.setRows(found.sort((x, y) => insightTotal(y.values, "count") - insightTotal(x.values, "count") || byName(x, y))
      .map(row => [insightChoiceLabels[row.name] ?? row.name, ...row.values.map((item, i) => item
        ? insightBar(arms[i].index, item.fraction, `${number(item.count)} 次`) : "—")]), act && !items.length ? "该幕暂无分幕选择记录" : empty);
  }
  offers("events", "事件选项选择率排行", "事件 / 选项", "选 / 见");
  const deckTable = table(root, "各幕构筑与资源概览", ["幕", "指标", ...arms.map(({arm}) => arm.name)], []);
  const deckRows = insightActs.filter(i => !act || i === act).flatMap(i => {
    const stats = arms.map(({data}) => data.deck_at?.[`act${i}`]);
    if (!stats.some(Boolean)) return [];
    return [["平均卡组张数", "avg_deck", "张"], ["平均血量", "avg_hp", "生命值"], ["平均金币", "avg_gold", "金币"],
      ["记录数", "count", "条"]].filter(([label]) => matches(`第 ${i} 幕`, label))
      .map(([label, key, suffix]) => [`第 ${i} 幕`, label, ...stats.map(item => unit(item?.[key], suffix))]);
  });
  deckTable.setRows(deckRows, empty);
}

function hardwareChart(key, title, format, bounds) {
  const fields = data => [[key, "整组"], ...Object.keys(data).filter(field => field.startsWith("gpu.") && field.endsWith(`.${key}`))
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true })).map(field => [field, `GPU ${field.split(".")[1]}`])];
  return [key, title, "hardware", fields, format, { axis: "time", bounds, keys: [key] }];
}

function renderSystems(root) {
  const arms = visibleArms();
  charts(root, "GPU 硬件遥测", [
    hardwareChart("gpu_util", "GPU 利用率", x => unit(x, "%"), [0, 100]),
    hardwareChart("mem_used_gb", "显存用量", withUnit("GiB")),
    hardwareChart("power_w", "GPU 功耗", withUnit("W")),
    hardwareChart("temp_c", "GPU 温度", withUnit("°C")),
  ]);
  charts(root, "批次阶段与样本来源", [stageTimes, provenance, overlapTimes, overlapRate]);
  const asGiB = mb => finite(mb) ? unit(mb / 1024, "GiB") : "—";
  const readings = arms.flatMap(({arm, index}) => [[markArm(index), "整组", unit(arm.gpu_util, "%"), unit(arm.mem_used_gb, "GiB"),
    unit(arm.power_w, "W"), unit(arm.temp_c, "°C")], ...arm.gpus.map(gpu => [markArm(index),
    `GPU ${gpu.index}${String(gpu.index) !== gpu.name ? ` · ${gpu.name}` : ""}`, unit(gpu.util, "%"),
    `${asGiB(gpu.mem_used_mb)} / ${asGiB(gpu.mem_total_mb)}`, unit(gpu.power_w, "W"), unit(gpu.temp_c, "°C")])]);
  table(root, "最新 GPU 读数", ["运行", "设备", "利用率", "显存已用 / 总量", "功耗", "温度"], readings);
  const duty = table(root, "GPU 利用率时间统计", ["运行", "设备", "有效采样时间", "时间加权平均利用率", "利用率低于 20% 的时间占比"],
    arms.flatMap(({arm, index}) => arm.gpu_duty.map(row => [markArm(index), row.index == null ? "整组" : `GPU ${row.index}`,
      duration(row.sampled_seconds), unit(row.mean_util_pct, "%"), unit(row.low_util_pct, "%")])));
  duty.box.append(el("p", "按相邻采样之间的时间加权。超过典型采样间隔 3 倍的区间不计入。", "muted"));
  const timing = [["t_collect", "采集或等待采集"], ["t_prep", "组批"], ["t_ppo", "PPO"], ["t_checkpoint", "检查点"]];
  const bottlenecks = arms.map(({arm, index}) => {
    const measured = timing.filter(([key]) => finite(arm[key])).sort((a, b) => arm[b[0]] - arm[a[0]]);
    const longest = measured[0];
    return [markArm(index), longest ? `${longest[1]} · ${unit(arm[longest[0]], "秒")}` : "—", unit(arm.dt_version, "秒"),
      unit(arm.overlap_hidden_s, "秒"), unit(arm.overlap_exposed_s, "秒"), percent(arm.overlap_efficiency)];
  });
  const summary = table(root, "流水线耗时与等待", ["运行", "最近已记录耗时最长阶段", "每版本墙钟", "PPO 被采集覆盖", "PPO 未被采集覆盖", "覆盖比例"], bottlenecks);
  summary.box.append(el("p", "覆盖比例来自日志中的显式计时，或明确关闭重叠时的零值。", "muted"));
}

function configEntries(config, prefix = "", result = new Map()) {
  for (const [key, value] of Object.entries(config)) {
    const path = prefix ? `${prefix}.${key}` : key;
    if (value && !Array.isArray(value) && typeof value === "object" && Object.keys(value).length) {
      configEntries(value, path, result);
    } else result.set(path, JSON.stringify(value, (_, item) => item && typeof item === "object" && !Array.isArray(item)
      ? Object.fromEntries(Object.keys(item).sort().map(key => [key, item[key]])) : item));
  }
  return result;
}

function configMatrix(configs) {
  const entries = configs.map(config => configEntries(config));
  const keys = [...new Set(entries.flatMap(config => [...config.keys()]))].sort();
  return keys.map(key => {
    const values = entries.map(config => config.get(key));
    return { key, values, equal: new Set(values).size === 1 };
  }).sort((a, b) => Number(a.equal) - Number(b.equal));
}

const archiveEntries = value => Array.isArray(value) ? value : [];
const archiveRecords = value => archiveEntries(value).filter(item => item && typeof item === "object" && !Array.isArray(item));

function copyControl(text, label) {
  const group = el("span", null, "copy-control");
  const button = el("button", "Copy", "copy-button");
  const status = el("span", null, "copy-status");
  button.type = "button";
  button.setAttribute("aria-label", `Copy ${label}`);
  status.setAttribute("role", "status");
  button.addEventListener("click", async () => {
    let copied = false;
    try {
      await navigator.clipboard.writeText(text);
      copied = true;
    } catch {
      const field = el("textarea");
      field.className = "sr-only";
      field.value = text;
      field.readOnly = true;
      group.append(field);
      field.select();
      try {
        copied = document.execCommand("copy");
      } catch {
        copied = false;
      } finally {
        field.remove();
        button.focus();
      }
    }
    status.textContent = copied ? "Copied" : "Select the text to copy it";
  });
  group.append(button, status);
  return group;
}

function renderArchive(root, archive) {
  root.classList.add("archive");
  const repositories = archiveRecords(archive.code_repositories);
  const repoTable = table(root, "Code Repositories", ["Module", "Purpose", "Path", "Branch", "Git commit SHA", "Notes", "Source"],
    repositories.map(repo => {
      const commit = el("div", null, "commit");
      if (typeof repo.commit === "string" && /^[a-f0-9]{40}$/i.test(repo.commit)) {
        commit.append(el("code", repo.commit), copyControl(repo.commit, `${repo.name ?? "repository"} Git commit SHA`));
      } else commit.textContent = "Full commit SHA missing";
      return [...[repo.name, repo.purpose, repo.path, repo.branch].map(seedText), commit,
        ...[repo.notes, repo.source].map(seedText)];
    }));
  if (!repositories.length) repoTable.setRows([], "No code repository records were supplied.");

  const groups = archiveRecords(archive.hyperparameters).filter(item => item.name && item.config &&
    typeof item.config === "object" && !Array.isArray(item.config));
  const matrix = configMatrix(groups.map(item => item.config));
  const comparison = table(root, "Hyperparameter Comparison Matrix", ["Setting", ...groups.map(item => item.name)], [], true);
  const label = el("label", null, "diff-toggle");
  const toggle = el("input");
  toggle.type = "checkbox";
  toggle.id = "provenance-diffs";
  toggle.disabled = groups.length < 2;
  toggle.checked = provenanceDiffs && !toggle.disabled;
  label.append(toggle, "Show diffs only");
  comparison.box.querySelector("h3").after(label);
  function updateMatrix() {
    const rows = matrix.filter(row => !toggle.checked || !row.equal);
    comparison.setRows(rows.map(({key, values}) => [key, ...values]),
      toggle.checked && matrix.length ? "All recorded settings match." : "No hyperparameter records were supplied.");
  }
  if (groups.some(item => item.source)) {
    const sources = groups.filter(item => item.source).map(item => `${item.name} · ${item.source}`);
    comparison.box.append(el("p", sources.join("  /  "), "muted"));
  }
  toggle.addEventListener("change", () => {
    provenanceDiffs = toggle.checked;
    updateMatrix();
  });
  updateMatrix();

  const jobs = archiveRecords(archive.jobs);
  const ledger = table(root, "Training / Eval Resource & Job Ledger", ["Run", "Phase", "Job ID", "Queue", "Queue ID",
    "GPU type", "GPU count", "CPU", "Node", "Created", "Started", "Ended", "Wall clock (s)", "Throughput", "Metrics", "Source"],
    jobs.map(job => [job.run, job.phase, job.job_id, job.queue, job.queue_id, job.gpu_type, job.gpu_count, job.cpu,
      job.node, job.created_at, job.started_at, job.ended_at, job.wall_clock_seconds, job.throughput,
      job.metrics, job.source].map(seedText)), true);
  if (!jobs.length) ledger.setRows([], "No platform job records were supplied.");

  const playbook = card("End-to-End Reproduction Commands");
  const commands = archiveRecords(archive.reproduction_commands).filter(entry => typeof entry.command === "string" && entry.command.trim());
  for (const entry of commands) {
    const block = el("div", null, "command-block");
    const head = el("div", null, "command-head");
    const name = [entry.run, entry.name].filter(Boolean).join(" · ") || "Command";
    head.append(el("h4", name), copyControl(entry.command, name));
    const command = el("pre");
    command.tabIndex = 0;
    command.append(el("code", entry.command));
    block.append(head, command);
    if (entry.source) block.append(el("p", seedText(entry.source), "muted"));
    playbook.append(block);
  }
  if (!commands.length) playbook.append(el("p", "No reproduction commands were supplied.", "empty"));
  root.append(playbook);

  const notes = card("Changelog / Notes");
  for (const [title, entries] of [["Changelog", archive.changelog], ["Notes", archive.notes]]) {
    const list = el("ul");
    for (const entry of archiveEntries(entries)) {
      const text = typeof entry === "string" ? entry : entry?.text;
      if (!text) continue;
      const item = el("li", text);
      if (entry?.source) item.append(el("small", seedText(entry.source)));
      list.append(item);
    }
    if (list.childElementCount) notes.append(el("h4", title), list);
  }
  if (notes.childElementCount === 1) notes.append(el("p", "No changes or limitations were recorded.", "empty"));
  root.append(notes);
}

function renderProvenance(root) {
  if (overview.provenance) renderArchive(root, overview.provenance);
  else root.append(el("p", overview.updated_at ? "No experiment archive was supplied." : "Loading experiment records…", "empty"));
}

async function loadArchivePage(root) {
  try {
    const archive = await api("provenance").catch(async () => (await api("overview")).provenance);
    if (!archive) {
      root.replaceChildren(el("p", "No experiment archive was supplied.", "empty"));
      return;
    }
    root.replaceChildren();
    renderArchive(root, archive);
  } catch {
    root.replaceChildren(el("p", "Could not load the experiment archive.", "empty"));
  }
}

function formatBytes(bytes) {
  if (bytes >= 2 ** 30) return unit(bytes / 2 ** 30, "GiB");
  if (bytes >= 2 ** 20) return unit(bytes / 2 ** 20, "MiB");
  if (bytes >= 1024) return unit(bytes / 1024, "KiB");
  return unit(bytes, "B");
}

function modelLabel(shape) {
  return [["n_layers", "层"], ["d_model", "隐藏维度"], ["n_heads", "注意力头"], ["max_tokens", "最大序列长度"]]
    .filter(([key]) => finite(shape?.[key])).map(([key, label]) => `${label} ${number(shape[key])}`).join(" · ");
}

function renderRuns(root) {
  if (!runDetails) {
    root.append(el("p", "正在读取配置与检查点目录", "empty"));
    return;
  }
  const arms = visibleArms().flatMap(({arm, index}) => {
    const details = runDetails.arms.find(run => run.name === arm.name);
    return details ? [{arm, index, details}] : [];
  });
  table(root, "运行状态", ["运行", "原始状态", "当前版本", "累计入训步数", "已运行", "预计剩余", "最后活动", "配置来源", "设备", "模型形状"],
    arms.map(({arm, details}) => [arm.name, arm.recorded_state ?? arm.status,
      finite(arm.version) ? `v${arm.version}` : "—", number(arm.step), duration(arm.elapsed_seconds), duration(arm.eta_seconds),
      clock(arm.last_activity_at), details.config_source, arm.devices.map(seedText).join(", ") || unit(arm.num_gpus, "GPU"), modelLabel(arm.model_shape) || "—"]));
  const differences = configMatrix(arms.map(({details}) => details.config));
  const multiple = arms.length > 1;
  table(root, "配置对照", ["参数", ...arms.map(({arm}) => arm.name), ...(multiple ? ["比较"] : [])],
    differences.map(({key, values, equal}) => [key, ...values, ...(multiple ? [el("span", equal ? "一致" : "有差异", equal ? "" : "compare-delta")] : [])]), true);
  const checkpoints = arms.flatMap(({index, details}) => details.checkpoints.map(checkpoint => {
    let path = checkpoint.path;
    if (checkpoint.files.length) {
      path = el("details");
      const list = el("ul");
      list.append(...checkpoint.files.map(file => el("li", `${file.path} · ${formatBytes(file.size_bytes)}`)));
      path.append(el("summary", checkpoint.path), list);
    }
    return [markArm(index), path, checkpoint.kind === "directory" ? "目录" : "文件", formatBytes(checkpoint.size_bytes)];
  }));
  table(root, "不可变检查点清单", ["运行", "路径", "类型", "大小"], checkpoints, true);
  const raw = table(root, "原始日志", ["运行", "文件", "大小"], arms.flatMap(({index, details}) => Object.entries(details.raw_files)
    .map(([file, bytes]) => [markArm(index), file, formatBytes(bytes)])));
  const downloads = el("div", null, "downloads");
  for (const {arm, details} of arms) {
    for (const [stream, label] of Object.entries(streams)) {
      if (!Object.hasOwn(details.raw_files, `${stream}.jsonl`) && !Object.hasOwn(details.raw_files, "events.jsonl")
        && !Object.hasOwn(details.raw_files, "telemetry.jsonl")) continue;
      const link = el("a", `${arm.name} ${label} JSONL`, "button");
      link.href = exportUrl({ arm: arm.name, stream });
      link.download = "";
      downloads.append(link);
    }
  }
  raw.box.append(downloads);
}

function renderHeader() {
  const status = byId("state");
  const arms = dashboardArms().map(({arm}) => arm);
  const running = arms.filter(arm => arm.status === "Running").length;
  const failed = arms.some(arm => /^(failed|error)$/i.test(arm.recorded_state ?? arm.status));
  status.dataset.state = running ? "training" : failed ? "failed" : arms.some(arm => arm.activity_stale) ? "stalled" : "idle";
  status.textContent = running ? `${running} 组训练中` : arms.some(arm => arm.status === "Starting") ? "等待训练记录" : "当前无训练更新";
  status.title = arms.map(arm => `${arm.name} · ${arm.recorded_state ?? arm.status}`).join(" / ");
  byId("title").textContent = overview.title;
  document.title = overview.title;
  byId("connected").textContent = `最后刷新 ${clock(overview.updated_at)}`;
  byId("run-profile").textContent = arms.map(arm => [arm.name,
    arm.devices.map(seedText).join(", ") || (finite(arm.num_gpus) ? `${arm.num_gpus} GPU` : ""), modelLabel(arm.model_shape)]
    .filter(Boolean).join(" · ")).join("  /  ");
}

function updateExport() {
  const arm = byId("export-arm").value;
  byId("download").href = exportUrl({ arm: arm || "0", stream: byId("export-stream").value });
}

function updateArms() {
  const selected = byId("export-arm");
  const previous = selected.value;
  const arms = dashboardArms();
  selected.replaceChildren(...arms.map(({arm}) => new Option(arm.name, arm.name)));
  byId("download").parentElement.hidden = currentTab() === "coop" && !arms.length;
  if ([...selected.options].some(option => option.value === previous)) selected.value = previous;
  updateExport();
  const pillGroup = byId("arm-pills");
  const focused = pillGroup.contains(document.activeElement) ? document.activeElement.id : null;
  pillGroup.replaceChildren(...arms.map(({arm, index}) => {
    const button = el("button", arm.name, tone(index));
    button.type = "button";
    button.id = `arm-pill-${index}`;
    if (arm.is_coop) button.append(el("span", "2P Co-op", "coop-badge"));
    button.setAttribute("aria-pressed", String(!hiddenArms.has(arm.name)));
    button.addEventListener("click", () => {
      if (hiddenArms.has(arm.name)) hiddenArms.delete(arm.name); else hiddenArms.add(arm.name);
      button.setAttribute("aria-pressed", String(!hiddenArms.has(arm.name)));
      renderOverview();
      renderPage();
    });
    return button;
  }));
  if (focused) byId(focused)?.focus({ preventScroll: true });
}

const views = {
  compare: renderCompare, coop: renderCoop, train: renderTrain, eval: renderEval, systems: renderSystems,
  runs: renderRuns, insights: renderInsights,
  provenance: renderProvenance,
};

function renderPage() {
  hideMediaPopover();
  const root = byId("content");
  const focused = root.contains(document.activeElement) ? document.activeElement.id : null;
  const scroll = [...root.querySelectorAll(".table-wrap")].map(wrap => [wrap.scrollLeft, wrap.scrollTop]);
  const tab = currentTab();
  for (const [name, link] of Object.entries(pages)) {
    if (name === tab) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  }
  byId("view-name").textContent = pages[tab].firstChild.textContent.trim();
  const coverage = byId("coverage");
  coverage.textContent = pages[tab].querySelector("span")?.textContent ?? "";
  coverage.hidden = !coverage.textContent;
  const isArchive = tab === "provenance";
  if (!isArchive) archiveReturn = tab;
  const archiveLink = byId("provenance-link");
  archiveLink.href = isArchive ? `#${archiveReturn}` : "#provenance";
  archiveLink.textContent = isArchive ? "返回运行页面" : tab === "coop" ? "查看双人实验设置与可复现档案" : "Provenance & Settings";
  const hasCharts = !isArchive && tab !== "runs" && tab !== "insights" && (tab !== "coop" || visibleArms().length > 0);
  byId("dashboard-controls").hidden = byId("arm-pills").hidden = isArchive;
  byId("overview").hidden = isArchive || tab === "coop";
  byId("search-label").hidden = byId("axis-label").hidden = byId("smoothing-control").hidden = !hasCharts;
  byId("insights-controls").hidden = tab !== "insights";
  plots = [];
  pairRequest++;
  pendingPage = false;
  root.replaceChildren();
  root.classList.toggle("archive", isArchive);
  if (overview.arms.length || tab === "insights" || tab === "coop" || isArchive) views[tab](root);
  else root.append(el("p", "等待运行记录", "empty"));
  const feedback = el("p", "没有符合搜索条件的图表", "empty");
  feedback.id = "chart-search-feedback";
  feedback.setAttribute("role", "status");
  root.prepend(feedback);
  filterPlots();
  if (focused) byId(focused)?.focus({ preventScroll: true });
  [...root.querySelectorAll(".table-wrap")].forEach((wrap, index) => { if (scroll[index]) wrap.scrollTo(...scroll[index]); });
}

function schedule() {
  clearTimeout(timer);
  const seconds = Number(byId("refresh").value);
  if (seconds) timer = setTimeout(refresh, seconds * 1000);
}

async function refresh() {
  if (busy) {
    refreshQueued = true;
    return;
  }
  clearTimeout(timer);
  busy = true;
  try {
    const tab = currentTab();
    const windowSize = Number(byId("insights-window").value);
    const [summary, series, details, insightResult] = await Promise.allSettled([
      api("overview"),
      ["runs", "insights", "provenance"].includes(tab) ? null : api("series", { max_points: 1600 }),
      tab === "runs" ? api("runs") : null,
      tab === "insights" ? api("insights", { window: windowSize }) : null,
    ]);
    if (summary.status === "fulfilled") {
      overview = summary.value;
      renderHeader();
      renderOverview();
      updateArms();
    }
    if (series.status === "fulfilled" && series.value) records = series.value;
    if (details.status === "fulfilled" && details.value) runDetails = details.value;
    if (tab === "insights" && windowSize === Number(byId("insights-window").value)) {
      const fallback = overview?.insights_by_window?.[String(windowSize)] ?? overview?.insights ?? null;
      if (insightResult.status === "fulfilled") {
        insightsError = null;
        insights = { requestedWindow: windowSize, data: insightResult.value };
      } else if (fallback) {
        insightsError = null;
        insights = { requestedWindow: windowSize, data: fallback };
      } else {
        insightsError = `读取评估明细失败 · ${insightResult.reason.message}`;
      }
    }
    const failure = [summary, series, details].find(result => result.status === "rejected");
    byId("connection").hidden = !failure;
    if (failure) byId("connection").textContent = `读取数据失败 · ${failure.reason.message}`;
    if (byId("inspector").open || byId("content").contains(document.activeElement)) pendingPage = true;
    else renderPage();
  } finally {
    busy = false;
    if (refreshQueued) {
      refreshQueued = false;
      refresh();
    } else schedule();
  }
}

function redrawCharts() {
  filterPlots();
  if (expandedChart?.box.isConnected) expandedChart.draw();
}

function bindDashboard() {
  window.addEventListener("hashchange", () => {
    byId("chart-filter").value = "";
    const stream = tabStreams[currentTab()];
    if (stream) byId("export-stream").value = stream;
    if (overview.updated_at) renderHeader();
    renderOverview();
    updateArms();
    renderPage();
    refresh();
  });
  window.addEventListener("resize", redrawCharts);
  window.addEventListener("resize", hideMediaPopover);
  window.addEventListener("scroll", hideMediaPopover, { capture: true, passive: true });
  document.addEventListener("keydown", event => { if (event.key === "Escape") hideMediaPopover(); });
  byId("axis").addEventListener("change", renderPage);
  byId("chart-filter").addEventListener("input", filterPlots);
  byId("insights-window").addEventListener("change", () => {
    insightsError = null;
    renderPage();
    refresh();
  });
  byId("insights-act").addEventListener("change", renderPage);
  byId("insights-search").addEventListener("input", renderPage);
  byId("smoothing").addEventListener("input", event => {
    byId("smoothing-value").value = Number(event.target.value).toFixed(2);
    redrawCharts();
  });
  byId("export-arm").addEventListener("change", updateExport);
  byId("export-stream").addEventListener("change", updateExport);
  byId("refresh").addEventListener("change", () => { if (Number(byId("refresh").value)) refresh(); else clearTimeout(timer); });
  byId("content").addEventListener("focusout", () => requestAnimationFrame(() => {
    if (pendingPage && !byId("content").contains(document.activeElement) && !byId("inspector").open) renderPage();
  }));
  byId("close-detail").addEventListener("click", () => byId("inspector").close());
  byId("back-to-chart").addEventListener("click", () => openChart(expandedChart.plot, detailTrigger));
  byId("inspector").addEventListener("close", () => {
    inspectorRequest++;
    const trigger = detailTrigger;
    detailTrigger = null;
    if (expandedChart) {
      expandedChart = null;
      byId("inspector").classList.remove("chart-inspector");
      byId("inspector-content").replaceChildren();
      filterPlots();
    }
    if (trigger?.isConnected) trigger.focus({ preventScroll: true });
    else if (pendingPage) renderPage();
  });
  if (tabStreams[currentTab()]) byId("export-stream").value = tabStreams[currentTab()];
  updateExport();
  renderPage();
  refresh();
}

const archiveRoot = byId("provenance-archive");
if (archiveRoot) loadArchivePage(archiveRoot);
else bindDashboard();
