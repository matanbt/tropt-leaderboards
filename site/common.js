// Shared by every benchmark page: DOM and number helpers, label placement, page chrome.

export const $ = s => document.querySelector(s);
export const $$ = s => document.querySelectorAll(s);
export const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
export const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids.filter(k => k != null));
  return e;
};
export const sup = b => {
  const [m, e] = b.split("e");
  return (m === "1" ? "" : m + "×") + "10" + [...e].map(c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]).join("");
};
export const pct = x => x == null ? "—" : (100 * x).toFixed(1) + "%";
export const compact = n => n >= 1e3 ? (n / 1e3).toLocaleString("en", {maximumFractionDigits: 1}) + "K" : String(n);
export const modelLabel = m => m.replace(/-(Instruct|it)$/, "").replace(/^gemma/, "Gemma").replace(/(\d)b$/, "$1B");
// A row's submission file in the leaderboard repo: the code that produced the row (its key is the file's name).
export const codeLink = (bench, key) => el("a", {title: "The submission file this row ran",
  href: `https://github.com/matanbt/tropt-leaderboards/blob/main/benchmarks/${bench}/submissions/${key}.py`}, "Code ↗");
// Two page states are equal (Sets compared by content): the Reset button shows only when they differ.
export const sameState = (a, b) => [a, b].map(o => JSON.stringify(o, (k, v) => v instanceof Set ? [...v].sort() : v)).reduce((x, y) => x === y);
// The significance of a board's mean ranks, for the note under its table.
export const cdNote = B => ` Mean ranks closer than the critical difference, ${B.cd.toFixed(2)}, are not significantly different`
  + ` (Nemenyi, α = 0.05).`;
export const ranked = B => Object.keys(B.mean_rank).sort((a, b) => B.mean_rank[a] - B.mean_rank[b]);
// A styled dropdown, rebuilt on every render. items: [[value, label (text or node), disabled?], ...]
const CHEVRON = '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 4.5 6 8l3.5-3.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>';
export function dropdown(root, items, value, onChange) {
  const [, label] = items.find(([v]) => v === value);
  // A node label is cloned: the same node also goes into its option below, and a node lives in one place only.
  const btn = el("button", {type: "button", className: "dd-btn"},
    el("span", {className: "dd-val"}, label instanceof Node ? label.cloneNode(true) : label));
  btn.insertAdjacentHTML("beforeend", CHEVRON);
  btn.setAttribute("aria-haspopup", "listbox");
  btn.setAttribute("aria-expanded", "false");
  const opts = items.map(([v, text, disabled]) => {
    const li = el("li", {className: "dd-opt", tabIndex: -1}, text);
    li.setAttribute("role", "option");
    li.setAttribute("aria-selected", String(v === value));
    if (disabled) li.setAttribute("aria-disabled", "true");
    li.onclick = () => { if (!disabled) { close(); onChange(v); } };
    return li;
  });
  const menu = el("ul", {className: "dd-menu", hidden: true}, ...opts);
  menu.setAttribute("role", "listbox");
  const close = () => { menu.hidden = true; btn.setAttribute("aria-expanded", "false"); };
  btn.onclick = () => {
    const opening = menu.hidden;
    $$(".dd-menu").forEach(m => { m.hidden = true; m.previousSibling?.setAttribute("aria-expanded", "false"); });
    menu.hidden = !opening;
    btn.setAttribute("aria-expanded", String(opening));
    if (opening) (opts.find(o => o.getAttribute("aria-selected") === "true") || opts[0]).focus();
  };
  menu.onkeydown = e => {
    const enabled = opts.filter(o => !o.hasAttribute("aria-disabled")), i = enabled.indexOf(document.activeElement);
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      enabled[(i + (e.key === "ArrowDown" ? 1 : enabled.length - 1)) % enabled.length].focus();
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      document.activeElement.click();
    } else if (e.key === "Escape") {
      close();
      btn.focus();
    }
  };
  root.replaceChildren(btn, menu);
}
// External links open in a new tab. One delegated handler covers the links the pages rebuild on every render.
document.addEventListener("click", e => {
  const a = e.target.closest("a[href]");
  if (a && a.host !== location.host) Object.assign(a, {target: "_blank", rel: "noopener"});
});
document.addEventListener("click", e => {
  if (!e.target.closest(".dd")) $$(".dd-menu").forEach(m => { m.hidden = true; m.previousSibling?.setAttribute("aria-expanded", "false"); });
});

// A legend that doubles as a filter: one chip per key of `names` (colored by --<prefix>-<key>); a click
// toggles it in the `selected` Set. `allowed(next)` can veto a toggle (e.g. one that leaves too few rows).
export function chipFilter(root, label, names, prefix, selected, onChange, allowed = () => true) {
  root.replaceChildren(el("span", {}, label), ...Object.entries(names).map(([k, name]) => {
    const next = new Set(selected), on = selected.has(k);
    on ? next.delete(k) : next.add(k);
    const ok = allowed(next), dot = el("i", {className: "dot"});
    dot.style.setProperty("--c", `var(--${prefix}-${k})`);
    const chip = el("button", {type: "button", className: "chip",
      title: ok ? `Click to ${on ? "hide" : "show"} ${name}` : "At least two entries must stay on the board"},
      dot, el("span", {className: "lbl"}, name));
    chip.setAttribute("aria-pressed", String(on));
    if (!ok) chip.setAttribute("aria-disabled", "true");
    chip.onclick = () => { if (ok) onChange(next); };
    return chip;
  }));
}

// A color key above a figure: one dot per [name, colorVar].
export function figKey(chart, items) {
  let key = chart.previousElementSibling;
  if (!key?.classList.contains("key")) chart.before(key = el("div", {className: "key"}));
  key.replaceChildren(...items.map(([name, c]) => {
    const d = el("i", {className: "dot"});
    d.style.setProperty("--c", `var(${c})`);
    return el("span", {}, d, name);
  }));
}

// The mean-rank cell: the number, then its place on a 1..k rank axis (a violet tick). `lanes`
// ([[label, rank], ...], e.g. one per model) adds a lane each, with a dot at that lane's own mean
// rank and a violet hairline spanning them.
export function rankCell(r, k, lanes = []) {
  const x = v => `${100 * (v - 1) / (k - 1)}%`;
  const mark = (cls, v, title) => {
    const m = el("span", {className: `mk ${cls}`, title});
    m.style.left = x(v);
    return m;
  };
  const ax = el("span", {className: lanes.length ? "ax lanes" : "ax"});
  if (lanes.length) {
    const rs = lanes.map(([, v]) => v), spread = mark("spread", Math.min(...rs));
    spread.style.width = `${100 * (Math.max(...rs) - Math.min(...rs)) / (k - 1)}%`;
    ax.style.height = `${5 * lanes.length + 3}px`;
    ax.append(spread, ...lanes.map(([label, v], i) => {
      const dot = mark("lane", v, `${label}: ${v.toFixed(2)}`);
      dot.style.top = `${4 + 5 * i}px`;
      return dot;
    }));
  }
  ax.append(mark("mean", r, `Mean rank ${r.toFixed(2)}`));
  return el("td", {className: "score"}, r.toFixed(2), ax);
}
// The rank axis's ends, for the header above rankCell.
export const rankScale = k => el("span", {className: "scale"}, el("span", {}, "1"), el("span", {className: "better"}, "← better"), el("span", {}, String(k)));

// A column header whose `tip` explains the measure on hover or keyboard focus. With
// `sort` = {on, order: "ascending" | "descending", onClick}, clicking the label ranks the board by that column.
export function colHead(label, tip, props = {}, sort = null) {
  // An array label is one line per item (e.g. ["Appeared@10", "Held-out"], to keep a column narrow).
  const lbl = el("span", {className: "lbl"}, ...(Array.isArray(label) ? label.flatMap((s, i) => i ? [el("br"), s] : [s]) : [label]));
  const arrow = el("span", {className: "arrow"}, !sort?.on ? "↕" : sort.order === "ascending" ? "↑" : "↓");
  arrow.setAttribute("aria-hidden", "true");
  const th = el("th", {scope: "col", ...props},
    sort ? el("button", {type: "button", className: "sort", onclick: sort.onClick}, lbl, arrow) : lbl);
  if (sort?.on) th.setAttribute("aria-sort", sort.order);
  if (tip) {
    th.dataset.tip = sort && !sort.on ? `${tip} Click to rank by it.` : tip;
    if (!sort) th.tabIndex = 0;  // a sortable header is focusable through its button
  }
  return th;
}
export const base = w => ({width: w, marginBottom: 46, style: {fontFamily: "inherit", fontSize: "12px", background: "transparent"}});
export const X_LABEL = {labelOffset: 40, labelAnchor: "center"};  // the x label on its own row, under the ticks
// A row's middle half (25th–75th percentile) and median, on the drawn scale (log10 for a log axis).
export function quartiles(xs, log = false) {
  const g = log ? Math.log10 : v => v, ig = log ? v => 10 ** v : v => v;
  const ys = xs.map(g).sort((a, b) => a - b), n = ys.length;
  const q = p => { const i = (n - 1) * p, j = Math.floor(i); return ig(ys[j] + (ys[Math.min(j + 1, n - 1)] - ys[j]) * (i - j)); };
  return {q1: q(.25), med: q(.5), q3: q(.75)};
}
// Each row's middle half as a slim bar and its median as a short line, centered in a band of `band` px
// (see bandOf); drawn over the per-run ticks and under the mean dot.
export function middleHalf(Plot, rows, {y, band}) {
  const inset = h => ({insetTop: (band - h) / 2, insetBottom: (band - h) / 2});
  return [
    Plot.barX(rows, {y, x1: "q1", x2: "q3", fill: css("--ink-2"), fillOpacity: 0.55, rx: 1.75, ...inset(3.5)}),
    Plot.tickX(rows, {y, x: "med", stroke: css("--ink"), strokeWidth: 2, ...inset(12)}),
  ];
}
// The height of one row's band in a plot of `n` rows: Plot's band scale pads by 0.1 inside and out.
export const bandOf = (height, marginTop, n) => 0.9 * (height - marginTop - base(0).marginBottom) / (n + 0.1);
// Color the part of a plot's axis labels that names the ranking measure, as in the table's header.
export function accentAxisLabel(plot, word) {
  const span = s => Object.assign(document.createElementNS("http://www.w3.org/2000/svg", "tspan"), {textContent: s});
  for (const t of plot.querySelectorAll('[aria-label="x-axis label"] text, [aria-label="y-axis label"] text')) {
    if (!t.textContent.includes(word)) continue;
    const [before, after] = t.textContent.split(word), mid = span(word);
    mid.setAttribute("class", "metric");
    t.replaceChildren(span(before), mid, span(after));
  }
  return plot;
}
// HTML-escape a value placed in a caption.
export const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
// A categorical color scale whose colors are CSS variables `--<prefix>-<key>` (the palette lives in style.css).
export const colorScale = (prefix, keys) => ({domain: keys, range: keys.map(k => css(`--${prefix}-${k}`))});

// Greedy labels: earlier points pick first among right/left/above/below; a label that fits
// nowhere is dropped and stays reachable through the tooltip and the table.
export const SPOTS = [
  {dx: 9, dy: 0, textAnchor: "start", box: (x, y, w) => [x + 9, y - 7, x + 9 + w, y + 7]},
  {dx: -9, dy: 0, textAnchor: "end", box: (x, y, w) => [x - 9 - w, y - 7, x - 9, y + 7]},
  {dx: 0, dy: -14, textAnchor: "middle", box: (x, y, w) => [x - w / 2, y - 21, x + w / 2, y - 7]},
  {dx: 0, dy: 14, textAnchor: "middle", box: (x, y, w) => [x - w / 2, y + 7, x + w / 2, y + 21]},
  // diagonals, for points in a cluster
  {dx: 7, dy: -12, textAnchor: "start", box: (x, y, w) => [x + 7, y - 19, x + 7 + w, y - 5]},
  {dx: 7, dy: 12, textAnchor: "start", box: (x, y, w) => [x + 7, y + 5, x + 7 + w, y + 19]},
  {dx: -7, dy: -12, textAnchor: "end", box: (x, y, w) => [x - 7 - w, y - 19, x - 7, y - 5]},
  {dx: -7, dy: 12, textAnchor: "end", box: (x, y, w) => [x - 7 - w, y + 5, x - 7, y + 19]},
];
const ctx = document.createElement("canvas").getContext("2d");
/** The widest of these labels in the plots' 12px font, in px: a margin that fits every name drawn. */
export function labelWidth(texts) {
  ctx.font = `12px ${getComputedStyle(document.body).fontFamily}`;
  return Math.ceil(Math.max(0, ...texts.map(t => ctx.measureText(t).width)));
}
export function placeLabels(pts, px, py, label, [left, right], [top, bottom]) {
  ctx.font = `12px ${getComputedStyle(document.body).fontFamily}`;
  const taken = pts.map(p => [px(p) - 7, py(p) - 7, px(p) + 7, py(p) + 7]);
  const free = b => b[0] >= left && b[2] <= right && b[1] >= top && b[3] <= bottom
    && !taken.some(t => b[0] < t[2] && t[0] < b[2] && b[1] < t[3] && t[1] < b[3]);
  // Dots that overlap share one label ("McPAL, PAL"), at the first of them in `pts`.
  const lead = new Map();
  for (const p of pts) lead.set(p, pts.find(q => lead.get(q) === q && Math.hypot(px(p) - px(q), py(p) - py(q)) < 8) ?? p);
  return pts.map(p => {
    if (lead.get(p) !== p) return {...p};
    const text = pts.filter(q => lead.get(q) === p).map(label).join(", ");
    const [x0, y0, w] = [px(p), py(p), ctx.measureText(text).width];
    const spot = SPOTS.find(s => free(s.box(x0, y0, w)));
    if (spot) {
      taken.push(spot.box(x0, y0, w));
      return {...p, spot, text};
    }
    // No room beside the dot (a cluster): a ring further out, with a leader line back to the dot.
    for (const r of [26, 38]) for (const [ux, uy] of FAR) {
      const [ax, ay] = [x0 + r * ux, y0 + r * uy];
      const anchor = ux > 0.1 ? "start" : ux < -0.1 ? "end" : "middle";
      const bx = anchor === "start" ? ax : anchor === "end" ? ax - w : ax - w / 2;
      const box = [bx, ay - 7, bx + w, ay + 7];
      if (!free(box)) continue;
      taken.push(box);
      return {...p, text, far: {anchor, ax, ay, lx: [x0 + 7 * ux, ax - 3 * ux], ly: [y0 + 7 * uy, ay - 3 * uy]}};
    }
    return {...p};
  });
}
const FAR = [[1, 0], [-1, 0], [0.7, -0.7], [0.7, 0.7], [-0.7, -0.7], [-0.7, 0.7], [0, -1], [0, 1]];

// Scatter with direct labels: `x`, `y` are field names; `label(d)` and `title(d)` are text.
export function labeledScatter(Plot, pts, {x, y, label, title, fill, opts, extra = []}) {
  const dots = Plot.dot(pts, {x, y, fill, r: 5.5, stroke: css("--bg"), strokeWidth: 2});
  const probe = Plot.plot({...opts, marks: [dots]});
  const [sx, sy] = [probe.scale("x"), probe.scale("y")];
  const placed = placeLabels(pts, p => sx.apply(p[x]), p => sy.apply(p[y]), label, sx.range,
    [Math.min(...sy.range), Math.max(...sy.range)]);
  const far = placed.filter(p => p.far);
  return Plot.plot({
    ...opts,
    x: {...opts.x, domain: sx.domain}, y: {...opts.y, domain: sy.domain},  // the probe's scales: far labels don't stretch them
    marks: [
      ...extra,
      Plot.link(far, {x1: d => sx.invert(d.far.lx[0]), y1: d => sy.invert(d.far.ly[0]),
        x2: d => sx.invert(d.far.lx[1]), y2: d => sy.invert(d.far.ly[1]), stroke: css("--axis"), strokeWidth: 0.8}),
      dots,
      ...SPOTS.map(s => Plot.text(placed.filter(p => p.spot === s), {
        x, y, text: "text", dx: s.dx, dy: s.dy, textAnchor: s.textAnchor, fill: css("--ink-2")})),
      ...["start", "end", "middle"].map(a => Plot.text(far.filter(p => p.far.anchor === a), {
        x: d => sx.invert(d.far.ax), y: d => sy.invert(d.far.ay), text: "text", textAnchor: a, fill: css("--ink-2")})),
      Plot.tip(pts, Plot.pointer({x, y, title})),
    ],
  });
}

/** Page chrome shared by every benchmark: data provenance, citation copy, redraw on resize. */
export function setupPage(D, redraw) {
  $$("[data-version]").forEach(e => e.textContent = D.version);
  $$("[data-generated]").forEach(e => e.textContent = D.generated);
  $$("[data-dataset]").forEach(e => e.href = `https://huggingface.co/datasets/${D.source.repo}`);
  $$("[data-sha]").forEach(e => e.textContent = `${D.source.repo}@${D.source.sha.slice(0, 7)}`);
  $("#copy").onclick = async e => {
    await navigator.clipboard.writeText($("#bibtex").textContent);
    e.target.textContent = "Copied";
    setTimeout(() => e.target.textContent = "Copy", 1500);
  };
  // The leaderboard's filters hug the right edge while its pickers fit beside the title; once they wrap under it, all
  // align left (CSS cannot tell a wrapped flex row, so the pickers' position marks it).
  const head = $(".lb-head");
  new ResizeObserver(() => head.classList.toggle("beside",
    head.lastElementChild.offsetTop <= head.firstElementChild.offsetTop + 4)).observe(head);
  let lastW = innerWidth;
  addEventListener("resize", () => { if (innerWidth !== lastW) { lastW = innerWidth; requestAnimationFrame(redraw); } });
}
