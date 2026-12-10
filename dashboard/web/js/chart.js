// Small SVG line chart: nice ticks, live head, hover readout, evaluation markers.
import { h, dec } from './common.js';

const NS = 'http://www.w3.org/2000/svg';
const s = (tag, attrs = {}) => {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
};

export const PALETTE = ['var(--amber)', 'var(--sky)', 'var(--violet)', '#9fe870', '#ff9f6b'];
const MARGIN = { l: 58, r: 28, t: 18, b: 38 };
const MAX_DRAWN_POINTS = 1500;

export function niceTicks(min, max, count = 5) {
  const span = max - min || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-6; v += step) out.push(+v.toPrecision(12));
  return out;
}

export class LineChart {
  /**
   * @param {HTMLElement} host
   * @param {object} opts  yDomain: [min,max] | 'auto0' (0..max) | 'unit' (zoomed within 0..1)
   *                       yFormat/xFormat: tick formatters, head: draw the live head on the first series
   */
  constructor(host, opts = {}) {
    this.host = host;
    this.opts = { yDomain: 'auto0', yFormat: (v) => String(v).replace('.', ','), xFormat: (v) => dec(Math.round(v)), head: true, ...opts };
    this.series = new Map(); // key -> {label,color,minor,points:[{x,y}]}
    this.markers = [];
    this.xMax = null;
    this.size = { w: 600, h: 300 };
    this.svg = s('svg', { role: 'img', 'aria-label': opts.label || 'chart' });
    this.grid = s('g', { class: 'grid' });
    this.paths = s('g');
    this.markerLayer = s('g');
    this.headDot = s('circle', { r: 5, class: 'head' });
    this.headCore = s('circle', { r: 5 });
    this.cursor = s('line', { class: 'cursor', visibility: 'hidden' });
    this.svg.append(this.grid, this.paths, this.markerLayer, this.cursor, this.headDot, this.headCore);
    this.tooltip = h('div', { class: 'tooltip', role: 'presentation' });
    host.replaceChildren(this.svg, this.tooltip);
    new ResizeObserver(() => this.#resize()).observe(host);
    this.svg.addEventListener('pointermove', (e) => this.#hover(e));
    this.svg.addEventListener('pointerleave', () => this.#unhover());
    this.#resize();
  }

  clear() {
    this.series.clear();
    this.markers = [];
    this.paths.replaceChildren();
    this.schedule();
  }

  ensure(key, label, minor = false) {
    if (!this.series.has(key)) {
      const color = this.opts.colors?.[key] || PALETTE[this.series.size % PALETTE.length];
      const path = s('path', { class: `series${minor ? ' minor' : ''}` });
      path.style.stroke = color;
      this.paths.append(path);
      this.series.set(key, { key, label: label || key, color, minor, points: [], path });
    }
    return this.series.get(key);
  }

  push(key, point, label, minor) {
    const series = this.ensure(key, label, minor);
    if (point.y != null && Number.isFinite(point.y)) series.points.push(point);
    this.schedule();
  }

  setPoints(key, points, label, minor) {
    this.ensure(key, label, minor).points = points.filter((p) => p.y != null && Number.isFinite(p.y));
    this.schedule();
  }

  setMarkers(markers) { this.markers = markers; this.schedule(); }
  setXMax(value) { this.xMax = value; this.schedule(); }

  schedule() {
    if (this._queued) return;
    this._queued = true;
    requestAnimationFrame(() => { this._queued = false; this.render(); });
  }

  #resize() {
    const { width, height } = this.host.getBoundingClientRect();
    if (!width || !height) return;
    this.size = { w: width, h: height };
    this.svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    this.schedule();
  }

  domains() {
    let xMax = this.xMax || 0;
    let yMin = Infinity;
    let yMax = -Infinity;
    for (const { points } of this.series.values()) {
      for (const p of points) {
        xMax = Math.max(xMax, p.x);
        yMin = Math.min(yMin, p.y);
        yMax = Math.max(yMax, p.y);
      }
    }
    for (const m of this.markers) xMax = Math.max(xMax, m.x);
    if (!Number.isFinite(yMin)) { yMin = 0; yMax = 1; }
    const d = this.opts.yDomain;
    let y;
    if (Array.isArray(d)) y = d;
    else if (d === 'unit') y = [Math.max(0, Math.floor((yMin - 0.05) * 10) / 10), 1];
    else y = [0, yMax * 1.08 || 1];
    if (y[1] - y[0] < 1e-9) y = [y[0], y[0] + 1];
    return { x: [0, xMax || 1], y };
  }

  render() {
    const { w, h: height } = this.size;
    const plot = { x0: MARGIN.l, x1: w - MARGIN.r, y0: MARGIN.t, y1: height - MARGIN.b };
    const dom = this.domains();
    const X = (v) => plot.x0 + ((v - dom.x[0]) / (dom.x[1] - dom.x[0])) * (plot.x1 - plot.x0);
    const Y = (v) => plot.y1 - ((v - dom.y[0]) / (dom.y[1] - dom.y[0])) * (plot.y1 - plot.y0);
    this._scale = { X, Y, plot, dom };

    const grid = [];
    for (const v of niceTicks(dom.y[0], dom.y[1], 4)) {
      const y = Y(v);
      grid.push(s('line', { x1: plot.x0, x2: plot.x1, y1: y, y2: y }));
      const label = s('text', { x: plot.x0 - 10, y: y + 5, 'text-anchor': 'end' });
      label.textContent = this.opts.yFormat(v);
      grid.push(label);
    }
    for (const v of niceTicks(dom.x[0], dom.x[1], Math.max(3, Math.floor((plot.x1 - plot.x0) / 140)))) {
      const label = s('text', { x: X(v), y: height - 12, 'text-anchor': 'middle' });
      label.textContent = this.opts.xFormat(v);
      grid.push(label);
    }
    this.grid.replaceChildren(...grid);

    let first = null;
    for (const series of this.series.values()) {
      const pts = series.points;
      const stride = Math.max(1, Math.ceil(pts.length / MAX_DRAWN_POINTS));
      let d = '';
      for (let i = 0; i < pts.length; i += stride) d += `${d ? 'L' : 'M'}${X(pts[i].x).toFixed(1)} ${Y(pts[i].y).toFixed(1)}`;
      if (stride > 1 && pts.length) d += `L${X(pts.at(-1).x).toFixed(1)} ${Y(pts.at(-1).y).toFixed(1)}`;
      series.path.setAttribute('d', d);
      if (!first && !series.minor) first = series;
    }

    const last = first?.points.at(-1);
    const showHead = this.opts.head && last;
    for (const dot of [this.headDot, this.headCore]) {
      dot.setAttribute('visibility', showHead ? 'visible' : 'hidden');
      if (showHead) { dot.setAttribute('cx', X(last.x)); dot.setAttribute('cy', Y(last.y)); dot.style.fill = first.color; }
    }

    this.markerLayer.replaceChildren(...this.markers.map((m) => {
      const node = s('circle', { cx: X(m.x), cy: Y(m.y), r: 6, class: 'marker' });
      const title = s('title');
      title.textContent = m.label || '';
      node.append(title);
      return node;
    }));
  }

  #hover(event) {
    if (!this._scale) return;
    const { X, plot, dom } = this._scale;
    const rect = this.svg.getBoundingClientRect();
    const px = event.clientX - rect.left;
    if (px < plot.x0 || px > plot.x1) return this.#unhover();
    const xValue = dom.x[0] + ((px - plot.x0) / (plot.x1 - plot.x0)) * (dom.x[1] - dom.x[0]);
    const rows = [];
    let snapX = null;
    for (const series of this.series.values()) {
      const p = nearest(series.points, xValue);
      if (!p) continue;
      snapX = snapX ?? p.x;
      rows.push(h('div', {}, h('span', { style: `color:${series.color}` }, series.label), h('b', {}, this.opts.yFormat(p.y, true))));
    }
    if (snapX == null) return this.#unhover();
    this.cursor.setAttribute('x1', X(snapX));
    this.cursor.setAttribute('x2', X(snapX));
    this.cursor.setAttribute('y1', plot.y0);
    this.cursor.setAttribute('y2', plot.y1);
    this.cursor.setAttribute('visibility', 'visible');
    this.tooltip.replaceChildren(h('div', { class: 'muted' }, `${this.opts.xFormat(snapX)}`), ...rows);
    const flip = X(snapX) > rect.width * 0.65;
    this.tooltip.style.transform = `translate(${flip ? X(snapX) - this.tooltip.offsetWidth - 14 : X(snapX) + 14}px, ${plot.y0 + 8}px)`;
    this.tooltip.classList.add('on');
  }

  #unhover() {
    this.cursor.setAttribute('visibility', 'hidden');
    this.tooltip.classList.remove('on');
  }
}

function nearest(points, x) {
  if (!points.length) return null;
  let lo = 0;
  let hi = points.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].x < x) lo = mid + 1; else hi = mid;
  }
  const a = points[lo];
  const b = points[Math.max(0, lo - 1)];
  return Math.abs(a.x - x) < Math.abs(b.x - x) ? a : b;
}
