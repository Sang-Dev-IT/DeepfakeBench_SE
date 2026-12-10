// Giới thiệu: how UCF works, in five animated scenes.
// Scenes 1 and 2 are illustrations (labelled so); the rest use real faces, losses and scores from the API.
import { mountHeader, h, api, num, pct, dec, int, tween, reducedMotion, modelName } from './common.js';
import { LineChart } from './chart.js';

mountHeader('about');

// the page title sits on the banner (common.js puts it before <main>)
const bannerNode = document.querySelector('[data-ab-banner]');
const pageHead = document.querySelector('.page-head');
if (bannerNode && pageHead) bannerNode.prepend(pageHead);

const SVGNS = 'http://www.w3.org/2000/svg';
const s = (tag, attrs = {}) => {
  const node = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
};

/** Calls on(true/false) as the node enters and leaves the screen. */
function watch(node, on, threshold = 0.15) {
  new IntersectionObserver(([e]) => on(e.isIntersecting), { threshold }).observe(node);
}

// ---------- 1. common and specific traces (illustration) ----------

// DeepfakeBench's four forgery families; each one leaves its own mark.
const TYPES = [
  { name: 'Hoán đổi mặt', color: 'var(--sky)' },
  { name: 'Điều khiển biểu cảm', color: 'var(--violet)' },
  { name: 'Tạo mặt hoàn toàn', color: '#9fe870' },
  { name: 'Chỉnh sửa mặt', color: '#ff9f6b' },
];
const PER_TYPE = 8;
const FIELD_HOLD_MS = [2200, 3400]; // mixed, then split

const LAYOUTS = {
  wide: { w: 900, h: 340, center: [450, 170], clusters: [[140, 82], [760, 82], [140, 258], [760, 258]] },
  narrow: { w: 360, h: 440, center: [180, 220], clusters: [[78, 78], [282, 78], [78, 362], [282, 362]] },
};

function seeded(seed) {
  let v = seed;
  return () => (v = (v * 16807) % 2147483647) / 2147483647;
}

/** Point i of n packed in a disc, sunflower style. */
const disc = (cx, cy, i, n, spread) => {
  const r = spread * Math.sqrt((i + 0.5) / n);
  const a = i * 2.39996;
  return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
};

function buildField(svg, legend) {
  legend.replaceChildren(
    h('span', {}, h('i', { class: 'ab-sw core' }), 'Lõi vàng: dấu chung'),
    h('span', {}, h('i', { class: 'ab-sw ring' }), 'Vòng màu: dấu riêng của từng kiểu giả'));

  const narrow = matchMedia('(max-width: 640px)');
  const dots = [];
  let layout;
  let split = false;
  const rings = s('g', { class: 'ab-rings' });
  const layer = s('g');
  svg.append(rings, layer);

  for (let ti = 0; ti < TYPES.length; ti++) {
    for (let k = 0; k < PER_TYPE; k++) {
      const spe = s('circle', { r: 10, class: 'spe' });
      spe.style.fill = TYPES[ti].color;
      const core = s('circle', { r: 4.5, class: 'core' });
      const delay = `${(ti * PER_TYPE + k) * 14}ms`;
      spe.style.transitionDelay = delay;
      core.style.transitionDelay = delay;
      layer.append(spe, core);
      dots.push({ ti, k, spe, core });
    }
  }

  const all = TYPES.length * PER_TYPE;
  const place = (node, [x, y]) => { node.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`; };
  const draw = () => {
    for (const d of dots) {
      if (split) {
        const [cx, cy] = layout.clusters[d.ti];
        place(d.spe, disc(cx, cy, d.k, PER_TYPE, 36));
        place(d.core, disc(layout.center[0], layout.center[1], d.ti * PER_TYPE + d.k, all, 62));
      } else {
        place(d.spe, d.mixed);
        place(d.core, d.mixed);
      }
    }
    svg.classList.toggle('split', split);
  };

  const label = (x, y, text, cls = 'lbl') => {
    const node = s('text', { x, y, class: cls });
    node.textContent = text;
    return node;
  };
  const build = () => {
    layout = narrow.matches ? LAYOUTS.narrow : LAYOUTS.wide;
    svg.setAttribute('viewBox', `0 0 ${layout.w} ${layout.h}`);
    const rnd = seeded(7);
    for (const d of dots) d.mixed = [30 + rnd() * (layout.w - 60), 30 + rnd() * (layout.h - 60)];
    const [cx, cy] = layout.center;
    rings.replaceChildren(
      s('circle', { cx, cy, r: 80, class: 'ring core' }),
      label(cx, cy + 104, 'Dấu chung', 'lbl core'),
      ...layout.clusters.flatMap(([x, y], i) => {
        const text = label(x, y < cy ? y + 72 : y - 60, TYPES[i].name);
        text.style.fill = TYPES[i].color;
        const ring = s('circle', { cx: x, cy: y, r: 50, class: 'ring' });
        ring.style.stroke = TYPES[i].color;
        return [ring, text];
      }));
    draw();
  };
  narrow.addEventListener('change', build);
  build();

  if (reducedMotion) { split = true; draw(); return; }
  let timer = 0;
  const cycle = () => {
    split = !split;
    draw();
    timer = setTimeout(cycle, FIELD_HOLD_MS[split ? 1 : 0]);
  };
  watch(svg, (on) => {
    clearTimeout(timer);
    if (on) timer = setTimeout(cycle, 600);
  });
}

// ---------- 2. an ordinary detector lets an unseen forgery through (illustration) ----------

const FACE = '<svg viewBox="0 0 24 28" aria-hidden="true"><ellipse cx="12" cy="13" rx="7.5" ry="9.5"/><circle cx="9" cy="12" r="1.1"/><circle cx="15" cy="12" r="1.1"/><path d="M9.5 17.5c1.6 1 3.4 1 5 0"/></svg>';

const LANES = [
  { name: 'Model thường', looks: 'tìm dấu riêng của kiểu A', gate: 'a', catches: { a: true, b: false }, tally: 'Bắt kiểu A, để lọt kiểu B' },
  { name: 'UCF', looks: 'tìm dấu chung', gate: 'core', catches: { a: true, b: true }, tally: 'Bắt được cả hai kiểu' },
];
const LANE_CARDS = ['a', 'b', 'a', 'b'];

function buildLanes(root) {
  root.replaceChildren(...LANES.map((lane) => {
    const cards = LANE_CARDS.map((kind, i) => {
      const caught = lane.catches[kind];
      const face = h('span', { class: 'ab-face' });
      face.innerHTML = FACE; // constant markup above
      return h('span', { class: `ab-card ${kind} ${caught ? 'catch' : 'pass'}`, style: `--i:${i}` },
        h('i', { class: 'mark' }), face, h('i', { class: 'core' }),
        h('b', { class: 'ab-hit' }, caught ? 'Bắt' : 'Lọt'));
    });
    return h('div', { class: 'ab-lane-row' },
      h('p', { class: 'ab-lane-head' }, h('b', {}, lane.name), h('span', {}, lane.looks)),
      h('div', { class: 'ab-lane' },
        h('span', { class: 'ab-gate' }, h('span', {}, h('i', { class: `ab-sw ${lane.gate}` }), 'Bộ dò')),
        cards),
      h('p', { class: `ab-tally${lane.catches.b ? ' ok' : ''}` }, lane.tally));
  }));
  watch(root, (on) => root.classList.toggle('live', on));
}

// ---------- 3 and 5. the network, lit one path at a time ----------

const NODES = [
  { id: 'imgA', kind: 'img', title: 'Ảnh A', sub: 'ảnh thật' },
  { id: 'imgB', kind: 'img', title: 'Ảnh B', sub: 'ảnh giả' },
  { id: 'encF', title: 'Bộ mã hóa dấu vết', code: 'encoder_f', sub: 'Xception' },
  { id: 'encC', title: 'Bộ mã hóa nội dung', code: 'encoder_c', sub: 'Xception' },
  { id: 'sha', title: 'Dấu chung', code: 'block_sha', tone: 'core' },
  { id: 'spe', title: 'Dấu riêng', code: 'block_spe', tone: 'spe' },
  { id: 'gan', title: 'Bộ ráp ảnh', code: 'con_gan', sub: 'nội dung A + dấu vết B' },
  { id: 'hsha', kind: 'verdict', title: 'Thật hay giả', code: 'head_sha' },
  { id: 'hspe', title: 'Kiểu giả nào', code: 'head_spe', sub: 'RealFake140k chỉ có 1 kiểu' },
  { id: 'rec', kind: 'rec', title: 'Ảnh ráp', sub: 'so với ảnh A' },
];
const EDGES = [
  'imgA-encF', 'imgA-encC', 'imgB-encF', 'imgB-encC',
  'encF-sha', 'encF-spe', 'sha-hsha', 'spe-hspe',
  'encF-gan', 'encC-gan', 'gan-rec',
];
const ALL = { nodes: NODES.map((n) => n.id), edges: EDGES };

const STEPS = [
  {
    name: 'Ảnh vào',
    say: 'Mỗi lượt học lấy một cặp ảnh: ảnh A thật và ảnh B giả.',
    nodes: ['imgA', 'imgB'], edges: [],
  },
  {
    name: 'Hai bộ mã hóa',
    say: 'Hai bộ mã hóa Xception đọc từng ảnh. Một bộ lấy dấu vết giả, một bộ lấy nội dung khuôn mặt.',
    nodes: ['imgA', 'imgB', 'encF', 'encC'], edges: ['imgA-encF', 'imgA-encC', 'imgB-encF', 'imgB-encC'],
  },
  {
    name: 'Dấu chung',
    say: 'Một nửa dấu vết là dấu chung. Từ dấu chung, model chấm ảnh thật hay giả.',
    nodes: ['encF', 'sha', 'hsha'], edges: ['encF-sha', 'sha-hsha'],
  },
  {
    name: 'Dấu riêng',
    say: 'Nửa còn lại là dấu riêng. Từ dấu riêng, model đoán ảnh thuộc kiểu giả nào.',
    nodes: ['encF', 'spe', 'hspe'], edges: ['encF-spe', 'spe-hspe'],
  },
  {
    name: 'Ráp chéo',
    say: 'Bộ ráp ghép nội dung ảnh A với dấu vết ảnh B, rồi so với ảnh A. Cách này buộc nội dung và dấu vết tách rời nhau.',
    nodes: ['imgA', 'imgB', 'encF', 'encC', 'gan', 'rec'], edges: ['encF-gan', 'encC-gan', 'gan-rec'],
  },
];
const INFER = { nodes: ['imgB', 'encF', 'sha', 'hsha'], edges: ['imgB-encF', 'encF-sha', 'sha-hsha'] };

/**
 * A curve from a's side to b's side. Where the grid runs across (CSS --flow), wires leave sideways when b sits
 * to the right; where it runs down (phones), they leave from the bottom when b sits below.
 */
function wirePath(a, b, down) {
  const across = () => {
    const y1 = a.top + a.height / 2;
    const y2 = b.top + b.height / 2;
    const mx = (a.right + b.left) / 2;
    return `M${a.right} ${y1}C${mx} ${y1} ${mx} ${y2} ${b.left} ${y2}`;
  };
  const vertical = () => {
    const x1 = a.left + a.width / 2;
    const x2 = b.left + b.width / 2;
    const my = (a.bottom + b.top) / 2;
    return `M${x1} ${a.bottom}C${x1} ${my} ${x2} ${my} ${x2} ${b.top}`;
  };
  const right = b.left >= a.right - 2;
  const below = b.top >= a.bottom - 2;
  if (down ? below : right) return down ? vertical() : across();
  if (down ? right : below) return down ? across() : vertical();
  return `M${a.left + a.width / 2} ${a.top + a.height / 2}L${b.left + b.width / 2} ${b.top + b.height / 2}`;
}

function buildNet(root, faces) {
  const wires = s('svg', { class: 'ab-wires', 'aria-hidden': 'true' });
  const paths = new Map(EDGES.map((key) => {
    const path = s('path', { class: 'ab-wire' });
    wires.append(path);
    return [key, path];
  }));
  const nodes = new Map(NODES.map((n) => {
    const head = h('span', { class: 'ab-node-title' }, h('b', {}, n.title), n.code ? h('code', {}, n.code) : null);
    const parts = [];
    if (n.kind === 'img') {
      parts.push(h('img', { src: n.id === 'imgA' ? faces.a.src : faces.b.src, alt: '' }), head);
    } else if (n.kind === 'rec') {
      parts.push(head, h('span', { class: 'ab-rec' },
        h('img', { src: faces.a.src, alt: '' }),
        h('img', { class: 'trace', src: faces.b.src, alt: '' })));
    } else if (n.kind === 'verdict') {
      parts.push(head, h('span', { class: 'ab-verdict' },
        h('span', {}, 'Ảnh B: ', h('b', { class: 'is-fake' }, 'Giả')),
        faces.b.prob != null ? h('small', {}, `khả năng giả ${pct(faces.b.prob, 1)}`) : null));
    } else {
      parts.push(head);
    }
    if (n.sub) parts.push(h('small', { class: 'ab-node-sub' }, n.sub));
    const cls = `ab-node${n.kind ? ` k-${n.kind}` : ''}${n.tone ? ` t-${n.tone}` : ''}`;
    return [n.id, h('div', { class: cls, 'data-id': n.id, style: `grid-area:${n.id}` }, parts)];
  }));
  root.replaceChildren(wires, ...nodes.values());

  const layout = () => {
    const box = root.getBoundingClientRect();
    if (!box.width) return;
    wires.setAttribute('viewBox', `0 0 ${box.width} ${box.height}`);
    const down = getComputedStyle(root).getPropertyValue('--flow').trim() === 'down';
    const rel = (id) => {
      const r = nodes.get(id).getBoundingClientRect();
      return { left: r.left - box.left, top: r.top - box.top, right: r.right - box.left, bottom: r.bottom - box.top, width: r.width, height: r.height };
    };
    for (const [key, path] of paths) {
      const [a, b] = key.split('-');
      path.setAttribute('d', wirePath(rel(a), rel(b), down));
    }
  };
  new ResizeObserver(layout).observe(root);
  root.querySelectorAll('img').forEach((img) => img.addEventListener('load', layout, { once: true }));
  layout();

  watch(root, (on) => root.classList.toggle('live', on));
  return {
    /** Light the given nodes and wires, dim the rest. */
    set({ nodes: on, edges }) {
      for (const [id, node] of nodes) node.classList.toggle('on', on.includes(id));
      for (const [key, path] of paths) path.classList.toggle('on', edges.includes(key));
    },
  };
}

const STEP_MS = 4200;

function buildPlayer(player, net) {
  const list = player.querySelector('[data-steps]');
  const say = player.querySelector('[data-say]');
  const pause = player.querySelector('[data-pause]');
  const buttons = STEPS.map((step, i) =>
    h('button', { type: 'button', 'data-step': i, onclick: () => go(i) }, h('b', {}, step.name), h('i', { 'aria-hidden': 'true' })));
  list.replaceChildren(...buttons.map((b) => h('li', {}, b)));

  let index = -1;
  let paused = reducedMotion; // under reduced motion nothing moves until asked
  let visible = false;
  let timer = 0;

  const schedule = () => {
    clearTimeout(timer);
    const playing = !paused && visible;
    player.classList.toggle('playing', playing);
    if (playing) timer = setTimeout(() => go(index + 1), STEP_MS);
  };
  function go(i) {
    index = (i + STEPS.length) % STEPS.length;
    net.set(STEPS[index]);
    say.textContent = STEPS[index].say;
    buttons.forEach((b, k) => {
      b.setAttribute('aria-current', k === index ? 'step' : 'false');
      b.classList.toggle('done', k < index);
    });
    // restart the progress bar under the open step
    const bar = buttons[index].querySelector('i');
    bar.style.animation = 'none';
    bar.getBoundingClientRect();
    bar.style.animation = '';
    schedule();
  }
  const setPaused = (value) => {
    paused = value;
    pause.textContent = paused ? 'Chạy tiếp' : 'Tạm dừng';
    pause.setAttribute('aria-pressed', String(paused));
    if (!paused && index < 0) go(0);
    else schedule();
  };
  pause.addEventListener('click', () => setPaused(!paused));
  player.querySelector('[data-prev]').addEventListener('click', () => go(index - 1));
  player.querySelector('[data-next]').addEventListener('click', () => go(index + 1));

  if (reducedMotion) {
    // the end state: the whole network at once; the steps still open one by one on request
    net.set(ALL);
    say.textContent = 'Toàn bộ kiến trúc. Bấm từng bước để xem riêng.';
  } else {
    go(0);
  }
  setPaused(paused);
  watch(player, (on) => { visible = on; schedule(); }, 0.25);
}

/** Scene 5: the training network, then the branches that only matter while learning fade out. */
function buildUse(net, modeNode, box) {
  const MODE_MS = 3200;
  let infer = false;
  const show = () => {
    net.set(infer ? INFER : ALL);
    modeNode.textContent = infer ? 'Lúc dùng: chỉ nhánh dấu chung' : 'Lúc học: mọi nhánh';
    modeNode.classList.toggle('infer', infer);
  };
  if (reducedMotion) { infer = true; show(); return; }
  show();
  let timer = 0;
  const cycle = () => { infer = !infer; show(); timer = setTimeout(cycle, MODE_MS); };
  watch(box, (on) => {
    clearTimeout(timer);
    if (on) timer = setTimeout(cycle, MODE_MS);
  }, 0.25);
}

// ---------- 4. the loss ----------

const PARTS = [
  { key: 'common', name: 'Dấu chung', what: 'đoán thật hay giả', w: 1, wText: '1', color: 'var(--amber)' },
  { key: 'reconstruction', name: 'Ráp ảnh', what: 'ảnh ráp giống ảnh gốc', w: 0.3, wText: '0,3', color: 'var(--sky)' },
  { key: 'specific', name: 'Dấu riêng', what: 'đoán kiểu giả', w: 0.1, wText: '0,1', color: 'var(--violet)' },
  { key: 'contrastive', name: 'Tương phản', what: 'dấu cùng kiểu gần nhau, khác kiểu xa nhau', w: 0.05, wText: '0,05', color: '#9fe870' },
];

function buildWeights(root) {
  root.replaceChildren(...PARTS.map((p) =>
    h('div', { class: 'ab-w-row', style: `--w:${p.w};--c:${p.color}` },
      h('span', { class: 'ab-w-name' }, h('b', {}, p.name), h('small', {}, p.what)),
      h('span', { class: 'ab-w-track' }, h('i', {})),
      h('span', { class: 'ab-w-val' }, `× ${p.wText}`))));
  if (reducedMotion) { root.classList.add('shown'); return; }
  watch(root, (on) => { if (on) root.classList.add('shown'); }, 0.4);
}

const DRAW_MS = 1100;

function drawIn(chart, key) {
  if (reducedMotion) return;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const path = chart.series.get(key)?.path;
    const len = path?.getTotalLength?.() ?? 0;
    if (!len) return;
    path.style.transition = 'none';
    path.style.strokeDasharray = `${len} ${len}`;
    path.style.strokeDashoffset = String(len);
    path.getBoundingClientRect();
    path.style.transition = `stroke-dashoffset ${DRAW_MS}ms cubic-bezier(0.3, 0.7, 0.2, 1)`;
    path.style.strokeDashoffset = '0';
    setTimeout(() => {
      path.style.transition = '';
      path.style.strokeDasharray = '';
      path.style.strokeDashoffset = '';
    }, DRAW_MS + 100);
  }));
}

function buildLosses(box, metrics) {
  const train = (metrics?.train ?? []).filter((p) => p.loss);
  const present = PARTS.filter((p) => train.some((pt) => Number.isFinite(pt.loss[p.key])));
  if (!train.length || !present.length) return; // nothing logged: the block stays hidden
  box.hidden = false;
  box.querySelector('[data-loss-note]').textContent =
    `Lượt ${metrics.run_id}, ${int(train.length)} lần ghi, từ bước ${int(train[0].step)} đến ${int(train[train.length - 1].step)}.`;

  const grid = box.querySelector('[data-loss-grid]');
  const charts = present.map((p) => {
    const pts = train.filter((pt) => Number.isFinite(pt.loss[p.key])).map((pt) => ({ x: pt.step, y: pt.loss[p.key] }));
    const max = Math.max(...pts.map((pt) => pt.y));
    const digits = max >= 4 ? 0 : max >= 1 ? 1 : 2;
    const host = h('div', { class: 'chart ab-mini' });
    grid.append(h('figure', { class: 'ab-loss', style: `--c:${p.color}` },
      h('figcaption', {}, h('b', {}, p.name), h('span', {}, `cuối: ${num(pts[pts.length - 1].y, 3)}`)),
      host));
    const chart = new LineChart(host, {
      label: `Mất mát ${p.name} theo bước học`,
      yDomain: 'auto0',
      yFormat: (v, exact) => dec(v, exact ? 3 : digits),
      colors: { [p.key]: p.color },
      head: false,
    });
    chart.setPoints(p.key, pts, p.name);
    return { chart, key: p.key };
  });
  let drawn = false;
  watch(grid, (on) => {
    if (!on || drawn) return;
    drawn = true;
    charts.forEach(({ chart, key }) => drawIn(chart, key));
  }, 0.3);
}

// ---------- 5. scores ----------

function best(rows, model, dataset) {
  return rows
    .filter((r) => !r.synthetic && r.model === model && r.dataset === dataset && Number.isFinite(r.auc))
    .sort((a, b) => b.auc - a.auc)[0] ?? null;
}

function buildStats(root, honest, rows) {
  const ucf = best(rows, 'ucf', 'RealFake140k');
  const xcp = best(rows, 'xception', 'RealFake140k');
  const cdf = best(rows, 'ucf', 'Celeb-DF-v2');
  const tiles = [[ucf, 'RealFake140k'], [xcp, 'RealFake140k'], [cdf, 'Celeb-DF-v2']].filter(([row]) => row);
  const values = [];
  root.replaceChildren(...tiles.map(([row, dataset]) => {
    const value = h('b', { class: 'ab-stat-num' }, num(reducedMotion ? row.auc : 0, 3));
    values.push([value, row.auc]);
    return h('div', { class: `ab-stat${row.model === 'ucf' ? ' ucf' : ''}` },
      h('span', { class: 'ab-stat-name' }, h('b', {}, modelName(row.model)), h('small', {}, `trên ${dataset}`)),
      h('span', { class: 'ab-stat-big' }, h('small', {}, 'AUC'), value),
      h('small', { class: 'ab-stat-sub' }, `Độ chính xác ${pct(row.acc, 1)}`));
  }));
  if (!reducedMotion) {
    values.forEach(([node]) => { node._v = 0; });
    let done = false;
    watch(root, (on) => {
      if (!on || done) return;
      done = true;
      values.forEach(([node, v], i) => setTimeout(() => tween(node, v, (x) => num(x, 3), 900), i * 120));
    }, 0.2);
  }

  const parts = [];
  if (ucf && xcp) {
    const gap = xcp.auc - ucf.auc;
    parts.push(gap > 0
      ? `Trên RealFake140k, Xception cao hơn UCF ${num(gap, 3)} AUC.`
      : `Trên RealFake140k, UCF cao hơn Xception ${num(-gap, 3)} AUC.`);
  }
  parts.push('Bộ này chỉ có một kiểu giả, nên nhánh dấu riêng ít việc để làm.');
  honest.textContent = parts.join(' ');
}

// ---------- banner: a small robot hops across UCF's stages, one platform per stage ----------

const HOPS = [
  { name: 'Ảnh', say: 'Ảnh vào model.' },
  { name: 'Mã hóa', say: 'Hai bộ mã hóa tách nội dung khuôn mặt và dấu vết giả.' },
  { name: 'Tách dấu', say: 'Dấu vết chia thành dấu chung và dấu riêng.' },
  { name: 'Ráp ảnh', say: 'Ráp chéo nội dung và dấu vết để hai phần tách hẳn nhau.' },
  { name: 'Chấm', say: 'Chỉ dấu chung quyết định ảnh thật hay giả.' },
];
const HOP = { crouch: 140, air: 620, land: 160, hold: 1500, lastHold: 2600, homeAir: 1000 };
const HOP_LAYOUTS = {
  wide: { w: 640, h: 300, tw: 46, depth: 16, x0: 70, dx: 125, y0: 236, dy: 26, font: 15, bot: 1, arc: 58 },
  narrow: { w: 360, h: 260, tw: 28, depth: 11, x0: 40, dx: 70, y0: 208, dy: 20, font: 13, bot: 0.66, arc: 40 },
};
// An original mascot: the logo's two eyes (real teal, fake pink) and an amber core, the common trace.
const BOT = `
  <g class="hb-legs"><rect x="-10" y="-9" width="6" height="9" rx="2"/><rect x="4" y="-9" width="6" height="9" rx="2"/></g>
  <rect class="hb-shell" x="-16" y="-35" width="32" height="27" rx="9"/>
  <rect class="hb-shell" x="-23" y="-31" width="6" height="14" rx="3"/>
  <rect class="hb-shell" x="17" y="-31" width="6" height="14" rx="3"/>
  <circle class="hb-core" cx="0" cy="-22" r="4"/>
  <line class="hb-ant" x1="0" y1="-62" x2="0" y2="-72"/>
  <circle class="hb-core" cx="0" cy="-75" r="4"/>
  <rect class="hb-shell" x="-21" y="-63" width="42" height="29" rx="11"/>
  <rect class="hb-visor" x="-15" y="-57" width="30" height="16" rx="7"/>
  <g class="hb-eyes"><circle class="hb-eye r" cx="-7" cy="-49" r="3.2"/><circle class="hb-eye f" cx="7" cy="-49" r="3.2"/></g>`;

function buildHop(root) {
  const svg = root.querySelector('[data-hop]');
  const say = root.querySelector('[data-hop-say]');
  const narrow = matchMedia('(max-width: 640px)');
  let L;
  let tiles = [];
  let faces = { a: { src: FALLBACK_FACE, prob: null }, b: { src: FALLBACK_FACE, prob: null } };
  let at = 0;
  let pos = null; // where the robot stands, in viewBox units
  let visible = false;
  let timer = 0;
  let raf = 0;

  const bot = s('g', { class: 'hb-bot' });
  const squash = s('g');
  const idle = s('g', { class: 'hb-idle' });
  idle.innerHTML = BOT; // constant markup above
  squash.append(idle);
  bot.append(squash);
  const shadow = s('ellipse', { class: 'hb-shadow' });
  const bubble = s('g', { class: 'hb-bubble' });
  const bubbleText = s('text', { 'text-anchor': 'middle' });

  const top = (i) => [L.x0 + i * L.dx, L.y0 - i * L.dy];
  const lie = (cx, cy) => `matrix(${L.tw},${-L.tw / 2},${L.tw},${L.tw / 2},${cx - L.tw},${cy})`; // unit square onto a tile top

  function tile(i) {
    const [cx, cy] = top(i);
    const { tw, depth } = L;
    const th = tw / 2;
    const g = s('g', { class: 'hb-tile' });
    g.append(
      s('path', { class: 'side l', d: `M${cx - tw} ${cy}L${cx} ${cy + th}L${cx} ${cy + th + depth}L${cx - tw} ${cy + depth}Z` }),
      s('path', { class: 'side r', d: `M${cx} ${cy + th}L${cx + tw} ${cy}L${cx + tw} ${cy + depth}L${cx} ${cy + th + depth}Z` }),
      s('path', { class: 'top', d: `M${cx} ${cy - th}L${cx + tw} ${cy}L${cx} ${cy + th}L${cx - tw} ${cy}Z` }));
    const mark = s('g', { transform: lie(cx, cy) });
    const photo = (src, cls) => s('image', { href: src, x: 0.15, y: 0.15, width: 0.7, height: 0.7, preserveAspectRatio: 'xMidYMid slice', class: cls || '' });
    if (i === 0) mark.append(photo(faces.b.src));
    if (i === 1) {
      mark.append(s('rect', { class: 'm-c', x: 0.18, y: 0.22, width: 0.26, height: 0.56, rx: 0.06 }),
        s('rect', { class: 'm-f', x: 0.56, y: 0.22, width: 0.26, height: 0.56, rx: 0.06 }));
    }
    if (i === 2) {
      mark.append(s('circle', { class: 'm-f', cx: 0.33, cy: 0.5, r: 0.14 }),
        s('circle', { class: 'm-s', cx: 0.68, cy: 0.5, r: 0.14, 'vector-effect': 'non-scaling-stroke' }));
    }
    if (i === 3) mark.append(photo(faces.a.src), photo(faces.b.src, 'm-trace'));
    if (i === 4) mark.append(s('circle', { class: 'm-f', cx: 0.5, cy: 0.5, r: 0.2 }));
    const label = s('text', { class: 'hb-label', x: cx, y: cy + th + depth + L.font + 8 });
    label.textContent = HOPS[i].name;
    g.append(mark, label);
    return g;
  }

  function place(x, ground, lift, sx = 1, sy = 1) {
    bot.setAttribute('transform', `translate(${x.toFixed(1)} ${(ground - lift).toFixed(1)}) scale(${L.bot})`);
    squash.setAttribute('transform', `scale(${sx.toFixed(3)} ${sy.toFixed(3)})`);
    const k = Math.max(0.35, 1 - lift / (L.arc * 2.2));
    shadow.setAttribute('cx', x.toFixed(1));
    shadow.setAttribute('cy', (ground + 1).toFixed(1));
    shadow.setAttribute('rx', (18 * L.bot * k).toFixed(1));
    shadow.setAttribute('ry', (5 * L.bot * k).toFixed(1));
    pos = { x, ground };
  }

  function land(i) {
    at = i;
    tiles.forEach((t, k) => t.classList.toggle('on', k === i));
    say.textContent = HOPS[i].say;
    const last = i === HOPS.length - 1;
    bubble.classList.toggle('show', last);
    if (last) {
      const [cx, cy] = top(i);
      bubbleText.textContent = faces.b.prob != null ? `Giả ${pct(faces.b.prob, 1)}` : 'Giả';
      bubble.setAttribute('transform', `translate(${(cx - 48 * L.bot).toFixed(1)} ${(cy - 96 * L.bot).toFixed(1)}) scale(${L.bot})`);
    }
    idle.classList.add('still');
  }

  function build() {
    L = narrow.matches ? HOP_LAYOUTS.narrow : HOP_LAYOUTS.wide;
    svg.setAttribute('viewBox', `0 0 ${L.w} ${L.h}`);
    svg.style.setProperty('--hb-font', `${L.font}px`);
    tiles = HOPS.map((_, i) => tile(i));
    bubble.replaceChildren(s('rect', { class: 'hb-bubble-box', x: 0, y: -28, width: 96, height: 30, rx: 10 }), bubbleText);
    bubbleText.setAttribute('x', 48);
    bubbleText.setAttribute('y', -8);
    svg.replaceChildren(...tiles, shadow, bot, bubble);
    const [x, y] = top(at);
    place(x, y, 0);
    land(at);
  }

  /** One hop from where the robot stands to tile i: crouch, arc, squash on landing. */
  function hopTo(i, done) {
    const from = { ...pos };
    const [tx, ty] = top(i);
    const home = i < at;
    const air = home ? HOP.homeAir : HOP.air;
    const arc = home ? L.arc * 1.8 : L.arc;
    const total = HOP.crouch + air + HOP.land;
    idle.classList.remove('still');
    tiles[at]?.classList.remove('on');
    bubble.classList.remove('show');
    const start = performance.now();
    const frame = (now) => {
      const t = now - start;
      if (t < HOP.crouch) {
        const k = t / HOP.crouch;
        place(from.x, from.ground, 0, 1 + 0.12 * k, 1 - 0.16 * k);
      } else if (t < HOP.crouch + air) {
        const k = (t - HOP.crouch) / air;
        const e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
        const stretch = 1 + 0.1 * Math.sin(Math.PI * k);
        place(from.x + (tx - from.x) * e, from.ground + (ty - from.ground) * e, 4 * arc * k * (1 - k), 1 / stretch, stretch);
      } else if (t < total) {
        const sq = Math.sin(Math.PI * ((t - HOP.crouch - air) / HOP.land));
        place(tx, ty, 0, 1 + 0.14 * sq, 1 - 0.18 * sq);
      } else {
        place(tx, ty, 0);
        land(i);
        done();
        return;
      }
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
  }

  function next() {
    clearTimeout(timer);
    if (!visible) return;
    const to = (at + 1) % HOPS.length;
    hopTo(to, () => { timer = setTimeout(next, to === HOPS.length - 1 ? HOP.lastHold : HOP.hold); });
  }
  const restart = () => {
    cancelAnimationFrame(raf);
    clearTimeout(timer);
    build();
    if (visible) timer = setTimeout(next, 900);
  };

  narrow.addEventListener('change', restart);
  if (reducedMotion) at = HOPS.length - 1; // the end state: the robot on the verdict
  build();
  if (!reducedMotion) {
    new IntersectionObserver(([e]) => {
      const was = visible;
      visible = e.isIntersecting;
      root.classList.toggle('live', visible);
      if (visible && !was) timer = setTimeout(next, 900);
      if (!visible) clearTimeout(timer); // a hop in the air finishes, then the robot waits
    }, { threshold: 0.2 }).observe(root);
  }

  return {
    /** Real test faces: the photo on the first platform, and UCF's score in the bubble. */
    setFaces(value) { faces = value; restart(); },
  };
}

// ---------- start ----------

const FALLBACK_FACE = 'img/workflow/face.jpg';

/** A real face and a fake one, both scored right, from UCF's best run on RealFake140k. */
async function pickFaces(rows) {
  const run = best(rows, 'ucf', 'RealFake140k');
  const faces = { a: { src: FALLBACK_FACE, prob: null }, b: { src: FALLBACK_FACE, prob: null } };
  let samples = [];
  if (!run) return { faces, run, samples };
  try {
    ({ samples = [] } = await api(`/api/runs/${encodeURIComponent(run.run_id)}/samples/RealFake140k`));
    const real = samples.find((x) => x.label === 0 && x.correct);
    const fake = samples.filter((x) => x.label === 1 && x.correct).sort((x, y) => y.prob - x.prob)[0];
    if (real) faces.a = { src: real.image_url, prob: real.prob };
    if (fake) faces.b = { src: fake.image_url, prob: fake.prob };
  } catch { /* the illustration face stands in */ }
  return { faces, run, samples };
}

async function init() {
  const hop = bannerNode ? buildHop(bannerNode) : null;
  buildField(document.querySelector('[data-field]'), document.querySelector('[data-field-legend]'));
  buildLanes(document.querySelector('[data-lanes]'));
  buildWeights(document.querySelector('[data-weights]'));

  const rows = await api('/api/results/compare').catch(() => []);
  const { faces, run } = await pickFaces(rows);
  hop?.setFaces(faces);

  buildPlayer(document.querySelector('[data-player]'), buildNet(document.querySelector('[data-net]'), faces));
  const useBox = document.querySelector('.ab-use-net');
  buildUse(buildNet(document.querySelector('[data-net-use]'), faces), document.querySelector('[data-mode]'), useBox);
  buildStats(document.querySelector('[data-stats]'), document.querySelector('[data-honest]'), rows);

  if (run) {
    const metrics = await api(`/api/runs/${encodeURIComponent(run.run_id)}/metrics`).catch(() => null);
    buildLosses(document.querySelector('[data-losses]'), metrics);
  }
}

init();
