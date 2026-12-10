// "Try to fool the machine": degrade the picture step by step and score every step again.
import { h, t, pct } from './common.js';
import { firstFlip } from './logic.js';

const MAX_SIDE = 512; // keeps uploads small without changing what the model sees (it resizes to 256)

/** Levels run from mild to severe. */
export const KINDS = {
  blur: { levels: [0, 1, 2, 4, 6, 8], label: (v) => `${v}px` },
  jpeg: { levels: [90, 60, 35, 20, 10, 5], label: (v) => `Q${v}` },
  shrink: { levels: [1, 0.5, 0.3, 0.2, 0.12, 0.08], label: (v) => `${Math.round(v * 100)}%` },
};

/** Re-encode `blob` degraded by `kind` at `value`; always returns an image Blob. */
export async function degrade(blob, kind, value) {
  const bitmap = await createImageBitmap(blob);
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const w = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const canvas = Object.assign(document.createElement('canvas'), { width: w, height });
  const ctx = canvas.getContext('2d');
  let type = 'image/png';
  let quality;
  if (kind === 'blur') {
    ctx.filter = value ? `blur(${value}px)` : 'none';
    ctx.drawImage(bitmap, 0, 0, w, height);
  } else if (kind === 'jpeg') {
    ctx.drawImage(bitmap, 0, 0, w, height);
    type = 'image/jpeg';
    quality = value / 100;
  } else {
    const small = Object.assign(document.createElement('canvas'),
      { width: Math.max(1, Math.round(w * value)), height: Math.max(1, Math.round(height * value)) });
    small.getContext('2d').drawImage(bitmap, 0, 0, small.width, small.height);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(small, 0, 0, w, height);
  }
  bitmap.close?.();
  return new Promise((resolve, reject) => {
    canvas.toBlob((out) => (out ? resolve(out) : reject(new Error('encode failed'))), type, quality);
  });
}

const word = (label) => t(label === 'fake' ? 'sample.fake' : 'sample.real');

function column(label) {
  const thumb = h('img', { alt: '', class: 'thumb-mini', hidden: true });
  const bar = h('div', { class: 'stress-bar' });
  const value = h('div', { class: 'pct' }, '…');
  const el = h('figure', { class: 'stress-col' }, thumb, h('div', { class: 'bar-wrap' }, bar), value, h('figcaption', {}, label));
  return {
    el,
    fill(result, url) {
      thumb.src = url;
      thumb.hidden = false;
      bar.className = `stress-bar ${result.label}`;
      requestAnimationFrame(() => requestAnimationFrame(() => { bar.style.transform = `scaleY(${result.prob_fake})`; }));
      value.textContent = pct(result.prob_fake, 0);
      el.dataset.verdict = result.label;
    },
  };
}

/**
 * @param infer async (blob) => {label, prob_fake}; throws with a readable message on failure
 */
export function createStressPanel({ infer }) {
  let kind = 'blur';
  let source = null;
  let original = null;
  let run = 0;
  let urls = [];

  const chart = h('div', { class: 'stress-chart', 'aria-live': 'polite' });
  const note = h('p', { class: 'muted' });
  const go = h('button', { class: 'btn', type: 'button', onclick: start }, t('demo.stress.run'));
  const chips = Object.keys(KINDS).map((key) => h('button', {
    class: 'chip', type: 'button', 'aria-pressed': String(key === kind),
    onclick: () => {
      kind = key;
      chips.forEach((c, i) => c.setAttribute('aria-pressed', String(Object.keys(KINDS)[i] === key)));
      reset();
    },
  }, t(`demo.stress.${key}`)));
  const heading = h('h3', {}, t('demo.stress.title'));
  const el = h('section', { class: 'stress', hidden: true },
    heading,
    h('p', { class: 'muted' }, t('demo.stress.hint')),
    h('div', { class: 'filters', role: 'group', 'aria-label': t('demo.stress.title') }, chips, go),
    chart, note);

  function reset() {
    run += 1;
    urls.forEach((u) => URL.revokeObjectURL(u));
    urls = [];
    chart.replaceChildren();
    note.textContent = '';
    go.disabled = false;
  }

  async function start() {
    if (!source) return;
    reset();
    const mine = run;
    const spec = KINDS[kind];
    const columns = spec.levels.map((v) => column(spec.label(v)));
    chart.append(...columns.map((c) => c.el));
    go.disabled = true;
    const results = [];
    for (const [i, value] of spec.levels.entries()) {
      note.textContent = t('demo.stress.running', { i: i + 1, n: spec.levels.length });
      try {
        const blob = await degrade(source, kind, value);
        const url = URL.createObjectURL(blob);
        urls.push(url);
        const result = await infer(blob);
        if (mine !== run) return;
        results.push(result);
        columns[i].fill(result, url);
      } catch (err) {
        if (mine === run) { note.textContent = err.message; go.disabled = false; }
        return;
      }
    }
    go.disabled = false;
    const flip = firstFlip(results, original);
    note.textContent = flip < 0
      ? t('demo.stress.hold', { label: word(original) })
      : t('demo.stress.flip', { level: spec.label(spec.levels[flip]), from: word(original), to: word(results[flip].label) });
  }

  return {
    el,
    run: start,
    /**
     * A picture was just scored: `label` is the machine's verdict on the untouched image,
     * `model` the name of the model that is tested (shown in the heading).
     */
    attach(blob, label, model = null) {
      reset();
      heading.textContent = model ? t('demo.stress.titleBy', { model }) : t('demo.stress.title');
      source = blob;
      original = label;
      el.hidden = false;
    },
    hide() {
      reset();
      source = null;
      el.hidden = true;
    },
  };
}
