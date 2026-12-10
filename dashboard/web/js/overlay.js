// Heatmap and region outlines drawn over a picture, shared by the Demo and Game pages.
import { h } from './common.js';
import { findRegions, upsample } from './regions.js';

const HEAT_SIZE = 48;

/** Red where the evidence points to "fake", teal where it points to "real". */
function heatCanvas(grid) {
  const field = upsample(grid, HEAT_SIZE);
  let peak = 0;
  for (const v of field) peak = Math.max(peak, Math.abs(v));
  const canvas = h('canvas', { class: 'heat', width: HEAT_SIZE, height: HEAT_SIZE, 'aria-hidden': 'true' });
  const ctx = canvas.getContext('2d');
  const pixels = ctx.createImageData(HEAT_SIZE, HEAT_SIZE);
  field.forEach((v, i) => {
    const k = peak ? Math.abs(v) / peak : 0;
    const [r, g, b] = v > 0 ? [255, 107, 129] : [79, 216, 196];
    pixels.data.set([r, g, b, Math.round(255 * 0.62 * k ** 1.2)], i * 4);
  });
  ctx.putImageData(pixels, 0, 0);
  return canvas;
}

/**
 * Overlay for `img`. Put `.el` in the same positioned container as the image: it is sized to
 * cover exactly the picture, which is letterboxed inside that container.
 */
export function createOverlay(img) {
  const el = h('div', { class: 'overlay', hidden: true, 'data-heat': 'on', 'data-boxes': 'on' });
  let watching = false;

  function place() {
    const box = el.parentElement;
    if (!box || !img.naturalWidth || el.hidden) return;
    const { clientWidth: boxW, clientHeight: boxH } = box;
    const scale = Math.min(boxW / img.naturalWidth, boxH / img.naturalHeight);
    const w = img.naturalWidth * scale;
    const height = img.naturalHeight * scale;
    Object.assign(el.style, {
      width: `${w}px`, height: `${height}px`, left: `${(boxW - w) / 2}px`, top: `${(boxH - height) / 2}px`,
    });
  }
  img.addEventListener('load', place);

  return {
    el,
    /** Draw the model's evidence; returns the outlined regions, or null without evidence. */
    show(result) {
      const grid = result.evidence?.grid;
      if (!grid) return null;
      const regions = findRegions(grid, result.label);
      el.hidden = false;
      if (!watching && el.parentElement) {
        new ResizeObserver(place).observe(el.parentElement);
        watching = true;
      }
      place();
      el.replaceChildren(heatCanvas(grid), ...regions.map((r, i) => h('div', {
        class: `region ${result.label}`,
        style: `left:${r.x0 * 100}%;top:${r.y0 * 100}%;width:${(r.x1 - r.x0) * 100}%;height:${(r.y1 - r.y0) * 100}%;--i:${i}`,
      }, h('span', {}, String(i + 1)))));
      requestAnimationFrame(() => requestAnimationFrame(() => el.classList.add('on')));
      return regions;
    },
    clear() {
      el.hidden = true;
      el.classList.remove('on');
      el.replaceChildren();
    },
    /** flag: 'heat' | 'boxes' */
    set(flag, on) {
      el.dataset[flag] = on ? 'on' : 'off';
    },
  };
}
