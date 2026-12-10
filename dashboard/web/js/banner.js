// Banner at the top of the Workflow page. A wall of real faces from the test set; a scan line
// picks 1 in 28 of them (5.000 of the 140.000 in the source set, the share this project uses)
// while the count runs up. It loops slowly; with reduced motion it shows the finished frame.
import { int, reducedMotion } from './common.js';

const CYCLE = 11000; // ms for one loop
const T = { sweep: 1400, scan: 1800, scanMs: 4500, hold: 9800, fadeMs: 1200 };
const PICK_EVERY = 28;
const TOTAL = 5000;
const COLORS = { off: '#2b3252', pick: '#ffc857' };
const hash = (a, b) => (((a * 73856093) ^ (b * 19349663)) >>> 0);
const clamp01 = (k) => Math.min(1, Math.max(0, k));

export function createBanner(root) {
  const canvas = root.querySelector('[data-wall]');
  const countNode = root.querySelector('[data-bn-count]');
  let faces = [];
  let t = reducedMotion ? T.hold - 1 : 0;
  let last = 0;
  let visible = true;
  let drawn = null;

  function draw() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    const scanned = clamp01((t - T.scan) / T.scanMs);
    const fade = t > T.hold ? 1 - clamp01((t - T.hold) / T.fadeMs) : 1;
    const still = scanned === 1 && fade === 1; // nothing moves between the end of the scan and the fade
    const key = `${w}x${h}:${still ? 'still' : Math.round(t)}`;
    if (key === drawn) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const g = canvas.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const pitch = w < 640 ? 26 : 34;
    const size = pitch - 3;
    const cols = Math.ceil(w / pitch);
    const rows = Math.ceil(h / pitch);
    const left = (w - cols * pitch) / 2;
    const top = (h - rows * pitch) / 2;
    const scanCol = scanned * (cols + 2) - 1;
    const ready = faces.filter((img) => img.complete && img.naturalWidth);
    for (let c = 0; c < cols; c++) {
      for (let r = 0; r < rows; r++) {
        const appear = clamp01((t - (c / cols) * T.sweep - (r % 3) * 60) / 500);
        if (!appear) continue;
        const picked = hash(c, r) % PICK_EVERY === 0;
        const passed = c < scanCol;
        const alpha = appear * fade * (!passed ? 0.55 : picked ? 1 : 0.2);
        const x = left + c * pitch;
        const y = top + r * pitch;
        g.globalAlpha = alpha;
        if (ready.length) g.drawImage(ready[hash(r, c + 7) % ready.length], x, y, size, size);
        else { g.fillStyle = COLORS.off; g.fillRect(x, y, size, size); }
        if (passed && picked) {
          g.strokeStyle = COLORS.pick;
          g.lineWidth = 2;
          g.strokeRect(x + 1, y + 1, size - 2, size - 2);
        }
      }
    }
    if (scanned > 0 && scanned < 1) {
      g.globalAlpha = 1;
      g.fillStyle = COLORS.pick;
      g.shadowColor = COLORS.pick;
      g.shadowBlur = 18;
      g.fillRect(left + scanCol * pitch - 1.5, 0, 3, h);
      g.shadowBlur = 0;
    }
    g.globalAlpha = 1;
    countNode.textContent = int(TOTAL * scanned);
    drawn = key;
  }

  function tick(now) {
    requestAnimationFrame(tick);
    const dt = last ? now - last : 0;
    last = now;
    if (reducedMotion || !visible || document.hidden) return;
    t = (t + dt) % CYCLE;
    draw();
  }

  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; }).observe(root);
  addEventListener('resize', () => { drawn = null; draw(); });
  draw();
  requestAnimationFrame(tick);

  return {
    /** urls: face images for the wall (real and fake mixed). */
    setFaces(urls) {
      faces = urls.map((url) => {
        const img = new Image();
        img.onload = () => { drawn = null; draw(); };
        img.src = url;
        return img;
      });
    },
  };
}
