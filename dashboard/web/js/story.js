// The four scenes at the top of the Workflow page (data, training, test, use). They play in turn;
// CSS animates each scene (keyframes in app.css, timed to DUR below) and this file runs the clock,
// the step bar, the counters and the 1.000-dot test grid. Numbers come in through setScore/setProb.
import { int, reducedMotion } from './common.js';

const DUR = [5500, 7000, 5500, 6500]; // ms per scene, the same lengths as the scene keyframes
const COUNT = { from: 400, ms: 2400 }; // data scene: the image count runs up
const DOTS = { from: 300, ms: 3000 }; // test scene: the dots light up
const COLORS = { off: '#2b3252', right: '#4fd8c4', wrong: '#ff6b81' };

const ease = (k) => 1 - (1 - Math.min(1, Math.max(0, k))) ** 3;
/** Fixed pseudo-random order, so the wrong answers are spread over the grid the same way each time. */
const scatter = (n) => Array.from({ length: n }, (_, i) => i)
  .sort((a, b) => ((a * 2654435761) % 4294967296) - ((b * 2654435761) % 4294967296));

export function createStory(root) {
  const steps = [...root.querySelectorAll('.story-steps li')];
  const scenes = [...root.querySelectorAll('[data-scene]')];
  const say = root.querySelector('[data-caption]');
  const pauseBtn = root.querySelector('[data-pause]');
  const canvas = root.querySelector('[data-dots]');
  const rightNode = root.querySelector('[data-test-right]');
  const countNode = root.querySelector('[data-countup]');
  const countTo = Number(countNode.dataset.countup);
  const auto = !reducedMotion;
  let at = 0;
  let elapsed = 0;
  let last = 0;
  let paused = false;
  let visible = false;
  let score = null;
  let wrong = new Set();
  let drawn = -1;

  function show(index) {
    at = (index + scenes.length) % scenes.length;
    elapsed = auto ? 0 : Infinity;
    scenes.forEach((scene) => scene.classList.remove('on'));
    steps.forEach((li, i) => {
      li.classList.remove('on');
      li.classList.toggle('done', i < at);
      const button = li.querySelector('button');
      if (i === at) button.setAttribute('aria-current', 'step');
      else button.removeAttribute('aria-current');
    });
    void root.offsetWidth; // restart the scene and the step bar even when the same step is chosen again
    scenes[at].classList.add('on');
    steps[at].classList.add('on');
    root.style.setProperty('--dur', `${DUR[at]}ms`);
    say.textContent = scenes[at].dataset.say;
    drawn = -1;
    paint();
  }

  /** The parts CSS cannot do: counters and the dot grid, for the current scene at `elapsed`. */
  function paint() {
    if (at === 0) countNode.textContent = int(countTo * ease((elapsed - COUNT.from) / COUNT.ms));
    if (at === 2) drawDots(ease((elapsed - DOTS.from) / DOTS.ms));
  }

  function drawDots(k) {
    const total = score?.total ?? 1000;
    const lit = score ? Math.round(k * total) : 0;
    const w = canvas.clientWidth;
    if (!w) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); drawn = -1; }
    const cols = Math.ceil(Math.sqrt(total * 2.5));
    const rows = Math.ceil(total / cols);
    const pitch = w / cols;
    const height = Math.round(rows * pitch * dpr);
    if (canvas.height !== height) { canvas.height = height; drawn = -1; }
    if (lit === drawn) return;
    const g = canvas.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, rows * pitch);
    let right = 0;
    for (let i = 0; i < total; i++) {
      // column by column, left to right
      const x = (Math.floor(i / rows) + 0.5) * pitch;
      const y = ((i % rows) + 0.5) * pitch;
      const on = i < lit;
      const bad = wrong.has(i);
      if (on && !bad) right++;
      g.fillStyle = !on ? COLORS.off : bad ? COLORS.wrong : COLORS.right;
      g.beginPath();
      g.arc(x, y, pitch * 0.34, 0, Math.PI * 2);
      g.fill();
    }
    drawn = lit;
    rightNode.textContent = score ? int(right) : '…';
  }

  function tick(now) {
    requestAnimationFrame(tick);
    const dt = last ? now - last : 0;
    last = now;
    if (!auto || paused || !visible || document.hidden) return;
    elapsed += dt;
    paint();
    if (elapsed >= DUR[at]) show(at + 1);
  }

  steps.forEach((li, i) => li.querySelector('button').addEventListener('click', () => show(i)));
  if (auto) {
    pauseBtn.addEventListener('click', () => {
      paused = !paused;
      root.classList.toggle('paused', paused);
      pauseBtn.textContent = paused ? 'Chạy tiếp' : 'Tạm dừng';
      pauseBtn.setAttribute('aria-pressed', String(paused));
    });
  } else {
    pauseBtn.hidden = true; // nothing moves on its own, the steps are chosen by hand
  }
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    root.classList.toggle('offscreen', !visible);
  }, { threshold: 0.25 }).observe(root);
  addEventListener('resize', () => { drawn = -1; paint(); });

  show(0);
  requestAnimationFrame(tick);

  return {
    /** faces: { real: [url], fake: [url] }, four of each at most; they are dealt alternately. */
    setFaces({ real, fake }) {
      const deal = (list, row, offset) => root.querySelector(`[data-cards="${row}"]`).replaceChildren(
        ...list.slice(0, 4).map((url, i) => {
          const img = document.createElement('img');
          img.src = url;
          img.alt = row === 'real' ? 'Ảnh thật' : 'Ảnh giả';
          img.style.setProperty('--i', i * 2 + offset);
          return img;
        }));
      deal(real, 'real', 0);
      deal(fake, 'fake', 1);
      if (fake[0]) root.querySelector('[data-train-face]').src = fake[0];
    },
    setScore(right, total) {
      if (!(total > 0)) return;
      score = { right, total };
      wrong = new Set(scatter(total).slice(0, total - right));
      drawn = -1;
      paint();
    },
    setProb(p) {
      root.querySelector('[data-meter]').style.setProperty('--pf', String(p));
    },
  };
}
