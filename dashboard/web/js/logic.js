// Pure game and robustness logic, no DOM: `node --test dashboard/tools/logic.test.mjs`.

function shuffle(items, random) {
  const out = items.slice();
  for (let i = out.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

/**
 * `count` samples, half real and half fake, in random order. Samples without a servable
 * picture are skipped. A short pool (or a missing class) yields fewer rounds, never repeats.
 */
export function pickRounds(samples, count, random = Math.random) {
  const usable = samples.filter((s) => s.image_url);
  const real = shuffle(usable.filter((s) => s.label === 0), random);
  const fake = shuffle(usable.filter((s) => s.label === 1), random);
  const half = Math.floor(count / 2);
  const picked = [...real.slice(0, half), ...fake.slice(0, count - half)];
  if (picked.length < Math.min(count, usable.length)) {
    const left = shuffle([...real, ...fake].filter((s) => !picked.includes(s)), random);
    picked.push(...left.slice(0, Math.min(count, usable.length) - picked.length));
  }
  return shuffle(picked, random);
}

/** rounds: [{label: 0|1, you: 'real'|'fake'|null, machine: 'real'|'fake'|null}] */
export function scoreRounds(rounds) {
  const right = (guess, label) => guess === (label === 1 ? 'fake' : 'real');
  const score = { you: 0, machine: 0, total: rounds.length, both: 0, onlyYou: 0, onlyMachine: 0 };
  for (const round of rounds) {
    const you = right(round.you, round.label);
    const machine = right(round.machine, round.label);
    score.you += you;
    score.machine += machine;
    if (you && machine) score.both += 1;
    else if (you) score.onlyYou += 1;
    else if (machine) score.onlyMachine += 1;
  }
  return score;
}

/**
 * Which evaluation row (from /api/results/compare) the Demo and the Game draw their pictures
 * from: the run the sidecar is serving, else the best AUC. Synthetic runs only as a last resort.
 */
export function chooseRow(rows, servedRuns) {
  const real = rows.filter((r) => r.dataset !== 'avg' && !r.synthetic);
  const pool = real.length ? real : rows.filter((r) => r.dataset !== 'avg');
  // With several models served, the first one leads (the sidecar's --ckpt order), so its run wins.
  for (const run of servedRuns) {
    const served = pool.find((r) => r.run_id === run);
    if (served) return served;
  }
  return pool.slice().sort((a, b) => (b.auc ?? 0) - (a.auc ?? 0))[0]
    || null;
}

/** Index of the first level (ordered from mild to severe) where the verdict changes, else -1. */
export function firstFlip(levels, original) {
  return levels.findIndex((level) => level.label !== original);
}
