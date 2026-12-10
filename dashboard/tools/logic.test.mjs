// node --test dashboard/tools/logic.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { chooseRow, firstFlip, pickRounds, scoreRounds } from '../web/js/logic.js';

const sample = (id, label, image_url = `/img/${id}`) => ({ id, label, image_url });
const pool = () => [
  ...Array.from({ length: 12 }, (_, i) => sample(`r${i}`, 0)),
  ...Array.from({ length: 12 }, (_, i) => sample(`f${i}`, 1)),
];
// deterministic "random": a small linear congruential generator
const seeded = (seed) => () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; };

test('rounds are balanced between real and fake and have no repeats', () => {
  const rounds = pickRounds(pool(), 10, seeded(1));
  assert.equal(rounds.length, 10);
  assert.equal(rounds.filter((s) => s.label === 1).length, 5);
  assert.equal(new Set(rounds.map((s) => s.id)).size, 10);
});

test('the same seed gives the same rounds, a different seed gives another order', () => {
  const ids = (seed) => pickRounds(pool(), 10, seeded(seed)).map((s) => s.id).join();
  assert.equal(ids(7), ids(7));
  assert.notEqual(ids(7), ids(8));
});

test('samples whose picture cannot be served are never used', () => {
  const samples = [...pool(), sample('gone', 1, null)];
  assert.ok(!pickRounds(samples, 24, seeded(3)).some((s) => s.id === 'gone'));
});

test('a short pool gives fewer rounds instead of repeating or failing', () => {
  const few = [sample('a', 0), sample('b', 1), sample('c', 1)];
  assert.equal(pickRounds(few, 10, seeded(1)).length, 3);
  assert.deepEqual(pickRounds([], 10, seeded(1)), []);
});

test('one class missing: the other class fills the rounds', () => {
  const onlyFake = Array.from({ length: 8 }, (_, i) => sample(`f${i}`, 1));
  assert.equal(pickRounds(onlyFake, 6, seeded(2)).length, 6);
});

test('scoring counts who was right, and where only one of them was', () => {
  const rounds = [
    { label: 1, you: 'fake', machine: 'fake' },  // both
    { label: 0, you: 'fake', machine: 'real' },  // machine only
    { label: 1, you: 'fake', machine: 'real' },  // you only
    { label: 0, you: 'fake', machine: 'fake' },  // neither
  ];
  assert.deepEqual(scoreRounds(rounds), { you: 2, machine: 2, total: 4, both: 1, onlyYou: 1, onlyMachine: 1 });
});

test('an unanswered or unscored round counts for nobody', () => {
  const score = scoreRounds([{ label: 1, you: null, machine: 'fake' }, { label: 0, you: 'real', machine: null }]);
  assert.equal(score.you, 1);
  assert.equal(score.machine, 1);
  assert.equal(score.total, 2);
});

test('chooseRow prefers the run the sidecar serves, then the best AUC, never synthetic data', () => {
  const rows = [
    { run_id: 'a', dataset: 'D', auc: 0.7, synthetic: false },
    { run_id: 'b', dataset: 'D', auc: 0.9, synthetic: false },
    { run_id: 'c', dataset: 'avg', auc: 0.99, synthetic: false },
    { run_id: 's', dataset: 'D', auc: 1, synthetic: true },
  ];
  assert.equal(chooseRow(rows, ['a']).run_id, 'a');
  assert.equal(chooseRow(rows, []).run_id, 'b');
  assert.equal(chooseRow(rows, ['s']).run_id, 'b', 'a synthetic run is not served as real data');
});

test('chooseRow follows the first served model when several are served', () => {
  const rows = [
    { run_id: 'a', dataset: 'D', auc: 0.7, synthetic: false },
    { run_id: 'b', dataset: 'E', auc: 0.9, synthetic: false },
  ];
  assert.equal(chooseRow(rows, ['a', 'b']).run_id, 'a');
  assert.equal(chooseRow(rows, ['b', 'a']).run_id, 'b');
  assert.equal(chooseRow(rows, ['x', 'b']).run_id, 'b', 'a served run with no saved rows is skipped');
});

test('chooseRow falls back to synthetic rows only when nothing else exists', () => {
  const rows = [{ run_id: 's', dataset: 'D', auc: 0.8, synthetic: true }];
  assert.equal(chooseRow(rows, []).run_id, 's');
  assert.equal(chooseRow([], []), null);
  assert.equal(chooseRow([{ run_id: 'x', dataset: 'avg', auc: 1 }], []), null);
});

test('firstFlip finds the first level at which the machine changes its mind', () => {
  const levels = [{ label: 'fake' }, { label: 'fake' }, { label: 'real' }, { label: 'real' }];
  assert.equal(firstFlip(levels, 'fake'), 2);
  assert.equal(firstFlip(levels, 'real'), 0);
  assert.equal(firstFlip([{ label: 'fake' }], 'fake'), -1);
  assert.equal(firstFlip([], 'fake'), -1);
});
