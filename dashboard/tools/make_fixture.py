"""Generate the synthetic demo run used for replay when no real training log exists.

    python dashboard/tools/make_fixture.py

Writes dashboard/fixtures/runs/synthetic_xception_demo/ using the real JsonlSink, so the
files match the schema real training produces. Every number is random (fixed seed).
The run_start event carries ``synthetic: true`` and the dataset name says "(synthetic)",
so the dashboard can label it and nobody mistakes it for a benchmark result.
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np
from sklearn import metrics as skm

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, 'training'))

from dashboard_sink import JsonlSink  # noqa: E402

RUN_ID = 'synthetic_xception_demo'
DATASET = 'RealFake140k (synthetic)'
OUT_DIR = os.path.join(REPO, 'dashboard', 'fixtures', 'runs', RUN_ID)
EPOCHS = 3
STEPS_PER_EPOCH = 300
EVERY = 10
EVAL_SIZE = 600
BASE_TS = 1_700_000_000.0
TS_GAP = 0.08  # seconds between events; the replayer squeezes real gaps anyway


class FakeOptimizer:
    def __init__(self):
        self.param_groups = [{'lr': 2e-4}]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def eval_metrics(rng, separation):
    label = rng.randint(0, 2, EVAL_SIZE)
    prob = sigmoid(separation * (2 * label - 1) + rng.randn(EVAL_SIZE))
    fpr, tpr, _ = skm.roc_curve(label, prob)
    fnr = 1 - tpr
    return {
        'acc': float(((prob > 0.5).astype(int) == label).mean()),
        'auc': float(skm.auc(fpr, tpr)),
        'eer': float(fpr[np.nanargmin(np.abs(fnr - fpr))]),
        'ap': float(skm.average_precision_score(label, prob)),
        'video_auc': float(skm.auc(fpr, tpr)),
        'pred': prob,
        'label': label,
    }


def generate(sink, rng):
    config = {
        'model_name': 'xception', 'train_dataset': [DATASET], 'test_dataset': [DATASET],
        'nEpochs': EPOCHS, 'train_batchSize': 8, 'resolution': 256,
    }
    optimizer = FakeOptimizer()
    best_auc = -1.0
    for epoch in range(EPOCHS):
        sink.run_start(config, STEPS_PER_EPOCH)
        for it in range(0, STEPS_PER_EPOCH, EVERY):
            step = epoch * STEPS_PER_EPOCH + it
            loss = 0.69 * np.exp(-step / 350.0) + 0.08 + rng.randn() * 0.02
            acc = float(np.clip(1.0 - 0.7 * loss + rng.randn() * 0.02, 0.4, 0.99))
            auc = float(np.clip(1.0 - 0.45 * loss + rng.randn() * 0.015, 0.5, 0.995))
            sink.train(epoch, step, optimizer,
                       {'overall': loss, 'cls': loss * 0.95}, {'acc': acc, 'auc': auc})
        step = (epoch + 1) * STEPS_PER_EPOCH - 1
        result = eval_metrics(rng, separation=0.6 + 0.7 * epoch)
        is_best = result['auc'] > best_auc
        best_auc = max(best_auc, result['auc'])
        names = [f'synthetic/img_{i:04d}.png' for i in range(EVAL_SIZE)]
        sink.samples(DATASET, step, names, result)
        sink.test(epoch, step, DATASET, result, is_best)
        sink.test(epoch, step, 'avg', {k: result[k] for k in ('acc', 'auc', 'eer', 'ap', 'video_auc')}, is_best)
    sink.close()


def finalize(log_path):
    """Deterministic timestamps, plus the synthetic marker on run_start."""
    with open(log_path, encoding='utf-8') as fh:
        events = [json.loads(line) for line in fh if line.strip()]
    for i, event in enumerate(events):
        event['ts'] = round(BASE_TS + i * TS_GAP, 3)
        if event['type'] == 'run_start':
            event['synthetic'] = True
    with open(log_path, 'w', encoding='utf-8') as fh:
        for event in events:
            fh.write(json.dumps(event, separators=(',', ':')) + '\n')


def main():
    rng = np.random.RandomState(7)
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = os.path.join(tmp, RUN_ID)
        generate(JsonlSink(run_dir, every=EVERY), rng)
        finalize(os.path.join(run_dir, 'metrics.jsonl'))
        if os.path.isdir(OUT_DIR):
            shutil.rmtree(OUT_DIR)
        shutil.copytree(run_dir, OUT_DIR)
    print(f'wrote {OUT_DIR}')


if __name__ == '__main__':
    main()
