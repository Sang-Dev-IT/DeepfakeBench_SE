"""Append-only JSONL metrics feed for the Rust dashboard (see dashboard/).

The trainer calls into a ``JsonlSink`` at a few fixed points. Everything here is
best-effort: a failure inside the sink disables it and logs one warning, it never
raises into the training loop.

Output, inside the trainer's ``log_dir``:
  metrics.jsonl              one JSON event per line (schema v1, see EVENT TYPES)
  samples_<dataset>.json     image samples from the best evaluation, for the results grid
samples_probe.json         the fixed pictures behind the probe events

EVENT TYPES (every event also carries ``v``, ``run_id`` and ``ts``):
  run_start  model, train_dataset, test_dataset, epochs, steps_per_epoch, batch_size
  train      epoch, step, lr, loss{...}, metric{...}          (per-batch values)
  test       dataset, epoch, step, acc/auc/eer/ap/video_auc, acc_real, acc_fake,
             is_best, roc{fpr,tpr}, confusion{tn,fp,fn,tp}
  probe      dataset, epoch, step, bias, items[{id, prob, grid}]  (same pictures every time)
  run_end    status: exited | failed | interrupted, error      (written via atexit)

Config: ``dashboard_every`` (default 20) is the train-event cadence in iterations;
set it to 0 to disable the sink entirely. Only rank 0 writes.
"""
import atexit
import json
import math
import os
import re
import sys
import time

import numpy as np

SCHEMA_VERSION = 1
METRICS_FILE = 'metrics.jsonl'
DEFAULT_EVERY = 20
MAX_ROC_POINTS = 200
PROBE_PER_CLASS = 6    # fixed pictures scored at every evaluation: 6 real + 6 fake
SAMPLES_PER_GROUP = 12  # per (label, correct/incorrect) group -> up to 48 samples


def _num(value):
    """Convert tensors/numpy/python numbers to a finite float, else None."""
    if value is None:
        return None
    try:
        if hasattr(value, 'item'):
            value = value.item()
        value = float(value)
    except (TypeError, ValueError, RuntimeError):
        return None
    return value if math.isfinite(value) else None


def _num_dict(values):
    return {str(k): _num(v) for k, v in (values or {}).items()}


def round_rows(rows):
    return [[round(float(v), 4) for v in row] for row in rows]


def pick_probe_indices(labels, per_class=PROBE_PER_CLASS, seed=0):
    """Fixed, reproducible picks: reals first, then fakes. Any non-zero label counts as fake."""
    labels = (np.asarray(labels) != 0).astype(int)
    rng = np.random.RandomState(seed)
    chosen = []
    for cls in (0, 1):
        pool = np.where(labels == cls)[0]
        take = min(per_class, len(pool))
        if take:
            chosen.extend(sorted(int(i) for i in rng.choice(pool, take, replace=False)))
    return chosen


def evidence_grids(activations, weight, bias):
    """Per-cell contribution to "fake rather than real" for a mean-pool + Linear head.

    activations: [B, C, H, W] after ReLU. Cells plus the bias add up to the model's
    logit_fake - logit_real, so sigmoid(sum + bias) is its probability of fake.
    """
    diff = weight[1] - weight[0]
    height, width = activations.shape[-2:]
    grids = (diff[None, :, None, None] * activations).sum(dim=1) / (height * width)
    return grids, float((bias[1] - bias[0]).detach())


def _linear_head(net):
    import torch
    head = getattr(getattr(net, 'backbone', None), 'last_linear', None)
    if isinstance(head, torch.nn.Sequential):
        head = head[-1]
    return head if isinstance(head, torch.nn.Linear) and head.out_features == 2 else None


def _safe_name(name):
    return re.sub(r'[^A-Za-z0-9._-]', '_', str(name))


def _downsample(fpr, tpr, limit):
    if len(fpr) <= limit:
        idx = np.arange(len(fpr))
    else:
        idx = np.unique(np.linspace(0, len(fpr) - 1, limit).astype(int))
    return [round(float(x), 5) for x in fpr[idx]], [round(float(x), 5) for x in tpr[idx]]


class JsonlSink(object):
    def __init__(self, log_dir, every=DEFAULT_EVERY, logger=None):
        self.log_dir = log_dir
        self.run_id = os.path.basename(os.path.normpath(log_dir))
        self.every = int(every)
        self._logger = logger
        self._fh = None
        self._started = False
        self._status = 'exited'
        self._error = None
        self._pending = {}  # dataset -> (path, payload) until we know it was the best
        self._probe_dataset = None
        self._probe_idx = None
        if self.every <= 0:
            return
        try:
            os.makedirs(log_dir, exist_ok=True)
            # line-buffered so a tailing reader sees each event as soon as it is complete
            self._fh = open(os.path.join(log_dir, METRICS_FILE), 'a', encoding='utf-8', buffering=1)
            atexit.register(self.close)
            self._watch_for_crash()
        except OSError as exc:
            self._disable(exc)

    # ---- plumbing -------------------------------------------------------
    def _watch_for_crash(self):
        """atexit cannot see why the process ends; the excepthook (which runs first) can."""
        previous = sys.excepthook

        def hook(exc_type, exc, traceback):
            if issubclass(exc_type, KeyboardInterrupt):
                self._status = 'interrupted'
            else:
                self._status = 'failed'
                self._error = f'{exc_type.__name__}: {exc}'[:300]
            previous(exc_type, exc, traceback)

        sys.excepthook = hook

    @property
    def enabled(self):
        return self._fh is not None

    def _disable(self, exc):
        if self._logger is not None:
            self._logger.warning(f'dashboard sink disabled: {exc!r}')
        fh, self._fh = self._fh, None
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass

    def _emit(self, event):
        if self._fh is None:
            return
        try:
            record = {'v': SCHEMA_VERSION, 'run_id': self.run_id, 'ts': round(time.time(), 3)}
            record.update(event)
            self._fh.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
            self._fh.flush()
        except Exception as exc:  # never break training
            self._disable(exc)

    def close(self):
        if self._fh is None:
            return
        event = {'type': 'run_end', 'status': self._status}
        if self._error:
            event['error'] = self._error
        self._emit(event)
        fh, self._fh = self._fh, None  # a normal shutdown, so no warning
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass

    # ---- events ---------------------------------------------------------
    def should_log(self, iteration):
        return self._fh is not None and iteration % self.every == 0

    def run_start(self, config, steps_per_epoch):
        if self._started or self._fh is None:
            return
        self._started = True
        self._emit({
            'type': 'run_start',
            'model': config.get('model_name'),
            'train_dataset': list(config.get('train_dataset') or []),
            'test_dataset': list(config.get('test_dataset') or []),
            # train.py loops over range(start_epoch, nEpochs + 1)
            'epochs': config['nEpochs'] + 1 if isinstance(config.get('nEpochs'), int) else None,
            'steps_per_epoch': int(steps_per_epoch),
            'batch_size': config.get('train_batchSize'),
            'resolution': config.get('resolution'),
        })

    def train(self, epoch, step, optimizer, losses, metrics):
        if self._fh is None:
            return
        try:
            lr = _num(optimizer.param_groups[0]['lr'])
        except Exception:
            lr = None
        self._emit({
            'type': 'train',
            'epoch': int(epoch),
            'step': int(step),
            'lr': lr,
            'loss': _num_dict(losses),
            'metric': _num_dict(metrics),
        })

    def test(self, epoch, step, dataset, metric_one_dataset, is_best):
        if self._fh is None:
            return
        try:
            event = {
                'type': 'test',
                'dataset': str(dataset),
                'epoch': int(epoch),
                'step': int(step),
                'is_best': bool(is_best),
            }
            for name in ('acc', 'auc', 'eer', 'ap', 'video_auc'):
                if name in metric_one_dataset:
                    event[name] = _num(metric_one_dataset[name])
            prob, label = metric_one_dataset.get('pred'), metric_one_dataset.get('label')
            if prob is not None and label is not None:
                event.update(self._curve_fields(np.asarray(prob, dtype=float).ravel(),
                                                np.asarray(label).astype(int).ravel()))
        except Exception as exc:
            self._disable(exc)
            return
        self._emit(event)
        self._write_samples(str(dataset), bool(is_best))

    def _write_samples(self, dataset, is_best):
        """Keep the samples of the best evaluation: they must match its curves and checkpoint."""
        pending = self._pending.pop(dataset, None)
        if pending is None:
            return
        path, payload = pending
        if not is_best and os.path.exists(path):
            return
        try:
            tmp = path + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as fh:
                json.dump(payload, fh, allow_nan=False)
            os.replace(tmp, path)  # atomic: a reader never sees a half-written file
        except Exception as exc:  # samples are optional: keep the metric feed alive
            if self._logger is not None:
                self._logger.warning(f'dashboard samples skipped for {dataset}: {exc!r}')

    @staticmethod
    def _curve_fields(prob, label):
        from sklearn import metrics  # local import: keeps module import cheap
        out = {}
        pred_cls = (prob > 0.5).astype(int)
        tp = int(((pred_cls == 1) & (label == 1)).sum())
        tn = int(((pred_cls == 0) & (label == 0)).sum())
        fp = int(((pred_cls == 1) & (label == 0)).sum())
        fn = int(((pred_cls == 0) & (label == 1)).sum())
        out['confusion'] = {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}
        out['acc_real'] = tn / (tn + fp) if (tn + fp) else None
        out['acc_fake'] = tp / (tp + fn) if (tp + fn) else None
        if len(np.unique(label)) == 2:
            fpr, tpr, _ = metrics.roc_curve(label, prob, pos_label=1)
            out['roc'] = dict(zip(('fpr', 'tpr'), _downsample(fpr, tpr, MAX_ROC_POINTS)))
        return out

    def probe(self, epoch, step, dataset_name, model, dataset):
        """Score the same pictures again and record where the model looks, to show it learning.

        Costs one forward pass of about a dozen images. Skipped for video-level datasets
        and for models that do not end in `mean-pool -> Linear(2)`.
        """
        if self._fh is None:
            return
        if self._probe_dataset not in (None, str(dataset_name)):
            return
        try:
            import torch
            net = getattr(model, 'module', model)  # unwrap DistributedDataParallel
            head = _linear_head(net)
            names = dataset.data_dict['image']
            if head is None or len(names) == 0 or not isinstance(names[0], str):
                return
            labels = (np.asarray(dataset.data_dict['label']) != 0).astype(int)
            if self._probe_idx is None:
                self._probe_idx = pick_probe_indices(labels)
            idx = self._probe_idx
            if not idx:
                return
            batch = dataset.collate_fn([dataset[i] for i in idx])
            device = next(net.parameters()).device
            was_training = net.training
            net.eval()
            try:
                with torch.no_grad():
                    out = net({'image': batch['image'].to(device), 'label': batch['label'].to(device)}, inference=True)
            finally:
                net.train(was_training)
            feat = out.get('feat')
            if feat is None or feat.dim() != 4:
                return
            with torch.no_grad():
                grids, bias = evidence_grids(torch.relu(feat), head.weight, head.bias)
            probs = out['prob'].reshape(-1).tolist()
            first = self._probe_dataset is None
            self._probe_dataset = str(dataset_name)
            if first:
                self._write_probe_set(idx, names, labels, probs)
            self._emit({
                'type': 'probe',
                'dataset': str(dataset_name),
                'epoch': int(epoch),
                'step': int(step),
                'bias': round(bias, 4),
                'items': [{'id': f'probe-{n}', 'prob': round(float(p), 4), 'grid': round_rows(grids[n].tolist())}
                          for n, p in enumerate(probs)],
            })
        except Exception as exc:  # the probe is optional: keep the metric feed alive
            if self._logger is not None:
                self._logger.warning(f'dashboard probe skipped: {exc!r}')

    def _write_probe_set(self, idx, names, labels, probs):
        samples = [{
            'id': f'probe-{n}',
            'path': names[i],
            'label': int(labels[i]),
            'prob': round(float(probs[n]), 4),
            'correct': bool((probs[n] > 0.5) == bool(labels[i])),
        } for n, i in enumerate(idx)]
        payload = {'v': SCHEMA_VERSION, 'run_id': self.run_id, 'dataset': 'probe', 'step': 0, 'samples': samples}
        path = os.path.join(self.log_dir, 'samples_probe.json')
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(payload, fh, allow_nan=False)
        os.replace(tmp, path)

    def samples(self, dataset, step, img_names, metric_one_dataset):
        """Pick the most confident correct and wrong predictions; written by `test` if best."""
        if self._fh is None:
            return
        try:
            prob, label = metric_one_dataset.get('pred'), metric_one_dataset.get('label')
            if prob is None or label is None or len(img_names) == 0 or not isinstance(img_names[0], str):
                return  # video-level datasets list frames per video; skip those
            prob = np.asarray(prob, dtype=float).ravel()
            label = np.asarray(label).astype(int).ravel()
            if not (len(img_names) == len(prob) == len(label)):
                return
            correct = (prob > 0.5).astype(int) == label
            confidence = np.abs(prob - 0.5)
            picked = []
            for lab in (0, 1):
                for is_correct in (True, False):
                    idx = np.where((label == lab) & (correct == is_correct))[0]
                    idx = idx[np.argsort(-confidence[idx])][:SAMPLES_PER_GROUP]
                    picked.extend(int(i) for i in idx)
            safe = _safe_name(dataset)
            payload = {
                'v': SCHEMA_VERSION,
                'run_id': self.run_id,
                'dataset': str(dataset),
                'step': int(step),
                'samples': [{
                    'id': f'{safe}-{i}',
                    'path': img_names[i],
                    'label': int(label[i]),
                    'prob': round(float(prob[i]), 4),
                    'correct': bool(correct[i]),
                } for i in picked],
            }
            self._pending[str(dataset)] = (os.path.join(self.log_dir, f'samples_{safe}.json'), payload)
        except Exception as exc:  # samples are optional: keep the metric feed alive
            if self._logger is not None:
                self._logger.warning(f'dashboard samples skipped for {dataset}: {exc!r}')


def create_sink(config, log_dir, logger=None):
    """Sink for this process; disabled (no-op) unless enabled and rank 0."""
    try:
        every = int(config.get('dashboard_every', DEFAULT_EVERY))
    except (TypeError, ValueError):
        if logger is not None:
            logger.warning(f'dashboard_every is not a number, using {DEFAULT_EVERY}')
        every = DEFAULT_EVERY
    if config.get('local_rank', 0) != 0:
        every = 0
    return JsonlSink(log_dir, every=every, logger=logger)
