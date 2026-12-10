"""Unit tests for training/dashboard_sink.py. Run from the repo root:

    python -m unittest discover -s training/tests -v
"""
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dashboard_sink import JsonlSink, create_sink  # noqa: E402


def read_events(log_dir):
    with open(os.path.join(log_dir, 'metrics.jsonl'), encoding='utf-8') as fh:
        return [json.loads(line) for line in fh if line.strip()]


class FakeOptimizer:
    param_groups = [{'lr': 0.0002}]


class FakeTensor:
    """Duck-typed stand-in for a torch scalar tensor."""
    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


class FakeLogger:
    def __init__(self):
        self.warnings = []

    def warning(self, message):
        self.warnings.append(message)


class SinkTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.log_dir = os.path.join(self._tmp.name, 'xception_2026-01-01-00-00-00')

    def make(self, **kw):
        sink = JsonlSink(self.log_dir, **kw)
        self.addCleanup(sink.close)
        return sink


class DisabledTests(SinkTestBase):
    def test_every_zero_creates_nothing(self):
        sink = JsonlSink(self.log_dir, every=0)
        self.assertFalse(sink.enabled)
        self.assertFalse(sink.should_log(0))
        sink.train(0, 0, FakeOptimizer(), {'overall': 1.0}, {})
        self.assertFalse(os.path.exists(self.log_dir))

    def test_create_sink_respects_config_and_rank(self):
        self.assertFalse(create_sink({'dashboard_every': 0}, self.log_dir).enabled)
        self.assertFalse(create_sink({'local_rank': 1}, self.log_dir).enabled)
        sink = create_sink({}, self.log_dir)
        self.addCleanup(sink.close)
        self.assertTrue(sink.enabled)
        self.assertEqual(sink.every, 20)


class TrainEventTests(SinkTestBase):
    def test_cadence(self):
        sink = self.make(every=20)
        self.assertTrue(sink.should_log(0))
        self.assertFalse(sink.should_log(19))
        self.assertTrue(sink.should_log(40))

    def test_run_start_is_idempotent_and_run_id_is_dir_name(self):
        sink = self.make()
        cfg = {'model_name': 'xception', 'train_dataset': ['RealFake140k'], 'nEpochs': 10,
               'train_batchSize': 8, 'resolution': 256}
        sink.run_start(cfg, 1000)
        sink.run_start(cfg, 1000)
        events = read_events(self.log_dir)
        self.assertEqual([e['type'] for e in events], ['run_start'])
        self.assertEqual(events[0]['run_id'], 'xception_2026-01-01-00-00-00')
        self.assertEqual(events[0]['steps_per_epoch'], 1000)
        self.assertEqual(events[0]['v'], 1)

    def test_train_event_shape_and_non_finite_become_null(self):
        sink = self.make()
        sink.train(1, 40, FakeOptimizer(),
                   {'overall': FakeTensor(0.5), 'cls': np.float32(0.25), 'bad': float('nan')},
                   {'acc': 0.75, 'auc': float('inf'), 'multi': FakeTensor(None)})
        (event,) = read_events(self.log_dir)
        self.assertEqual((event['type'], event['epoch'], event['step']), ('train', 1, 40))
        self.assertAlmostEqual(event['lr'], 0.0002)
        self.assertEqual(event['loss']['overall'], 0.5)
        self.assertEqual(event['loss']['cls'], 0.25)
        self.assertIsNone(event['loss']['bad'])
        self.assertEqual(event['metric']['acc'], 0.75)
        self.assertIsNone(event['metric']['auc'])
        self.assertIsNone(event['metric']['multi'])

    def test_missing_lr_is_null_not_error(self):
        sink = self.make()
        sink.train(0, 0, object(), {'overall': 1.0}, {})
        (event,) = read_events(self.log_dir)
        self.assertIsNone(event['lr'])


class TestEventTests(SinkTestBase):
    def metrics(self, prob, label):
        prob, label = np.array(prob, float), np.array(label)
        return {'acc': 0.5, 'auc': 0.9, 'eer': 0.1, 'ap': 0.8, 'video_auc': 0.9,
                'pred': prob, 'label': label}

    def test_confusion_roc_and_per_class_accuracy(self):
        sink = self.make()
        # tp=2 fn=1 tn=2 fp=1
        sink.test(0, 100, 'RealFake140k',
                  self.metrics([0.9, 0.8, 0.2, 0.1, 0.3, 0.7], [1, 1, 1, 0, 0, 0]), True)
        (event,) = read_events(self.log_dir)
        self.assertEqual(event['type'], 'test')
        self.assertTrue(event['is_best'])
        self.assertEqual(event['confusion'], {'tn': 2, 'fp': 1, 'fn': 1, 'tp': 2})
        self.assertAlmostEqual(event['acc_real'], 2 / 3)
        self.assertAlmostEqual(event['acc_fake'], 2 / 3)
        self.assertEqual(event['roc']['fpr'][0], 0.0)
        self.assertEqual(event['roc']['tpr'][-1], 1.0)
        self.assertEqual(len(event['roc']['fpr']), len(event['roc']['tpr']))

    def test_roc_is_downsampled(self):
        rng = np.random.RandomState(0)
        label = rng.randint(0, 2, 5000)
        prob = np.clip(label * 0.3 + rng.rand(5000) * 0.7, 0, 1)
        sink = self.make()
        sink.test(0, 1, 'big', self.metrics(prob, label), False)
        (event,) = read_events(self.log_dir)
        self.assertLessEqual(len(event['roc']['fpr']), 200)
        self.assertEqual(event['roc']['fpr'][-1], 1.0)

    def test_single_class_has_no_roc(self):
        sink = self.make()
        sink.test(0, 1, 'one', self.metrics([0.9, 0.8], [1, 1]), False)
        (event,) = read_events(self.log_dir)
        self.assertNotIn('roc', event)
        self.assertIsNone(event['acc_real'])

    def test_avg_entry_without_predictions(self):
        sink = self.make()
        sink.test(2, 300, 'avg', {'acc': 0.8, 'auc': 0.9, 'eer': 0.2, 'ap': 0.9,
                                  'video_auc': 0.9, 'dataset_dict': {'a': 0.9}}, True)
        (event,) = read_events(self.log_dir)
        self.assertEqual(event['dataset'], 'avg')
        self.assertNotIn('confusion', event)
        self.assertNotIn('dataset_dict', event)


class SamplesTests(SinkTestBase):
    def test_writes_balanced_confident_and_hard_samples(self):
        rng = np.random.RandomState(1)
        n = 400
        label = rng.randint(0, 2, n)
        prob = np.clip(label * 0.6 + 0.2 + rng.randn(n) * 0.25, 0, 1)
        names = [f'/data/img_{i}.png' for i in range(n)]
        sink = self.make()
        sink.samples('Real/Fake 140k', 7, names, {'pred': prob, 'label': label})
        sink.test(0, 7, 'Real/Fake 140k', {'pred': prob, 'label': label}, True)
        path = os.path.join(self.log_dir, 'samples_Real_Fake_140k.json')
        with open(path, encoding='utf-8') as fh:
            payload = json.load(fh)
        self.assertEqual(payload['dataset'], 'Real/Fake 140k')
        samples = payload['samples']
        self.assertLessEqual(len(samples), 48)
        self.assertEqual(len({s['id'] for s in samples}), len(samples))
        self.assertTrue(all(s['id'].startswith('Real_Fake_140k-') for s in samples))
        self.assertTrue(any(s['correct'] for s in samples))
        self.assertTrue(any(not s['correct'] for s in samples))
        self.assertFalse(os.path.exists(path + '.tmp'))

    def test_video_level_names_are_skipped(self):
        sink = self.make()
        sink.samples('vid', 1, [['f1', 'f2']], {'pred': np.array([0.5]), 'label': np.array([1])})
        self.assertFalse(os.path.exists(os.path.join(self.log_dir, 'samples_vid.json')))

    def test_length_mismatch_is_skipped_and_sink_stays_alive(self):
        sink = self.make()
        sink.samples('bad', 1, ['a', 'b'], {'pred': np.array([0.5]), 'label': np.array([1])})
        self.assertFalse(os.path.exists(os.path.join(self.log_dir, 'samples_bad.json')))
        self.assertTrue(sink.enabled)

    def test_unwritable_samples_do_not_disable_metrics(self):
        sink = self.make()
        os.makedirs(os.path.join(self.log_dir, 'samples_x.json'))  # a directory blocks os.replace
        metric = {'pred': np.array([0.9, 0.1]), 'label': np.array([1, 0])}
        sink.samples('x', 1, ['a', 'b'], metric)
        sink.test(0, 1, 'x', metric, True)
        self.assertTrue(sink.enabled)


class ReviewFixTests(SinkTestBase):
    def test_epochs_matches_the_repo_loop_which_runs_one_extra(self):
        sink = self.make()
        sink.run_start({'model_name': 'x', 'nEpochs': 10}, 500)
        self.assertEqual(read_events(self.log_dir)[0]['epochs'], 11)

    def test_blank_or_bad_cadence_never_stops_training(self):
        for bad in (None, 'off', [1]):
            sink = create_sink({'dashboard_every': bad}, self.log_dir)
            self.addCleanup(sink.close)
            self.assertEqual(sink.every, 20, repr(bad))

    def test_normal_close_logs_no_warning(self):
        logger = FakeLogger()
        sink = self.make(logger=logger)
        sink.close()
        self.assertEqual(logger.warnings, [])

    def test_uncaught_error_is_recorded_in_run_end(self):
        previous = sys.excepthook
        self.addCleanup(setattr, sys, 'excepthook', previous)
        seen = []
        sys.excepthook = lambda *a: seen.append(a[0])
        sink = self.make()
        sys.excepthook(ValueError, ValueError('All-NaN slice encountered'), None)
        sink.close()
        end = read_events(self.log_dir)[-1]
        self.assertEqual(end['status'], 'failed')
        self.assertIn('All-NaN', end['error'])
        self.assertEqual(seen, [ValueError], 'the previous hook still runs')

    def test_ctrl_c_is_recorded_as_interrupted(self):
        previous = sys.excepthook
        self.addCleanup(setattr, sys, 'excepthook', previous)
        sys.excepthook = lambda *a: None
        sink = self.make()
        sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
        sink.close()
        self.assertEqual(read_events(self.log_dir)[-1]['status'], 'interrupted')

    def test_samples_follow_the_best_evaluation(self):
        sink = self.make()
        path = os.path.join(self.log_dir, 'samples_D.json')

        def evaluate(step, probs, is_best):
            metric = {'pred': np.array(probs), 'label': np.array([1, 0]), 'auc': 0.5}
            sink.samples('D', step, ['a.png', 'b.png'], metric)
            sink.test(0, step, 'D', metric, is_best)
            with open(path, encoding='utf-8') as fh:
                return json.load(fh)['step']

        self.assertEqual(evaluate(10, [0.9, 0.1], True), 10)
        self.assertEqual(evaluate(20, [0.2, 0.8], False), 10, 'a worse model must not replace them')
        self.assertEqual(evaluate(30, [0.9, 0.1], True), 30)


class FakeDataset:
    """Same surface as DeepfakeAbstractBaseDataset in test mode."""
    def __init__(self, labels):
        import torch
        self._torch = torch
        kind = lambda l: 'fake' if l else 'real'
        self.data_dict = {'image': [f'D/{kind(l)}/frames/v{i}/0.png' for i, l in enumerate(labels)],
                          'label': list(labels)}

    def __len__(self):
        return len(self.data_dict['label'])

    def __getitem__(self, i):
        torch = self._torch
        image = torch.full((3, 4, 4), i / 10.0) + torch.arange(3).view(3, 1, 1) * 0.1
        return image, self.data_dict['label'][i], None, None

    @staticmethod
    def collate_fn(batch):
        import torch
        images, labels, _, _ = zip(*batch)
        return {'image': torch.stack(images), 'label': torch.LongTensor(labels), 'landmark': None, 'mask': None}


def make_model(torch):
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Module()
            self.backbone.conv = torch.nn.Conv2d(3, 5, 1)
            self.backbone.last_linear = torch.nn.Linear(5, 2)

        def forward(self, data_dict, inference=False):
            feat = self.backbone.conv(data_dict['image'])          # pre-ReLU, like Xception.features
            logits = self.backbone.last_linear(torch.relu(feat).mean(dim=(2, 3)))
            return {'prob': torch.softmax(logits, dim=1)[:, 1], 'feat': feat, 'cls': logits}

    torch.manual_seed(0)
    return Net()


class ProbeTests(SinkTestBase):
    def setUp(self):
        super().setUp()
        try:
            import torch
        except ImportError:
            self.skipTest('torch is not installed')
        self.torch = torch
        self.model = make_model(torch)
        self.dataset = FakeDataset([0, 1] * 20)

    def probes(self, log_dir=None):
        return [e for e in read_events(log_dir or self.log_dir) if e['type'] == 'probe']

    def test_indices_are_balanced_deterministic_and_non_zero_means_fake(self):
        from dashboard_sink import pick_probe_indices
        labels = [0] * 30 + [2] * 30
        idx = pick_probe_indices(labels)
        self.assertEqual(len(idx), 12)
        self.assertEqual(sum(1 for i in idx if labels[i] != 0), 6)
        self.assertEqual(idx, pick_probe_indices(labels))
        self.assertEqual(len(pick_probe_indices([0, 0, 1])), 3)
        self.assertEqual(pick_probe_indices([]), [])

    def test_grid_cells_add_up_to_the_models_own_answer(self):
        from dashboard_sink import evidence_grids
        torch = self.torch
        feat = torch.randn(3, 5, 4, 4)
        head = self.model.backbone.last_linear
        grids, bias = evidence_grids(torch.relu(feat), head.weight, head.bias)
        want = torch.softmax(head(torch.relu(feat).mean(dim=(2, 3))), dim=1)[:, 1]
        self.assertEqual(tuple(grids.shape), (3, 4, 4))
        self.assertTrue(torch.allclose(torch.sigmoid(grids.sum(dim=(1, 2)) + bias), want, atol=1e-5))

    def test_probe_event_and_the_fixed_picture_set(self):
        sink = self.make()
        sink.probe(0, 10, 'D', self.model, self.dataset)
        sink.probe(1, 20, 'D', self.model, self.dataset)
        probes = self.probes()
        self.assertEqual([p['step'] for p in probes], [10, 20])
        first = probes[0]
        self.assertEqual(len(first['items']), 12)
        self.assertEqual(len(first['items'][0]['grid']), 4)
        self.assertEqual([i['id'] for i in first['items']], [i['id'] for i in probes[1]['items']])
        with open(os.path.join(self.log_dir, 'samples_probe.json'), encoding='utf-8') as fh:
            samples = json.load(fh)['samples']
        self.assertEqual([s['id'] for s in samples], [i['id'] for i in first['items']])
        self.assertEqual(sum(s['label'] for s in samples), 6)
        self.assertTrue(all(s['path'].startswith('D/') for s in samples))
        for item in first['items']:
            logit = sum(sum(row) for row in item['grid']) + first['bias']
            self.assertAlmostEqual(1 / (1 + math.exp(-logit)), item['prob'], places=3)

    def test_probe_leaves_the_model_in_the_mode_it_was_in(self):
        sink = self.make()
        self.model.train()
        sink.probe(0, 1, 'D', self.model, self.dataset)
        self.assertTrue(self.model.training)
        self.model.eval()
        sink.probe(0, 2, 'D', self.model, self.dataset)
        self.assertFalse(self.model.training)

    def test_only_the_first_test_dataset_is_probed(self):
        sink = self.make()
        sink.probe(0, 1, 'D', self.model, self.dataset)
        sink.probe(0, 1, 'E', self.model, self.dataset)
        self.assertEqual(len(self.probes()), 1)

    def test_ddp_wrapper_is_unwrapped(self):
        sink = self.make()
        wrapper = self.torch.nn.Module()
        wrapper.module = self.model
        wrapper.parameters = self.model.parameters
        sink.probe(0, 1, 'D', wrapper, self.dataset)
        self.assertEqual(len(self.probes()), 1)

    def test_a_model_without_a_linear_head_is_skipped_quietly(self):
        logger = FakeLogger()
        sink = self.make(logger=logger)
        sink.probe(0, 1, 'D', self.torch.nn.Linear(2, 2), self.dataset)
        self.assertEqual(self.probes(), [])
        self.assertFalse(os.path.exists(os.path.join(self.log_dir, 'samples_probe.json')))
        self.assertEqual(logger.warnings, [])

    def test_a_failing_probe_never_takes_the_metric_feed_down(self):
        logger = FakeLogger()
        sink = self.make(logger=logger)

        class Broken(FakeDataset):
            def __getitem__(self, i):
                raise OSError('disk')

        sink.probe(0, 1, 'D', self.model, Broken([0, 1] * 20))
        self.assertTrue(sink.enabled)
        self.assertTrue(any('probe' in w for w in logger.warnings))
        sink.train(0, 2, FakeOptimizer(), {'overall': 1.0}, {})
        self.assertEqual(read_events(self.log_dir)[-1]['type'], 'train')

    def test_video_level_datasets_are_skipped(self):
        sink = self.make()
        dataset = FakeDataset([0, 1] * 5)
        dataset.data_dict['image'] = [['a.png', 'b.png']] * 10
        sink.probe(0, 1, 'D', self.model, dataset)
        self.assertEqual(self.probes(), [])

    def test_disabled_sink_does_not_touch_the_model(self):
        sink = JsonlSink(self.log_dir, every=0)
        sink.probe(0, 1, 'D', object(), object())  # would raise if it did


class RobustnessTests(SinkTestBase):
    def test_write_failure_disables_sink_without_raising(self):
        sink = self.make()
        sink._fh.close()  # simulate a disk/handle failure under the hood
        sink.train(0, 0, FakeOptimizer(), {'overall': 1.0}, {})  # must not raise
        self.assertFalse(sink.enabled)
        sink.train(0, 1, FakeOptimizer(), {'overall': 1.0}, {})  # still a no-op

    def test_close_writes_run_end_once(self):
        sink = self.make()
        sink.train(0, 0, FakeOptimizer(), {'overall': 1.0}, {})
        sink.close()
        sink.close()
        types = [e['type'] for e in read_events(self.log_dir)]
        self.assertEqual(types, ['train', 'run_end'])

    def test_every_line_is_complete_json_ending_in_newline(self):
        sink = self.make()
        for i in range(5):
            sink.train(0, i, FakeOptimizer(), {'overall': float(i)}, {})
        with open(os.path.join(self.log_dir, 'metrics.jsonl'), 'rb') as fh:
            raw = fh.read()
        self.assertTrue(raw.endswith(b'\n'))
        self.assertEqual(len(raw.splitlines()), 5)


if __name__ == '__main__':
    unittest.main()
