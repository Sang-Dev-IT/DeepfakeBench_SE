"""Tests for the sidecar's preprocessing and HTTP layer (no torch needed).

    python -m unittest discover -s dashboard/sidecar -v
"""
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import server  # noqa: E402


def png(height=10, width=12, bgr=(0, 0, 255)):
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = bgr
    return cv2.imencode('.png', img)[1].tobytes()


class FakeModel:
    run, resolution, mean, std = 'xception_demo', 8, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]

    def __init__(self, prob, evidence=None):
        self.prob, self.seen, self.evidence = prob, None, evidence

    def predict(self, chw):
        self.seen = chw
        if self.prob is None:
            raise RuntimeError('boom')
        return self.prob, self.evidence


class PreprocessTests(unittest.TestCase):
    def test_converts_to_rgb_resizes_and_normalises(self):
        chw = server.preprocess(png(bgr=(0, 0, 255)), 8, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        self.assertEqual(chw.shape, (3, 8, 8))
        self.assertEqual(chw.dtype, np.float32)
        np.testing.assert_allclose(chw[0], 1.0)   # red channel first
        np.testing.assert_allclose(chw[1], -1.0)
        np.testing.assert_allclose(chw[2], -1.0)

    def test_rejects_non_images(self):
        with self.assertRaises(server.BadImage):
            server.preprocess(b'<svg/>', 8, [0, 0, 0], [1, 1, 1])


class EvidenceMapTests(unittest.TestCase):
    """The map must be exact: its cells plus the bias add up to the model's own logit."""

    def test_cells_add_up_to_the_models_fake_vs_real_logit(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch is not installed')
        torch.manual_seed(0)
        features = torch.randn(1, 16, 8, 8) * 2          # what the backbone emits
        head = torch.nn.Linear(16, 2)
        pooled = torch.relu(features).mean(dim=(2, 3))
        want = torch.softmax(head(pooled), dim=1)[0, 1].item()

        grid, bias = server.evidence_grid(torch.relu(features)[0], head.weight, head.bias)

        self.assertEqual(tuple(grid.shape), (8, 8))
        got = torch.sigmoid(grid.sum() + bias).item()
        self.assertAlmostEqual(got, want, places=5)

    def test_ucf_cells_add_up_and_predict_a_change_in_one_cell(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch is not installed')
        torch.manual_seed(0)
        fmap = torch.randn(16, 8, 8)                     # what UCF's head_sha pools
        mlp = torch.nn.Sequential(torch.nn.Linear(16, 12), torch.nn.LeakyReLU(), torch.nn.Linear(12, 2))
        diff = lambda m: (lambda o: (o[1] - o[0]).item())(mlp(m.mean(dim=(1, 2)).unsqueeze(0))[0])

        grid, bias = server.mlp_evidence(torch, fmap, mlp)

        self.assertEqual(tuple(grid.shape), (8, 8))
        self.assertAlmostEqual((grid.sum() + bias).item(), diff(fmap), places=5)
        # A small change in one cell moves the logit by that cell's share, as the map says.
        nudged = fmap.clone()
        nudged[:, 3, 5] *= 1.01
        self.assertAlmostEqual(diff(nudged) - diff(fmap), grid[3, 5].item() * 0.01, places=5)

    def test_round_trip_through_json_keeps_the_shape(self):
        rows = server.round_rows([[0.123456, -1.0], [2.0, 0.0]])
        self.assertEqual(rows, [[0.1235, -1.0], [2.0, 0.0]])


class SafetyTests(unittest.TestCase):
    def test_oversized_dimensions_are_refused_before_decoding(self):
        buffer = io.BytesIO()
        Image.new('L', (8000, 8000)).save(buffer, format='PNG')  # 64 MP, a few KB on disk
        data = buffer.getvalue()
        self.assertLess(len(data), server.MAX_BYTES)
        with mock.patch.object(server.cv2, 'imdecode', side_effect=AssertionError('decoded')):
            with self.assertRaises(server.BadImage):
                server.preprocess(data, 8, [0, 0, 0], [1, 1, 1])

    def test_the_gpu_is_only_used_when_asked_for(self):
        # Free-memory probing proved unreliable on Windows next to a running training job.
        self.assertEqual(server.build_parser().parse_args([]).device, 'cpu')
        self.assertEqual(server.build_parser().parse_args(['--device', 'cuda']).device, 'cuda')

    def test_ddp_checkpoint_prefix_is_removed(self):
        self.assertEqual(server.strip_ddp_prefix({'module.a': 1, 'module.b.c': 2}), {'a': 1, 'b.c': 2})
        self.assertEqual(server.strip_ddp_prefix({'module_x.a': 1, 'b': 2}), {'module_x.a': 1, 'b': 2})


class CheckpointDiscoveryTests(unittest.TestCase):
    def test_newest_per_dataset_checkpoint_ignoring_avg(self):
        with tempfile.TemporaryDirectory() as logs:
            def make(run, dataset, age):
                path = os.path.join(logs, 'training', run, 'test', dataset, 'ckpt_best.pth')
                os.makedirs(os.path.dirname(path))
                open(path, 'wb').close()
                stamp = time.time() - age
                os.utime(path, (stamp, stamp))
                return path

            make('xception_old', 'D', 500)
            newest = make('xception_new', 'D', 50)
            make('xception_new', 'avg', 1)
            make('effort_x', 'D', 0)
            self.assertEqual(server.newest_checkpoint('xception', logs), newest)
            self.assertEqual(server.run_name(newest), 'xception_new')
            self.assertIsNone(server.newest_checkpoint('meso4', logs))

    def test_config_is_the_copy_trained_on_the_runs_datasets(self):
        with tempfile.TemporaryDirectory() as root:
            configs = os.path.join(root, 'configs')
            os.makedirs(configs)
            for name, datasets in [('ucf', '[FF-DF, FF-F2F]'), ('ucf_140k', '[RealFake140k]'),
                                   ('ucf_celebdf', '[Celeb-DF-v2]'), ('xception', '[Celeb-DF-v2]')]:
                with open(os.path.join(configs, f'{name}.yaml'), 'w', encoding='utf-8') as fh:
                    fh.write(f'model_name: x\ntrain_dataset: {datasets}\n')

            def run(name, log):
                ckpt = os.path.join(root, 'logs', name, 'test', 'D', 'ckpt_best.pth')
                os.makedirs(os.path.dirname(ckpt))
                open(ckpt, 'wb').close()
                if log is not None:
                    with open(os.path.join(root, 'logs', name, 'training.log'), 'w', encoding='utf-8') as fh:
                        fh.write(log)
                return ckpt

            celeb = run('ucf_a', "model_name: ucf\ntrain_dataset: ['Celeb-DF-v2']\n")
            self.assertEqual(server.matching_config('ucf', celeb, configs),
                             os.path.join(configs, 'ucf_celebdf.yaml'))
            ff = run('ucf_b', "train_dataset: ['FF-DF', 'FF-F2F']\n")
            self.assertEqual(server.matching_config('ucf', ff, configs), os.path.join(configs, 'ucf.yaml'))
            self.assertIsNone(server.matching_config('ucf', run('ucf_c', "train_dataset: ['Other']\n"), configs))
            self.assertIsNone(server.matching_config('ucf', run('ucf_d', None), configs))


class HttpTests(unittest.TestCase):
    def serve(self, prob=0.9, evidence=None):
        model = FakeModel(prob, evidence)
        service = server.Service({'xception': model}, 'cpu')
        handler = server.make_handler(service)
        handler.log_message = lambda *a: None
        handler.log_error = lambda *a: None
        httpd = server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return f'http://127.0.0.1:{httpd.server_address[1]}', model

    def call(self, url, data=None):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10) as res:
                return res.status, json.loads(res.read())
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read())

    def test_health_and_models(self):
        base, _ = self.serve()
        self.assertEqual(self.call(base + '/healthz'), (200, {'status': 'ok'}))
        status, body = self.call(base + '/models')
        self.assertEqual(status, 200)
        self.assertEqual(body['models'], [{'name': 'xception', 'run': 'xception_demo', 'resolution': 8}])

    def test_infer(self):
        base, model = self.serve(prob=0.9)
        status, body = self.call(base + '/infer?model=xception', png())
        self.assertEqual(status, 200)
        self.assertEqual((body['label'], body['prob_fake'], body['run']), ('fake', 0.9, 'xception_demo'))
        self.assertEqual(model.seen.shape, (3, 8, 8))

    def test_evidence_map_is_returned_only_when_the_model_has_one(self):
        evidence = {'grid': [[0.1, -0.2], [0.3, 0.0]], 'bias': 0.05, 'logit': 0.4}
        base, _ = self.serve(evidence=evidence)
        self.assertEqual(self.call(base + '/infer', png())[1]['evidence'], evidence)
        base, _ = self.serve()
        self.assertNotIn('evidence', self.call(base + '/infer', png())[1])

    def test_threshold_matches_the_repo_metric(self):
        base, _ = self.serve(prob=0.5)
        self.assertEqual(self.call(base + '/infer', png())[1]['label'], 'real')  # fake only above 0.5

    def test_errors(self):
        base, _ = self.serve()
        self.assertEqual(self.call(base + '/infer?model=nope', png())[0], 404)
        self.assertEqual(self.call(base + '/infer', b'not an image')[0], 400)
        self.assertEqual(self.call(base + '/nothing')[0], 404)

    def test_oversized_upload_is_refused_before_it_is_read(self):
        base, model = self.serve()
        conn = http.client.HTTPConnection(base[len('http://'):], timeout=10)
        self.addCleanup(conn.close)
        conn.putrequest('POST', '/infer')
        conn.putheader('Content-Length', str(server.MAX_BYTES + 1))
        conn.endheaders()  # no body sent: the server must answer from the header alone
        self.assertEqual(conn.getresponse().status, 413)
        self.assertIsNone(model.seen)

    def test_non_finite_probability_is_an_error_not_a_verdict(self):
        base, _ = self.serve(prob=float('nan'))
        status, body = self.call(base + '/infer', png())
        self.assertEqual(status, 500)
        self.assertNotIn('label', body)

    def test_model_failure_is_a_500_and_the_server_survives(self):
        base, _ = self.serve(prob=None)
        self.assertEqual(self.call(base + '/infer', png())[0], 500)
        self.assertEqual(self.call(base + '/healthz')[0], 200)


if __name__ == '__main__':
    unittest.main()
