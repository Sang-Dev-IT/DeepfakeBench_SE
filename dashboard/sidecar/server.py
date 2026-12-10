"""Inference sidecar for the dashboard's Demo page. Standard library HTTP only.

    python dashboard/sidecar/server.py                      # newest ucf checkpoint, on the CPU
    python dashboard/sidecar/server.py --ckpt xception=path/to/ckpt_best.pth --device cuda

Endpoints (loopback only by default):
    GET  /healthz                -> {"status": "ok"}
    GET  /models                 -> {"device": ..., "models": [{"name", "run", "resolution"}]}
    POST /infer?model=xception   body = raw image bytes
                                 -> {"model", "run", "prob_fake", "label", "latency_ms", "device"}

Models are built and loaded the same way training/test.py does it, and images are
preprocessed the same way the repo's test dataset does it.
"""
import argparse
import ast
import glob
import io
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 40_000_000
DEFAULT_MODELS = ('ucf',)  # loaded (newest checkpoint each) when no --ckpt is given


class BadImage(ValueError):
    pass


def check_dimensions(data):
    """Read only the header: a few KB of PNG can expand to gigabytes once decoded."""
    try:
        with Image.open(io.BytesIO(data)) as header:
            width, height = header.size
    except Exception as exc:  # includes PIL's DecompressionBombError
        raise BadImage('not a decodable image') from exc
    if width * height > MAX_PIXELS:
        raise BadImage('image has too many pixels')


def strip_ddp_prefix(state):
    """Checkpoints saved from a DistributedDataParallel wrapper prefix every key."""
    return {(k[len('module.'):] if k.startswith('module.') else k): v for k, v in state.items()}


def preprocess(data, resolution, mean, std):
    """Image bytes -> float32 CHW, mirroring DeepfakeAbstractBaseDataset in test mode."""
    check_dimensions(data)
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise BadImage('not a decodable image')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (resolution, resolution), interpolation=cv2.INTER_CUBIC)
    chw = img.astype(np.float32).transpose(2, 0, 1) / 255.0
    mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    return (chw - mean) / std


class TorchModel:
    """One detector from the repo's registry with a trained checkpoint."""

    def __init__(self, name, checkpoint, device, config_path=None):
        import torch  # imported lazily so the HTTP layer can be tested without torch
        import yaml

        os.chdir(REPO)  # the repo's configs and dataset package use repo-relative paths
        sys.path.insert(0, os.path.join(REPO, 'training'))
        from detectors import DETECTOR

        # A run can be trained with a copy of the detector config (ucf_140k.yaml), and the
        # checkpoint only loads with the config it was trained with.
        config_path = config_path or os.path.join('training', 'config', 'detector', f'{name}.yaml')
        with open(config_path, encoding='utf-8') as fh:
            config = yaml.safe_load(fh)
        with open(os.path.join('training', 'config', 'test_config.yaml'), encoding='utf-8') as fh:
            config.update(yaml.safe_load(fh))

        self.torch = torch
        self.device = torch.device(device)
        model = DETECTOR[config['model_name']](config).to(self.device)
        state = torch.load(checkpoint, map_location=self.device)
        model.load_state_dict(strip_ddp_prefix(state), strict=True)
        model.eval()
        self.model = model
        self.resolution = int(config['resolution'])
        self.mean, self.std = config['mean'], config['std']
        self.run = run_name(checkpoint)

    def _linear_head(self):
        """The final Linear of a `features -> relu -> mean-pool -> Linear` detector, else None."""
        head = getattr(getattr(self.model, 'backbone', None), 'last_linear', None)
        if isinstance(head, self.torch.nn.Sequential):
            head = head[-1]
        return head if isinstance(head, self.torch.nn.Linear) and head.out_features == 2 else None

    def _mlp_head(self):
        """UCF's `head_sha` (mean-pool -> Linear -> LeakyReLU -> Linear, 2 outputs), else None."""
        head = getattr(self.model, 'head_sha', None)
        mlp = getattr(head, 'mlp', None)
        last = mlp[-1] if isinstance(mlp, self.torch.nn.Sequential) and len(mlp) else None
        return head if isinstance(last, self.torch.nn.Linear) and last.out_features == 2 else None

    def predict(self, chw):
        """-> (probability of fake, evidence map or None)."""
        torch = self.torch
        image = torch.from_numpy(chw).unsqueeze(0).to(self.device)
        label = torch.zeros(1, dtype=torch.long, device=self.device)
        # For UCF the feature map only exists inside the forward pass: catch the head's input.
        mlp_head = self._mlp_head()
        caught = {}
        hook = mlp_head.register_forward_hook(
            lambda _module, inputs, _out: caught.__setitem__('map', inputs[0].detach())) if mlp_head else None
        try:
            with torch.no_grad():
                out = self.model({'image': image, 'label': label}, inference=True)
        finally:
            if hook is not None:
                hook.remove()
        prob = float(out['prob'].reshape(-1)[0].item())
        linear = self._linear_head()
        feats = out.get('feat')
        if linear is not None and feats is not None and feats.dim() == 4:
            with torch.no_grad():
                grid, bias = evidence_grid(torch.relu(feats[0]), linear.weight, linear.bias)
        elif mlp_head is not None and caught.get('map') is not None and caught['map'].dim() == 4:
            grid, bias = mlp_evidence(torch, caught['map'][0], mlp_head.mlp)
        else:
            return prob, None
        # The map is only worth showing if it reproduces the model's own answer.
        if abs(torch.sigmoid(grid.sum() + bias).item() - prob) > 1e-3:
            return prob, None
        return prob, {
            'grid': round_rows(grid.tolist()),
            'bias': round(float(bias), 4),
            'logit': round(float(grid.sum() + bias), 4),
        }


def evidence_grid(activations, weight, bias):
    """Per-cell contribution to "fake rather than real", for a mean-pool + Linear head.

    activations: [C, H, W] after ReLU. The head computes logit_fake - logit_real as
    (w_fake - w_real) . mean(activations) + (b_fake - b_real), so each cell contributes
    (w_fake - w_real) . activations[:, i, j] / (H * W). Positive cells push towards "fake".
    """
    diff = weight[1] - weight[0]
    _, height, width = activations.shape
    grid = (diff[:, None, None] * activations).sum(dim=0) / (height * width)
    return grid, bias[1] - bias[0]


def mlp_evidence(torch, fmap, mlp):
    """Per-cell contribution to "fake rather than real", for a mean-pool + MLP head (UCF).

    fmap: [C, H, W], the map the head pools. The MLP uses LeakyReLU, which is piecewise linear, so
    around this image logit_fake - logit_real = g . mean(fmap) + c exactly, with g the gradient at
    this point and c a constant that collects the biases. Each cell then contributes
    g . fmap[:, i, j] / (H * W), the same form as `evidence_grid`; c is returned as the bias.
    """
    pooled = fmap.mean(dim=(1, 2)).detach().requires_grad_(True)
    with torch.enable_grad():
        logits = mlp(pooled.unsqueeze(0))[0]
        diff = logits[1] - logits[0]
        (gradient,) = torch.autograd.grad(diff, pooled)
    _, height, width = fmap.shape
    grid = (gradient[:, None, None] * fmap).sum(dim=0) / (height * width)
    return grid.detach(), (diff.detach() - grid.sum()).detach()


def round_rows(rows):
    return [[round(float(v), 4) for v in row] for row in rows]


def run_name(checkpoint):
    """logs/training/<run>/test/<dataset>/ckpt_best.pth -> <run> (else the file name)."""
    parts = os.path.normpath(os.path.abspath(checkpoint)).split(os.sep)
    if len(parts) >= 4 and parts[-3] == 'test':
        return parts[-4]
    return parts[-1]


def newest_checkpoint(name, logs_dir):
    """Most recently written per-dataset best checkpoint of `name` under logs_dir."""
    pattern = os.path.join(logs_dir, '**', f'{name}_*', 'test', '*', 'ckpt_best.pth')
    found = [p for p in glob.glob(pattern, recursive=True) if os.path.basename(os.path.dirname(p)) != 'avg']
    return max(found, key=os.path.getmtime) if found else None


def trained_datasets(checkpoint):
    """train_dataset of the run that wrote `checkpoint`, read from the run's training.log."""
    run_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(checkpoint))))
    try:
        with open(os.path.join(run_dir, 'training.log'), encoding='utf-8', errors='replace') as fh:
            for line in fh:
                if line.startswith('train_dataset:'):
                    return ast.literal_eval(line.split(':', 1)[1].strip())
    except (OSError, ValueError, SyntaxError):
        pass
    return None


def matching_config(name, checkpoint, config_dir):
    """<name>.yaml or a copy <name>_*.yaml trained on the same datasets as the checkpoint's run.

    A checkpoint only loads with the config it was trained with (UCF sizes a head by label_dict).
    """
    datasets = trained_datasets(checkpoint)
    if not datasets:
        return None
    import yaml

    candidates = [os.path.join(config_dir, f'{name}.yaml')]
    candidates += sorted(glob.glob(os.path.join(config_dir, f'{name}_*.yaml')))
    for path in candidates:
        try:
            with open(path, encoding='utf-8') as fh:
                if list((yaml.safe_load(fh) or {}).get('train_dataset') or []) == list(datasets):
                    return path
        except (OSError, yaml.YAMLError):
            continue
    return None


class Service:
    def __init__(self, models, device):
        self.models = models
        self.device = device
        self.lock = threading.Lock()  # one forward pass at a time

    def describe(self):
        return {
            'device': self.device,
            'models': [{'name': n, 'run': m.run, 'resolution': m.resolution} for n, m in self.models.items()],
        }

    def infer(self, name, data):
        model = self.models[name]
        chw = preprocess(data, model.resolution, model.mean, model.std)
        with self.lock:
            start = time.perf_counter()
            prob, evidence = model.predict(chw)
            elapsed = time.perf_counter() - start
        if not math.isfinite(prob):
            raise RuntimeError('the model returned a non-finite probability')
        result = {
            'model': name,
            'run': model.run,
            'prob_fake': prob,
            'label': 'fake' if prob > 0.5 else 'real',
            'latency_ms': round(elapsed * 1000, 1),
            'device': self.device,
        }
        if evidence is not None:
            result['evidence'] = evidence
        return result


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        server_version = 'deepfake-sidecar'
        timeout = 30

        def reply(self, status, payload):
            body = json.dumps(payload).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/healthz':
                self.reply(200, {'status': 'ok'})
            elif path == '/models':
                self.reply(200, service.describe())
            else:
                self.reply(404, {'error': 'not found'})

        def do_POST(self):
            url = urlsplit(self.path)
            if url.path != '/infer':
                return self.reply(404, {'error': 'not found'})
            try:
                length = int(self.headers.get('Content-Length', ''))
            except ValueError:
                return self.reply(411, {'error': 'Content-Length required'})
            if length <= 0:
                return self.reply(400, {'error': 'empty body'})
            if length > MAX_BYTES:
                self.close_connection = True
                return self.reply(413, {'error': 'image is larger than 5 MB'})
            data = self.rfile.read(length)
            name = parse_qs(url.query).get('model', ['xception'])[0]
            if name not in service.models:
                return self.reply(404, {'error': f'model "{name}" is not loaded'})
            try:
                self.reply(200, service.infer(name, data))
            except BadImage as exc:
                self.reply(400, {'error': str(exc)})
            except Exception as exc:  # report, keep serving
                self.log_error('inference failed: %r', exc)
                self.reply(500, {'error': 'inference failed, see the sidecar console'})

    return Handler


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--ckpt', action='append', default=[], metavar='MODEL=PATH',
                        help='detector name and checkpoint (repeatable). Default: newest ucf under --logs')
    parser.add_argument('--config', action='append', default=[], metavar='MODEL=PATH',
                        help='detector config the checkpoint was trained with (repeatable). Default: the '
                             '<MODEL>.yaml or <MODEL>_*.yaml whose train_dataset matches the run\'s training.log')
    parser.add_argument('--logs', default=os.path.join(REPO, 'logs'))
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu',
                        help='default cpu, so that a training job never loses GPU memory to the demo')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    specs = {}
    for item in args.ckpt:
        name, sep, path = item.partition('=')
        if not sep or not os.path.isfile(path):
            parser.error(f'--ckpt expects MODEL=existing_file, got "{item}"')
        specs[name] = os.path.abspath(path)
    if not specs:
        for name in DEFAULT_MODELS:
            path = newest_checkpoint(name, args.logs)
            if path is not None:
                specs[name] = os.path.abspath(path)
        if not specs:
            parser.error(f'no {" or ".join(DEFAULT_MODELS)} checkpoint under {args.logs}; train first or pass --ckpt')

    configs = {}
    for item in args.config:
        name, sep, path = item.partition('=')
        if not sep or name not in specs or not os.path.isfile(path):
            parser.error(f'--config expects MODEL=existing_file for a model given with --ckpt, got "{item}"')
        configs[name] = os.path.abspath(path)
    config_dir = os.path.join(REPO, 'training', 'config', 'detector')
    for name, path in specs.items():
        if name not in configs:
            found = matching_config(name, path, config_dir)
            if found is not None:
                configs[name] = found

    device = args.device
    models = {}
    for name, path in specs.items():
        print(f'loading {name} from {path} with {configs.get(name) or f"{name}.yaml"} on {device} ...', flush=True)
        models[name] = TorchModel(name, path, device, configs.get(name))

    server = ThreadingHTTPServer((args.host, args.port), make_handler(Service(models, device)))
    print(f'sidecar listening on http://{args.host}:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
