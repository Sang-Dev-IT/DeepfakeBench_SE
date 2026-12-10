"""Make the pictures and numbers on the Workflow page from a trained UCF run (CPU only).

    python dashboard/tools/make_workflow_images.py --run logs/training/<ucf run>

Writes dashboard/web/img/workflow/ for one GENERATED (fake) face: the face, its three colour
channels, what the filter network sees at four depths, the "specific" and "common" parts it
splits the traces into, the content maps, a Grad-CAM overlay, and info.json with the numbers
the network really computed for it.

UCF is not a mean-pool + Linear detector, so the exact CAM of the Xception version does not
apply; the overlay is Grad-CAM on the common features and the page says so.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'dashboard', 'sidecar'))
import server  # noqa: E402

OUT = os.path.join(REPO, 'dashboard', 'web', 'img', 'workflow')
# (file name, module of the forgery encoder whose output is shown), shallow to deep
STAGES = [('stage1', 'block1'), ('stage2', 'block2'), ('stage3', 'block11'), ('stage4', 'adjust_channel')]
PIXEL = (128, 182)  # (x, y) of the example pixel, near the mouth


def save(name, bgr):
    cv2.imwrite(os.path.join(OUT, f'{name}.jpg'), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])


def channels(img):
    """The red, green and blue planes, each tinted with its own colour."""
    out = {}
    for name, index in (('ch_r', 2), ('ch_g', 1), ('ch_b', 0)):  # OpenCV order is B, G, R
        plane = np.zeros_like(img)
        plane[..., index] = img[..., index]
        out[name] = plane
    return out


def feature_picture(tensor, tile=148, gap=4):
    """The four most active channels of a [C, H, W] activation as a 2x2 colour picture."""
    maps = tensor.numpy()
    best = np.argsort(-maps.reshape(len(maps), -1).std(axis=1))[:4]
    canvas = np.full((tile * 2 + gap, tile * 2 + gap, 3), (32, 17, 14), np.uint8)
    for n, channel in enumerate(best):
        m = maps[channel]
        m = ((m - m.min()) / (np.ptp(m) or 1) * 255).astype(np.uint8)
        m = cv2.resize(m, (tile, tile), interpolation=cv2.INTER_NEAREST)  # keep the real pixels visible
        y, x = (n // 2) * (tile + gap), (n % 2) * (tile + gap)
        canvas[y:y + tile, x:x + tile] = cv2.applyColorMap(m, cv2.COLORMAP_INFERNO)
    return canvas


def grad_cam(net, image):
    """Grad-CAM of "fake rather than real" on the common features that feed the head -> [H, W]."""
    net.zero_grad()
    features = net.features({'image': image})['forgery']
    _, common = net.classifier(features)
    common.retain_grad()
    logits, _ = net.head_sha(common)
    (logits[0, 1] - logits[0, 0]).backward()
    weights = common.grad.mean(dim=(2, 3), keepdim=True)
    return torch.relu((weights * common).sum(1))[0].detach().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--run', required=True)
    parser.add_argument('--dataset', default='RealFake140k')
    parser.add_argument('--config', default=os.path.join(REPO, 'training', 'config', 'detector', 'ucf_140k.yaml'),
                        help='the config the run was trained with')
    parser.add_argument('--index', type=int, default=0, help='which confidently detected fake face to use')
    args = parser.parse_args()
    run = os.path.abspath(args.run)

    with open(os.path.join(run, f'samples_{args.dataset}.json'), encoding='utf-8') as fh:
        fakes = [s for s in json.load(fh)['samples'] if s['label'] == 1 and s['correct']]
    face = fakes[args.index]
    model = server.TorchModel('ucf', os.path.join(run, 'test', args.dataset, 'ckpt_best.pth'), 'cpu', args.config)
    net = model.model

    path = os.path.join(REPO, 'datasets', 'rgb', face['path'].replace('\\', '/'))
    with open(path, 'rb') as fh:
        data = fh.read()
    img = cv2.resize(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), (256, 256), interpolation=cv2.INTER_CUBIC)

    seen = {}
    hooks = [(name, getattr(net.encoder_f, module)) for name, module in STAGES]
    hooks += [('specific', net.block_spe), ('common', net.block_sha),
              ('scores', net.head_sha.mlp[-1])]
    for name, module in hooks:
        module.register_forward_hook(
            lambda _m, _i, out, key=name: seen.__setitem__(key, out[0].detach().clone()))
    # the content encoder only matters while training, but it runs at test time too
    net.encoder_c.adjust_channel.register_forward_hook(
        lambda _m, _i, out: seen.__setitem__('content', out[0].detach().clone()))

    chw = server.preprocess(data, model.resolution, model.mean, model.std)
    prob, _ = model.predict(chw)

    real, fake = (float(v) for v in seen['scores'])
    softmax_fake = 1 / (1 + math.exp(real - fake))
    assert abs(softmax_fake - prob) < 1e-3, f'scores {real}, {fake} do not give the probability {prob}'

    cam = grad_cam(net, torch.from_numpy(chw).unsqueeze(0))

    os.makedirs(OUT, exist_ok=True)
    save('face', img)
    for name, picture in channels(img).items():
        save(name, picture)
    for name, _ in STAGES:
        save(name, feature_picture(seen[name]))
    for name in ('specific', 'common', 'content'):
        save(name, feature_picture(seen[name]))
    heat = cv2.resize(cam / (cam.max() or 1), (256, 256), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    alpha = (heat * 0.65)[..., None]
    save('heat', (img * (1 - alpha) + np.array([60, 40, 255]) * alpha).astype(np.uint8))

    x, y = PIXEL
    info = {
        'model': 'ucf',
        'run': os.path.basename(run),
        'source': face['path'],
        'prob_fake': round(prob, 4),
        'scores': {'real': round(real, 2), 'fake': round(fake, 2)},
        'pixel': {'x': x / 256, 'y': y / 256, 'rgb': [round(float(v), 2) for v in chw[:, y, x]]},
        'stages': {n: list(seen[n].shape) for n in [s for s, _ in STAGES] + ['specific', 'common']},
    }
    with open(os.path.join(OUT, 'info.json'), 'w', encoding='utf-8') as fh:
        json.dump(info, fh, indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
