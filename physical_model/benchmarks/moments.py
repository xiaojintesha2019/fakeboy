"""Diagnostic observation channel based on color segmentation, fitted on RGB alone."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from .evaluate import OUT, TASKS
from .features import evaluation_rows
from .learn import VisualDynamics, adapt, rng
from physical_model.device_check import device_for
from physical_model.model import WorldModel


def describe(task, images, missing=None):
    result = []
    for image in images:
        r, g, b = image.astype(np.int16).transpose(2,0,1)
        if task == 'tworoom':
            mask = r-g > 30
        else:
            mask = b-r > 85
        y, x = np.nonzero(mask)
        if len(x):
            state = [x.mean()/112-1, y.mean()/112-1]
        else:
            if missing is not None:
                missing.append('agent')
            state = result[-1][:2] if result else [0., 0.]
        if task == 'pusht':
            # Blue-grey block. Its skewness fixes the direction of the stem.
            by, bx = np.nonzero((b-r > 19) & (b-r < 60) & (g-r > 6) & (r < 192))
            if len(bx) < 20:
                if missing is not None:
                    missing.append('block')
                state.extend(result[-1][2:] if result else [0.,0.,0.,0.])
                result.append(state)
                continue
            dx, dy = bx-bx.mean(), by-by.mean()
            extent = dx*dx + dy*dy
            vx, vy = (dx*extent).mean(), (dy*extent).mean()
            magnitude = max(1.e-8, np.hypot(vx,vy))
            state.extend([bx.mean()/112-1, by.mean()/112-1, .3*vx/magnitude, .3*vy/magnitude])
        result.append(state)
    return torch.tensor(result, dtype=torch.float32)


def fit(root, task, device, seed, out, reuse=False):
    import json
    torch.manual_seed(seed)
    cached = torch.load(root/f'{task}-features.pt', weights_only=True)
    rows, actions = cached['row'].numpy(), cached['action']
    if reuse:
        source = torch.load(root / f'{task}-moments.pt', weights_only=True)
        assert torch.equal(cached['row'], source['row'])
        z = source['emb']
        counts = json.loads((OUT / f'{task}-moments.json').read_text())
        missing = ['agent'] * counts.get('missing_agent', 0) + ['block'] * counts.get('missing_block', 0)
    else:
        with h5py.File(root / TASKS[task], 'r') as data:
            evaluation, ep, _ = evaluation_rows(data)
            assert not set(ep[evaluation]) & set(ep[rows])
            missing = []
            z = torch.stack([describe(task, data['pixels'][r:r+51:5], missing) for r in rows])
            print('Missing observations',len(missing),flush=True)
        cached['emb'] = z
        torch.save(cached, root / f'{task}-moments.pt')
    n = z.shape[-1]
    net = WorldModel(n, 10, n, base_count=4, width=64)
    scaler = torch.full((n,), .4)
    visual = VisualDynamics(torch.zeros(n), torch.eye(n), scaler, net)
    train = visual.batch(z[:500], actions[:500])
    valid = visual.batch(z[500:600], actions[500:600])
    test = visual.batch(z[600:], actions[600:])
    visual.net.train_on(device, train, 800, rng(seed), batch_size=128)
    fixed = VisualDynamics(visual.mean, visual.basis, visual.scale, visual.net.clone())
    records = adapt(visual, train, valid, seed, device)
    fixed.net.train_on(device, train, 320, rng(seed+500), batch_size=128)
    metrics = dict(task=task, seed=seed, device=str(device), candidates=records,
                   missing_agent=missing.count('agent'),missing_block=missing.count('block'))
    for key, obj in [('moments-fixed',fixed), ('moments-growth',visual)]:
        metrics[key] = dict(units=len(obj.net.units), held_out_rmse=obj.net.error(test))
        obj.save(out/f'{task}-{key}.pt')
        print(key, metrics[key])
    (out/f'{task}-moments.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('task', choices=list(TASKS))
    parser.add_argument('--backend', choices=['cpu','directml','xpu'], default='directml')
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    fit(args.root, args.task, device_for(args.backend)[0], 11, OUT)
