"""Frozen linear probes and paired action mismatches, on held-out whole episodes."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from .evaluate import OUT, TASKS
from .learn import VisualDynamics
from .upstream import lewm, predict_official


def probe(features, labels, task):
    # Ridge parameter selected on independent episodes. Fit a separate target per coordinate.
    features = features.double()
    labels = labels.double()
    center = features[:500].mean((0,1))
    scale = features[:500].std((0,1)).clamp_min(1.e-6)
    x = ((features-center)/scale).flatten(0,1)
    y = labels.flatten(0,1)
    targets = {'agent':slice(0,2)}
    if task == 'pusht':
        targets.update(block=slice(2,4), direction=slice(4,6))
    mean = y[:5500].mean(0)
    ridge = x[:5500].T @ x[:5500]
    xy = x[:5500].T @ (y[:5500] - mean)
    preds = []
    for reg in [1e-3, .1, 1., 10., 100.]:
        w = torch.linalg.solve(ridge + reg * torch.eye(len(ridge)), xy)
        preds.append(x[5500:] @ w + mean)
    result = {}
    for name, cols in targets.items():
        best = min(preds,key=lambda p: float((p[:1100,cols]-y[5500:6600,cols]).square().mean()))
        pred = best[1100:,cols]
        actual = y[6600:,cols]
        if name == 'direction':
            angle = (torch.atan2(pred[:,1],pred[:,0])-torch.atan2(actual[:,1],actual[:,0]))
            result['angle_mae_deg'] = torch.atan2(angle.sin(),angle.cos()).abs().rad2deg().mean().item()
        else:
            result[name+'_rmse'] = (pred-actual).square().mean().sqrt().item()
    return result


def mismatch(z, actions, forward):
    # Same visual pair. Substitute another held-out episode's action sequence.
    normal = forward(z[:,0], actions[:,:5])
    wrong = forward(z[:,0], actions.roll(1,0)[:,:5])
    out = {}
    for horizon in (1,5):
        observed = z[:,horizon]
        error = (normal[:,horizon-1] - observed).abs().mean(1)
        swapped = (wrong[:,horizon-1] - observed).abs().mean(1)
        def concordance(a, b):
            return ((a < b).float() + .5 * (a == b).float()).mean().item()
        out[horizon*5] = dict(paired=concordance(error,swapped),
                              auc=concordance(error[:,None],swapped[None,:]),
                              normal=error.tolist(), mismatched=swapped.tolist())
    return out


@torch.no_grad()
def run(root, task):
    features = torch.load(root / f'{task}-features.pt', weights_only=True)
    moments = torch.load(root / f'{task}-moments.pt', weights_only=True)
    assert torch.equal(features['row'], moments['row'])
    with h5py.File(root / TASKS[task]) as f:
        state = f['proprio' if task=='tworoom' else 'state'][:]
    labels = torch.as_tensor(state[features['row'].numpy()[:,None]+np.arange(0,51,5)])
    if task == 'pusht':
        theta = labels[:,:,4:5]
        labels = torch.cat((labels[:,:,:4], theta.cos(), theta.sin()),dim=2)
    base = lewm(root, task)
    rgb, a = features['emb'], features['action'][600:]
    projected = VisualDynamics.load(OUT/f'{task}-fixed.pt').project(rgb)
    results = dict(probes={key:probe(z,labels,task) for key,z in
                           [('full',rgb),('projected',projected),('moments',moments['emb'])]},
                   mismatches={})
    def reference(z, action):
        return predict_official(base, z, action[:,None])[:,0]
    results['mismatches']['lewm'] = mismatch(rgb[600:],a,reference)
    for key in ('fixed','growth','moments-fixed','moments-growth'):
        net = VisualDynamics.load(OUT/f'{task}-{key}.pt')
        z = moments['emb'] if key.startswith('moments') else rgb
        results['mismatches'][key] = mismatch(z[600:],a,net.rollout)
    print(task, results['probes'])
    print([(k, round(v[25]['paired'],3), round(v[25]['auc'],3))
           for k,v in results['mismatches'].items()])
    (OUT/f'{task}-diagnostics.json').write_text(json.dumps(results,indent=2),encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('task', choices=list(TASKS))
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.root,args.task)
