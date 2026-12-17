"""Small randomized action interventions on the 100 offline test clips."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from ..evaluate import TASKS, action_stats, make_env
from ..moments import describe
from .experiment import HERE, original, load_variant, MODES


def observations(root, data, path):
    rows = data['row'][600:].numpy()
    actions = data['action'][600:, :5]
    generator = torch.Generator().manual_seed(914)
    # All 16 candidates are noisy. Never include a known solution in the set.
    trials = actions[:,None] + .25 * torch.randn(100,16,5,10,generator=generator)
    if path.exists():
        cache = torch.load(path, weights_only=True)
        assert cache['rows']==rows.tolist() and torch.equal(trials,cache['actions'])
        return cache
    measured = []
    with h5py.File(root/TASKS['pusht']) as file:
        mu, std = action_stats(file)
        for idx, row in enumerate(rows):
            initial, goal = file['state'][row], file['state'][row+25]
            frames = []
            for plan in trials[idx].numpy():
                env = make_env('pusht',initial,goal,501+idx)
                # Fixed 25-step endpoints even if a plan reaches the goal earlier.
                try:
                    for a in plan.reshape(-1,2)*std+mu:
                        env.step(a)
                    frames.append(np.asarray(env.render()).copy())
                finally:
                    env.close()
            # Never fill a missing observation from a different intervention.
            measured.append(torch.cat([describe('pusht',[frame]) for frame in frames]))
            if idx%10==9:
                print('interventions',idx+1,flush=True)
    result = dict(rows=rows.tolist(), actions=trials, measured=torch.stack(measured))
    assert torch.isfinite(result['measured']).all()
    torch.save(result, path)
    return result


def agreement(pred, true):
    i, j = torch.triu_indices(pred.size(1),pred.size(1),1)
    actual = (true[:,i]-true[:,j]).sign()
    forecast = (pred[:,i]-pred[:,j]).sign()
    valid = actual != 0
    scores = ((1+forecast*actual)*.5*valid).sum(1)/valid.sum(1).clamp_min(1)
    chosen = true.gather(1, pred.argmin(1,keepdim=True)).squeeze(1)
    return dict(accuracy=float(scores[valid.any(1)].mean()),
                comparable=int(valid.any(1).sum()), pairs=int(valid.sum()),
                regret=float((chosen-true.min(1).values).mean()),
                by_clip=scores.tolist())


@torch.no_grad()
def run(root):
    torch.set_num_threads(1)
    data = torch.load(root/'pusht-moments.pt',weights_only=True)
    cache = observations(root,data,HERE/'perturbations.pt')
    x, goal = data['emb'][600:,0], data['emb'][600:,5]
    starts = x.repeat_interleave(16,0)
    a = cache['actions'].flatten(0,1)
    true = (cache['measured']-goal[:,None])*256
    result = {}
    for name in ('fixed',*MODES):
        model = original(11) if name=='fixed' else load_variant(11,name)
        pred = model.rollout(starts,a)[:,-1].reshape(100,16,6)
        diff = (pred-goal[:,None])*256
        result[name] = {}
        for metric, cols in [('all',slice(None)), ('block',slice(2,None))]:
            stats = agreement(diff[:,:,cols].norm(dim=-1), true[:,:,cols].norm(dim=-1))
            result[name][metric] = stats
            print(name, metric, stats['accuracy'], stats['regret'])
    (HERE/'ranking.json').write_text(json.dumps(result,indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    run(p.parse_args().root)
