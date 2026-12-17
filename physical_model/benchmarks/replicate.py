"""Repeat the RGB moment experiments with different independent training seeds."""
import argparse
from pathlib import Path

import torch

from .evaluate import OUT, evaluate
from .learn import VisualDynamics
from .moments import fit


def repeat(root, task, seed):
    dest = OUT / f'seed{seed}'
    dest.mkdir(exist_ok=True, parents=True)
    if not (dest/f'{task}-moments.json').exists():
        torch.set_num_threads(1)
        fit(root, task, 'cpu', seed, dest, reuse=True)
    torch.set_num_threads(2)
    rounds = 10 if task == 'tworoom' else 30
    for name in ('moments-growth', 'moments-fixed', 'moments-base'):
        checkpoint = 'moments-growth' if name == 'moments-base' else name
        model = VisualDynamics.load(dest/f'{task}-{checkpoint}.pt')
        if name == 'moments-base':
            if len(model.net.bases) == len(model.net.units):
                continue
            for cell in model.net.info.values():
                cell.prototype = None
        evaluate(root,task,name,rounds,dest/f'{task}-{name}-{rounds}.json',variant=model)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('seed',type=int)
    args = p.parse_args()
    for task in ['tworoom','pusht']:
        repeat(args.root, task, args.seed)
