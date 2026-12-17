"""Second panel of 100 previously unused Push-T episodes. No fitting or tuning."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ..evaluate import evaluate, evaluation_rows
from .experiment import HERE, original, load_variant

GROUPS = ('scheduled', 'pooled', 'rule', 'static', 'fixed', 'reweight', 'context')


def holdout_rows(root, data):
    main, episode, steps = evaluation_rows(data)
    cache = torch.load(root / 'pusht-moments.pt', weights_only=True)
    forbidden = np.union1d(episode[main], cache['episode'].numpy())
    eligible = np.flatnonzero((episode[:-25] == episode[25:]) & ~np.isin(episode[:-25], forbidden))
    draws = np.random.default_rng(2081).choice(eligible, 500, replace=False)
    _, indices = np.unique(episode[draws], return_index=True)
    rows = np.sort(draws[np.sort(indices)[:100]])
    assert len(rows)==100 and not set(episode[rows]) & set(forbidden)
    assert np.all(steps[rows+25] == steps[rows]+25)
    return rows, episode, steps


def run(root, modes):
    torch.set_num_threads(1)
    for mode in modes:
        model = original(11) if mode == 'fixed' else load_variant(11, mode)
        target = HERE / 'holdout' / f'{mode}.json'
        target.parent.mkdir(exist_ok=True, parents=True)
        evaluate(root,'pusht','moments-'+mode,30,target,limit=100,variant=model,
                 sampler=lambda data: holdout_rows(root, data))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--modes', nargs='+', choices=GROUPS, default=GROUPS)
    args = parser.parse_args()
    run(args.root, args.modes)
