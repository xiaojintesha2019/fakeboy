"""Sample complete, disjoint episode sets and cache frozen visual features."""
import argparse

import h5py
import numpy as np
from pathlib import Path
import torch

from .evaluate import TASKS, action_stats, evaluation_rows
from .upstream import encode, lewm


def prepare(root, task, count=700):
    model = lewm(root,task)
    with h5py.File(root / TASKS[task],'r') as data:
        starts, episode, step = evaluation_rows(data)
        forbidden = np.unique(episode[starts])
        mu, std = action_stats(data)
        rng = np.random.default_rng(194)
        offsets = np.flatnonzero(step == 0)
        lengths = np.diff(np.r_[offsets,len(step)])
        pool = np.flatnonzero((lengths >= 51) & ~np.isin(episode[offsets], forbidden))
        selected = rng.choice(pool, count, replace=False)
        rows = offsets[selected] + rng.integers(0, lengths[selected] - 50)
        assert not set(episode[rows]) & set(forbidden)
        assert np.all(episode[rows] == episode[rows+50])
        # Decode each HDF5 chunk once per clip.
        vectors = torch.empty(count, 11, 192)
        actions = torch.empty(count, 10, 10)
        for start in range(0, count, 4):
            ids = range(start, min(count, start+4))
            images = []
            for i in ids:
                r = rows[i]
                images.append(data['pixels'][r:r+51:5])
                block = (data['action'][r:r+50] - mu) / std
                actions[i] = torch.from_numpy(block.reshape(10,10))
            vectors[start:start+4] = encode(model, np.concatenate(images)).view(-1,11,192)
            if start % 100 == 0:
                print(task, start, '/', count, flush=True)
        assert torch.isfinite(actions).all() and torch.isfinite(vectors).all()
        torch.save(dict(emb=vectors, action=actions, row=torch.tensor(rows),
                        episode=torch.tensor(episode[rows])), root / f'{task}-features.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('task', choices=list(TASKS))
    args = parser.parse_args()
    torch.set_num_threads(4)
    prepare(args.root, args.task)
