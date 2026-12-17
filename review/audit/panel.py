"""Freeze disjoint episodes and verify data provenance for the Push-T audit."""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from physical_model.benchmarks.evaluate import TASKS, action_stats, make_env
from physical_model.benchmarks.audit import hard_cases
from physical_model.benchmarks.dual.experiment import rows_for, OUT as DUAL
from physical_model.benchmarks.runtime.stream import sample as runtime
from physical_model.benchmarks.trust.panel import sample as trust
from physical_model.benchmarks.differentiation.experiment import sample as differentiation

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
BENCH = DUAL.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    buf = json.dumps(data, indent=2, allow_nan=False)
    if path.exists():
        if path.read_text() != buf:
            raise RuntimeError(f'Conflicting output {path}')
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(buf)


def freeze(root):
    paths = [HERE/'protocol.md', HERE/'panel.py', HERE/'run.py',
             *BENCH.rglob('*.py'), BENCH.parent/'model.py',
             Path(sys.prefix)/'benchmark_lib/stable_worldmodel/envs/pusht/env.py']
    hashes = {str(p.relative_to(HERE.parents[1]).as_posix()):sha(p) for p in paths}
    files = {p.name:sha(p) for p in (root/'pusht-moments.pt', root/'pusht.pt')}
    cache = torch.load(root/'pusht-moments.pt', weights_only=True)
    with h5py.File(root/TASKS['pusht']) as f:
        episodes = f['episode_idx'][:].ravel()
        steps = f['step_idx'][:].ravel()
        offsets = np.flatnonzero(steps==0)
        lengths = np.diff(np.r_[offsets,len(steps)])
        assert np.unique(episodes[offsets]).size == len(offsets)
        np.testing.assert_array_equal(np.repeat(episodes[offsets],lengths),episodes)
        np.testing.assert_array_equal(np.arange(len(steps))-np.repeat(offsets,lengths),steps)
        rows = cache['row'].numpy()
        np.testing.assert_array_equal(episodes[rows],cache['episode'].numpy())
        np.testing.assert_array_equal(episodes[rows],episodes[rows+50])
        groups = dict(train=rows[:500],validation=rows[500:600],offline=rows[600:])
        for key, panel in json.loads((DUAL/'audit.json').read_text()).items():
            groups[key] = rows_for(key,root,f)[0]
            assert set(panel['episodes']) == set(episodes[groups[key]])
        for key, fn in [('trust',trust),('diff',differentiation),('runtime',runtime)]:
            groups[key] = fn(root,f)[0]
        old = np.concatenate(list(groups.values()))
        rng = np.random.default_rng(642301)
        tasks = []
        for lag, count in [(25,200),(50,60)]:
            exclude = episodes[np.concatenate(list(groups.values()))]
            pool = np.flatnonzero((lengths>lag)&~np.isin(episodes[offsets],exclude))
            selected = rng.choice(pool,count,replace=False)
            starts = offsets[selected]+rng.integers(0,lengths[selected]-lag)
            groups[f'new{lag}'] = starts
            for r in starts:
                assert episodes[r]==episodes[r+lag]
                x,g = f['state'][r],f['state'][r+lag]
                tasks.append(dict(row=int(r),episode=int(episodes[r]),step=int(steps[r]),
                                  lag=lag,hard=hard_cases('pusht',x,g)))
        ids = np.concatenate(list(groups.values()))
        assert len(np.unique(episodes[ids]))==len(ids)
        a = f['action'][:]
        raw = a[rows[:,None]+np.arange(50)]
        mu,std = action_stats(f)
        np.testing.assert_array_equal(((raw-mu)/std).reshape(-1,10,10),cache['action'].numpy())
        train = raw[:500].reshape(-1,2).astype('d')
        train_stats = [v.astype('f').tolist() for v in (train.mean(0),train.std(0))]
        whole = [mu.tolist(),std.tolist()]
        result = dict(source=hashes,files=files,episodes=len(offsets),rows=len(episodes),
                      old_episodes=len(old),finite_actions=int(np.isfinite(a).all(1).sum()),
                      groups={k:episodes[v].tolist() for k,v in groups.items()},
                      train_stats=train_stats,full_stats=whole,tasks=tasks)
        save(OUT/'panel.json',result)
        print(sha(OUT/'panel.json'),{k:len(v) for k,v in groups.items()},train_stats,whole)


if __name__=='__main__':
    freeze(Path(sys.argv[1]))
