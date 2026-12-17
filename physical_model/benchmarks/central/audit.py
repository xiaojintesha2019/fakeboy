"""Replay every new plan against SWM and bootstrap paired success differences."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from ..audit import hard_cases, matched_summary
from ..evaluate import action_stats, evaluation_rows, make_env, OUT, TASKS
from .experiment import HERE, path_for, load_variant, MODES, SEEDS
from .holdout import holdout_rows, GROUPS


def check(path, mode, rows, episodes, steps, start, goal, mu, std, rounds=30):
    run = json.loads(path.read_text())
    expected = 'lewm' if mode == 'lewm' else 'moments-'+mode
    assert run['method']==expected and run['task']=='pusht'
    assert (run['rounds'],run['samples'],run['elite'])==(rounds,300,30)
    np.testing.assert_allclose(run['action_mean'],mu)
    np.testing.assert_allclose(run['action_std'],std)
    assert len(run['trials'])==len(rows)
    for i,t in enumerate(run['trials']):
        assert (t['row'],t['episode'],t['step'])==(rows[i],episodes[rows[i]],steps[rows[i]])
        np.testing.assert_allclose(t['start'],start[i])
        np.testing.assert_allclose(t['goal'],goal[i])
        assert len(t['actions'])==len(t['path'])==t['n'] and 0<t['n']<=50
        env = make_env('pusht',start[i],goal[i],t['seed'])
        trace = []
        try:
            for action in t['actions']:
                obs,_,done,_,_ = env.step(np.asarray(action,dtype='f'))
                trace.append(obs['state'])
                if done:
                    break
        finally:
            env.close()
        np.testing.assert_allclose(trace,t['path'],rtol=1e-6,atol=1e-5)
        assert bool(done)==t['success'] and (done or len(trace)==50)
    hits = np.array([t['success'] for t in run['trials']])
    assert run['successes']==hits.sum()
    return hits


def panel(file, root, second=False):
    rows, ep, steps = holdout_rows(root,file) if second else evaluation_rows(file)
    cache = torch.load(root/'pusht-moments.pt',weights_only=True)
    assert not set(ep[rows]) & set(cache['episode'].tolist())
    start, goal = file['state'][rows],file['state'][rows+25]
    mu, std = action_stats(file)
    hard = np.array([hard_cases('pusht',s,g) for s,g in zip(start,goal)])
    methods = {}
    for mode in GROUPS:
        trials = []
        for seed in ([11] if second else SEEDS):
            if second:
                path = HERE / 'holdout' / f'{mode}.json'
            elif mode in MODES:
                path = path_for(seed,mode)
                assert load_variant(seed,mode).fingerprint==path.with_suffix('.sha256').read_text()
            else:
                directory = OUT if seed==11 else OUT / f'seed{seed}'
                path = directory / 'pusht-moments-fixed-30.json'
            trials.append(check(path,mode,rows,ep,steps,start,goal,mu,std))
        methods[mode] = np.stack(trials)
        print(mode,methods[mode].sum(1),flush=True)
    totals = {k:dict(success=v.sum(1).tolist(), hard_hits=v[:,hard].sum(1).tolist(),
                     fail_all=(np.flatnonzero(~v.any(0))+1).tolist()) for k,v in methods.items()}
    comparisons = {k:matched_summary(methods['scheduled'],v)
                   for k,v in methods.items() if k!='scheduled'}
    comparisons['reweight_vs_fixed'] = matched_summary(methods['reweight'],methods['fixed'])
    return dict(n=len(rows),hard=int(hard.sum()),total=sum(m.size for m in methods.values()),
                hits=totals,scheduled_vs=comparisons)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    with h5py.File(args.root/TASKS['pusht']) as f:
        summary = dict(main=panel(f,args.root),holdout=panel(f,args.root,True))
    (HERE/'replay.json').write_text(json.dumps(summary,indent=2))
