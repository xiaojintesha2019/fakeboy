"""Verify each recorded action sequence against the published environment, then aggregate."""
import argparse
import json
from pathlib import Path
import math

import h5py
import numpy as np
import torch

from .evaluate import TASKS, OUT, make_env, evaluation_rows, action_stats


def hard_cases(task, start, goal):
    if task == 'tworoom':
        return bool((start[0]-112)*(goal[0]-112) < 0)
    separation = np.linalg.norm(start[2:4]-goal[2:4])
    phi = abs(start[4]-goal[4])
    return bool(separation >= 20 or min(phi,2*math.pi-phi) >= math.pi/9)


def matched_summary(method, reference):
    x = np.mean(method, axis=0)
    y = np.mean(reference, axis=0)
    delta = x-y
    draws = np.random.default_rng(314).choice(delta,(10000,len(delta)),replace=True).mean(1)
    return dict(difference=float(delta.mean()), interval=np.quantile(draws,[.025,.975]).tolist(),
                improved=int((x>y).sum()), worse=int((x<y).sum()))


def audit_task(root, task):
    methods = {}
    records = []
    with h5py.File(root/TASKS[task]) as f:
        rows, episode, step = evaluation_rows(f)
        mu, std = action_stats(f)
        col = 'state' if task == 'pusht' else 'proprio'
        start = f[col][rows]
        goal = f[col][rows+25]
        subset = np.array([hard_cases(task,x,y) for x,y in zip(start,goal)])
        for cache in ['features','moments']:
            sample = torch.load(root / f'{task}-{cache}.pt', weights_only=True)
            assert len(sample['episode'].unique()) == 700
            assert not set(episode[rows]) & set(sample['episode'].tolist())
        rounds = 30 if task == 'pusht' else 10
        for seed in (11,23,47):
            folder = OUT if seed==11 else OUT / f'seed{seed}'
            expected = {'moments-growth', 'moments-fixed'}
            if seed == 11:
                expected.update({'lewm', 'random', 'fixed', 'growth'})
            if task == 'tworoom':
                expected.update({'feedback', 'moments-base'})
            for path in sorted(folder.glob(f'{task}-*-{rounds}.json')):
                run = json.loads(path.read_text())
                assert path.name == f"{task}-{run['method']}-{rounds}.json"
                expected.remove(run['method'])
                trials = run['trials']
                assert len(trials)==50 and run['samples']==300 and run['elite']==30
                assert run['task']==task and run['rounds']==rounds
                np.testing.assert_allclose(run['action_mean'],mu)
                np.testing.assert_allclose(run['action_std'],std)
                for i,r in enumerate(trials):
                    assert r['row']==rows[i] and r['step']==step[rows[i]] and r['episode']==episode[rows[i]]
                    np.testing.assert_allclose(r['start'],start[i])
                    np.testing.assert_allclose(r['goal'],goal[i])
                    assert len(r['actions']) == len(r['path']) == r['n'] <= 50
                    assert r['n']==50 or r['success']
                    env = make_env(task,start[i],goal[i],r['seed'])
                    path_states = []
                    for j,a in enumerate(r['actions']):
                        obs,_,done,_,_ = env.step(np.array(a,dtype='f'))
                        assert not done or j == len(r['actions'])-1
                        state = env.agent_position.numpy().copy() if task=='tworoom' else obs['state']
                        path_states.append(state)
                    assert bool(done)==r['success']
                    np.testing.assert_allclose(path_states,r['path'],rtol=1e-6,atol=1e-5)
                    env.close()
                success = np.array([trial['success'] for trial in trials])
                assert int(success.sum())==run['successes']
                methods.setdefault(run['method'],[]).append(success)
                records.append(dict(seed=seed, method=run['method'], hits=int(success.sum()),
                                    hard_hits=int(success[subset].sum()), file=str(path.relative_to(OUT))))
                print(task,seed,run['method'],run['successes'],int(success[subset].sum()),flush=True)
            assert not expected, (task, seed, expected)
    for name in ['moments-growth','moments-fixed']:
        assert len(methods[name]) == 3
    pair = {name:matched_summary(scores, methods['lewm']) for name,scores in methods.items()}
    if task=='tworoom':
        pair['switch'] = matched_summary(methods['moments-growth'], methods['moments-base'])
    return dict(task=task, n=len(records)*50, hard_count=int(subset.sum()), results=records,
                hard_indices=np.flatnonzero(subset).tolist(), paired=pair)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    stats = [audit_task(args.root,t) for t in TASKS]
    (OUT/'audit.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
