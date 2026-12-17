"""Additional matched 16-round measurements and a separate rollback drill."""
import argparse
import copy
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from ..coordination.train import SEEDS, TASKS, digest
from ..coordination.experiment import load
from .trials import make_loop, execute, item, panels, OUT, PREVIOUS, GAINS
from .reflex import GLOBAL_ROUNDS
from .audit import paired, replay
from .selection import metrics, choose, identity


def check_seed(root,seed,out):
    torch.set_num_threads(1)
    versions = load(PREVIOUS/str(seed),seed)
    initial = versions['versions'][-1]
    folder = out/str(seed)
    with h5py.File(root/TASKS['pusht']) as f:
        tasks = panels(f)
        for gain in GAINS:
            path = folder/f'short-{gain}.json'
            if path.exists():
                continue
            loop = make_loop(versions,initial,'drive')
            plan = loop.plan
            def shortened(x,g,random,rounds):
                assert rounds==20
                return plan(x,g,random,GLOBAL_ROUNDS)
            loop.plan = shortened
            trials = []
            for i,t in enumerate(tasks['test']):
                trial = execute(loop,item(f,t),i,gain,'drive')
                # execute uses baseline accounting for the drive mode.
                trial['samples']=trial['cycles']*GLOBAL_ROUNDS*300
                replay(f,t,trial,gain,'short',i)
                trials.append(trial)
            path.write_text(json.dumps(dict(seed=seed,gain=gain,source=digest(Path(__file__)),trials=trials)))
            print(seed,gain,'verified',flush=True)


def drill(f,tasks,out):
    bundle = load(PREVIOUS/'11',11)
    prev = bundle['versions'][-1]
    damaged = copy.deepcopy(prev)
    # Simulated failure: disable the local dynamics output heads, leaving the motor intact.
    for k,v in damaged['tree']['weights'].items():
        if k.startswith('leaves.') and '.4.' in k:
            v.zero_()
    assert identity(prev)!=identity(damaged)
    runs = {}
    scores = {}
    for key,v in [('active',damaged),('previous',prev)]:
        loop = make_loop(bundle,v,'online')
        runs[key]=[]
        for i,t in enumerate(tasks['stream'][:10]):
            trial = execute(loop,item(f,t),i,1.,'online')
            replay(f,t,trial,1.,'online',i)
            runs[key].append(trial)
        scores[key] = metrics(v,runs[key],runs['active'])
    decision = choose(scores)
    restored = prev if decision=='previous' else damaged
    loop = make_loop(bundle,restored,'online')
    assert identity(loop.model.snapshot())==identity(restored)
    (out/'drill.json').write_text(json.dumps(dict(scores=scores,decision=decision,runs=runs)))
    return dict(scores=scores,decision=decision)


def report(root,out):
    torch.set_num_threads(1)
    with h5py.File(root/TASKS['pusht']) as f:
        tasks = panels(f)
        result = {'drill':drill(f,tasks,out)}
    families = np.array([t['group'] for t in tasks['test']])
    for gain in GAINS:
        def get(mode):
            data = [json.loads((out/str(seed)/f'{mode}-{gain}.json').read_text()) for seed in SEEDS]
            if mode=='short':
                assert all(d['source']==digest(Path(__file__)) for d in data)
            return np.array([[int(r['success']) for r in d['trials']] for d in data])
        short = get('short')
        result[str(gain)]=dict(short_hits=short.sum(1).tolist(),
                              reflex_minus_short=paired(get('reflex'),short,families),
                              short_minus_drive=paired(short,get('drive'),families))
    (out/'supplement.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--seed',type=int,choices=SEEDS)
    args = p.parse_args()
    if args.seed is None:
        report(args.root,args.out)
    else:
        check_seed(args.root,args.seed,args.out)
