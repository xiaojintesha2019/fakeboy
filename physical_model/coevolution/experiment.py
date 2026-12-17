"""Locked selection on development episodes and matched Push-T testing."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import h5py
import numpy as np
import torch
from ..micrograph.experiment import (BASE,OLD,AUDIT,SEEDS,TASKS,TRAIN,CASES,OUT as PREVIOUS,
    STATIC,GraphLoop,prepare,trial,item,sample,panel,old_panels,draw,stress_sample,digest,write)
from .control import Online

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
MODES=('static','frozen','local','task','joint')


def read(path):
    return json.loads(path.read_text())


def panels(f):
    previous=sample(f)
    group=read(AUDIT/'grouped/design.json')
    exclude=set(sum(read(AUDIT/'panel.json')['groups'].values(),[]))
    for ts in [group['tasks'],read(BASE/'11/protocol.json')['tasks'],*old_panels(f).values(),
               *draw(f).values(),stress_sample(f),*panel(f).values(),*previous.values()]:
        exclude.update(t['episode'] for t in ts)
    starts=np.flatnonzero(f['step_idx'][:].ravel()==0)
    lengths=np.diff(np.r_[starts,len(f['state'])])
    families=np.array(group['groups'])
    rng=np.random.default_rng(731820)
    result={}
    for part,source,n in [('dev',previous['train']+previous['valid'],2),('test',previous['test'],1)]:
        rows=[]
        for g in np.tile(sorted({t['group'] for t in source}),n):
            pool=[e for e in np.flatnonzero((families==g)&(lengths>=26)) if e not in exclude]
            e=int(rng.choice(pool))
            exclude.add(e)
            r=int(starts[e]+rng.integers(lengths[e]-25))
            assert f['episode_idx'][r]==f['episode_idx'][r+25]==e
            rows.append(dict(row=r,episode=e,group=int(g)))
        rng.shuffle(rows)
        result[part]=rows
    assert len({t['group'] for v in result.values() for t in v})==60
    return result


def manifest(seed,tasks):
    deps=[HERE/'control.py',HERE/'experiment.py',HERE/'protocol.md',
          BASE/str(seed)/'weights.pt',OLD/str(seed)/'archive.json',PREVIOUS/str(seed)/'graphs.json']
    for name in ('micrograph','plasticity','adaptive','coordination','functions','benchmarks/dual'):
        deps.extend(sorted((HERE.parent/name).glob('*.py')))
    return dict(seed=seed,tasks=tasks,hashes={p.relative_to(HERE.parent).as_posix():digest(p) for p in deps})


def policy(bundle,bank,seed,mode):
    graph=read(PREVIOUS/str(seed)/'graphs.json')['recurrent']['selected']
    if mode in ('static','frozen'):
        return GraphLoop(bundle,bank,STATIC if mode=='static' else graph)
    return Online(bundle,bank,graph,mode,seed)


def select(dev):
    metrics={k:dict(hits=sum(t['success'] for t in trials),
                    steps=sum(len(t['actions']) for t in trials)) for k,trials in dev.items()}
    chosen=max(('frozen','joint'),key=lambda k:(metrics[k]['hits'],-metrics[k]['steps']))
    return dict(metrics=metrics,chosen=chosen)


def run(root,seed,out):
    torch.set_num_threads(1)
    folder=out/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    bundle,bank=prepare(seed)
    with h5py.File(root/TASKS['pusht']) as f:
        tasks=panels(f)
        path=folder/'manifest.json'
        stamp=manifest(seed,tasks)
        if path.exists():
            assert read(path)==stamp
        else:
            write(path,stamp)
        dev={}
        for mode in ('frozen','joint'):
            loop=policy(bundle,bank,seed,mode)
            path=folder/f'dev-{mode}.json'
            if not path.exists():
                write(path,[trial(loop,item(f,t),i,TRAIN[i%4]) for i,t in enumerate(tasks['dev'])])
            dev[mode]=read(path)
            assert loop.archive.state==bank
        decision=select(dev)
        path=folder/'selection.json'
        if not path.exists():
            write(path,decision)
        assert read(path)==decision
        print(seed,decision,flush=True)
        examples=[item(f,t) for t in tasks['test']]
    for j,case in enumerate(CASES):
        for mode in MODES[j:]+MODES[:j]:
            path=folder/f'{case}-{mode}.json'
            if path.exists():
                assert read(path)['selection']==digest(folder/'selection.json')
                continue
            loop=policy(bundle,bank,seed,mode)
            start=perf_counter()
            records=[trial(loop,t,i,case) for i,t in enumerate(examples)]
            assert loop.archive.state==bank
            write(path,dict(trials=records,seconds=perf_counter()-start,
                            selection=digest(folder/'selection.json')))
        print(seed,case,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('seed',type=int,choices=SEEDS)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    run(args.root,args.seed,args.out)
