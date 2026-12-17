"""Matched faults confined to the input of the concept reader."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import h5py
from ..concepts.collect import (OUT as OLD,SEEDS,CASES,TASKS,split,manifest,read,write,digest,
    prepare,trial,item,panels,AUDIT,BASE,old_panels,draw,stress_sample,panel,sample)
from ..concepts.experiment import agent
from .model import Concepts,Matcher,fit

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
MODES=('clean','mean','robust','intact')


def fresh(f):
    old=split(f)
    group=read(AUDIT/'grouped/design.json')
    used=set(sum(read(AUDIT/'panel.json')['groups'].values(),[]))
    for ts in [group['tasks'],read(BASE/'11/protocol.json')['tasks'],*old_panels(f).values(),
               *draw(f).values(),stress_sample(f),*panel(f).values(),*sample(f).values(),
               *panels(f).values(),*old.values()]:
        used.update(t['episode'] for t in ts)
    starts=np.flatnonzero(f['step_idx'][:].ravel()==0)
    lengths=np.diff(np.r_[starts,len(f['state'])])
    family=np.array(group['groups'])
    rng=np.random.default_rng(972421)
    rows=[]
    for g in sorted(t['group'] for t in old['test']):
        e=int(rng.choice([e for e in np.flatnonzero((family==g)&(lengths>=26)) if e not in used]))
        r=int(starts[e]+rng.integers(lengths[e]-25))
        assert f['episode_idx'][r]==f['episode_idx'][r+25]==e
        rows.append(dict(group=g,episode=e,row=r))
    assert len(set(t['group'] for t in rows))==30
    rng.shuffle(rows)
    return rows


def damage(key,kind,index,age):
    rng=np.random.default_rng([96247,index,age])
    x=np.array(key,dtype=float)
    order=rng.permutation(6)
    noise=rng.normal(0,.05,6)
    if kind in ('noise','mixed'):
        x+=noise
    if kind in ('outlier','mixed'):
        x[order[2]]+=rng.choice([-1.,1.])
    if kind in ('missing','mixed','severe'):
        x[order[:4 if kind=='severe' else 2]]=np.nan
    if kind=='outside':
        x[:]=3.
    return x


class Reader:
    def __init__(self,matcher,mode):
        self.matcher,self.mode=matcher,mode

    def retrieve(self,key):
        x=damage(key,'mixed' if self.mode in ('mean','robust') else 'clean',self.index,self.controller.age)
        if self.mode=='clean':
            return self.matcher.bank.retrieve(x)
        report=self.matcher.recognize(x,'mean' if self.mode=='mean' else 'full')
        return self.matcher.candidates(report)


def setup(root,seed):
    torch.set_num_threads(1)
    prior=OLD/str(seed)
    with h5py.File(root/TASKS['pusht']) as f:
        assert manifest(seed,split(f))==read(prior/'manifest.json')
        tasks=fresh(f)
        examples=[item(f,t) for t in tasks]
    bank=Concepts.load(read(prior/'concept.json'))
    checks=read(prior/'verified.json')['files']
    assert bank.dump()==Concepts.load(read(prior/'banks.json')['concept']).dump()
    for name in ('dev-joint.json','banks.json'):
        assert checks[name]==digest(prior/name)
    paths=[HERE/k for k in ('experiment.py','model.py','protocol.md')]
    paths+=[prior/k for k in ('dev-joint.json','concept.json','manifest.json')]
    paths+=[OLD.parent/k for k in ('experiment.py','memory.py')]
    stamp=dict(seed=seed,tasks=tasks,hashes={p.relative_to(HERE.parent).as_posix():digest(p) for p in paths})
    info=fit(read(prior/'dev-joint.json'),bank,seed)
    return stamp,examples,Matcher(bank,info),info


def execute(bundle,archive,seed,matcher,mode,case,examples):
    reader=Reader(matcher,mode)
    loop=agent(bundle,archive,seed,reader)
    reader.controller=loop
    records=[]
    for i,t in enumerate(examples):
        reader.index=i
        records.append(trial(loop,t,i,case))
    assert loop.archive.state==archive
    return records


def run(root,seed,out,verify):
    folder=out/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    stamp,examples,matcher,info=setup(root,seed)
    path=folder/'model.json'
    if verify or path.exists():
        assert read(path)==dict(stamp=stamp,info=info)
    else:
        write(path,dict(stamp=stamp,info=info))
    bundle,archive=prepare(seed)
    hashes={path.name:digest(path)}
    for j,case in enumerate(CASES):
        for mode in MODES[j%4:]+MODES[:j%4]:
            dst=folder/f'{case}-{mode}.json'
            if verify or not dst.exists():
                t=perf_counter()
                records=execute(bundle,archive,seed,matcher,mode,case,examples)
                if verify:
                    import json
                    assert json.loads(json.dumps(records,allow_nan=False))==read(dst)['trials']
                else:
                    write(dst,dict(model=hashes[path.name],seconds=perf_counter()-t,trials=records))
            assert read(dst)['model']==hashes[path.name]
            hashes[dst.name]=digest(dst)
        print(seed,case,flush=True)
    if verify:
        write(folder/'verified.json',hashes)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    run(args.root,args.seed,args.out,args.verify)
