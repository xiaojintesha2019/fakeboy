"""Evaluate inherited relations and the new independent population on matched episodes."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from ..relations.experiment import (OUT as PREV,tasks as old,previous,setup,trial,OLD,
    BASE,SEEDS,TASKS,prepare,item,read,write,digest,fresh,split,panels,
    AUDIT,old_panels,draw,stress_sample,panel,sample,RelationLoop)
from .model import samples,generate,connect,Population,communicate,aggregate

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
MODES=('prior','private','scrambled','linked')
CASES=('normal','compound','unseen')


def tasks(f):
    prior=old(f)
    group=read(AUDIT/'grouped/design.json')
    used=set(sum(read(AUDIT/'panel.json')['groups'].values(),[]))
    for ts in [group['tasks'],read(BASE/'11/protocol.json')['tasks'],*old_panels(f).values(),
               *draw(f).values(),stress_sample(f),*panel(f).values(),*sample(f).values(),
               *panels(f).values(),*split(f).values(),fresh(f),previous(f),prior]:
        used.update(t['episode'] for t in ts)
    starts=np.flatnonzero(f['step_idx'][:].ravel()==0)
    lengths=np.diff(np.r_[starts,len(f['state'])])
    family=np.array(group['groups'])
    rng=np.random.default_rng(715202)
    result=[]
    for g in sorted(t['group'] for t in prior):
        e=int(rng.choice([e for e in np.flatnonzero((family==g)&(lengths>=26)) if e not in used]))
        r=int(starts[e]+rng.integers(lengths[e]-25))
        assert f['episode_idx'][r]==f['episode_idx'][r+25]==e
        result.append(dict(group=g,episode=e,row=r))
    rng.shuffle(result)
    return result


class CompoundLoop(RelationLoop):
    def __init__(self,*args,net,population,variant):
        if variant not in MODES[1:]:
            raise ValueError(variant)
        self.population=Population(population)
        self.communication=variant
        super().__init__(*args,net=net,mode='learned')

    def reset(self):
        super().reset()
        self.population.reset()

    @torch.no_grad()
    def complete(self,y,valid=True):
        b=super().complete(y,valid)
        if self.previous is None:
            self.population.reset()
            return b
        a=b['allocation']
        gates,local,_=self.population.step(self.previous,a['contact'])
        pred=communicate(self.population.net,gates,local,self.communication)
        z=aggregate(gates,pred)
        # Predicted retreat increases the relative priority of controlling object pose.
        correction=z[:3].copy()
        correction[1:]-=.25*z[3]
        conf=float(np.mean(a['reliability']))*min(1.,float(gates.max())/.15)
        cost=np.array(a['cost'])*(1+.15*conf*np.tanh(correction))
        b['compound']=dict(base=a['cost'],estimate=z.tolist(),private=aggregate(gates,local).tolist(),
                           peak=int(gates.argmax()),confidence=conf)
        a['cost']=(cost/cost.mean()).tolist()
        return b


def build(seed):
    matcher,roles,graph=setup(seed)
    folder=OLD/str(seed)
    src=PREV/str(seed)
    assert digest(src/'model.json')==read(src/'verified.json')['model.json']
    old_model=read(src/'model.json')
    assert all(digest(HERE.parent/k)==v for k,v in old_model['hashes'].items())
    dev=read(folder/'manifest.json')['tasks']['dev']
    data=samples(read(folder/'dev-joint.json'),[t['group'] for t in dev],matcher)
    population=connect(*generate(data,old_model['net']))
    return matcher,roles,graph,old_model['net'],population


def run(root,seed,out,verify):
    torch.set_num_threads(1)
    folder=out/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    matcher,roles,graph,net,population=build(seed)
    bundle,archive=prepare(seed)
    with h5py.File(root/TASKS['pusht']) as f:
        panel=tasks(f)
        examples=[item(f,t) for t in panel]
    paths=[HERE/k for k in ('model.py','experiment.py','protocol.md')]+[PREV/str(seed)/'model.json']
    stamp=dict(tasks=panel,population=population,
               hashes={p.relative_to(HERE.parent).as_posix():digest(p) for p in paths})
    model=folder/'model.json'
    if model.exists() or verify:
        assert read(model)==stamp
    else:
        write(model,stamp)
    hashes={model.name:digest(model)}
    for j,case in enumerate(CASES):
        for mode in MODES[j:]+MODES[:j]:
            path=folder/f'{case}-{mode}.json'
            if verify or not path.exists():
                args=bundle,archive,graph,seed,matcher,roles
                if mode=='prior':
                    loop=RelationLoop(*args,net=net,mode='learned')
                else:
                    loop=CompoundLoop(*args,net=net,population=population,variant=mode)
                    assert loop.communication==mode
                records=[trial(loop,t,i,case) for i,t in enumerate(examples)]
                assert loop.archive.state==archive
                if verify:
                    assert json.loads(json.dumps(records,allow_nan=False))==read(path)['trials']
                else:
                    write(path,dict(model=hashes[model.name],trials=records))
            assert read(path)['model']==hashes[model.name]
            hashes[path.name]=digest(path)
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
