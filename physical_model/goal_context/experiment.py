"""Matched conditions for goal-conditioned multi-concept planning."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import h5py
import numpy as np
import torch
from ..recognition.experiment import (OUT as PRIOR,OLD,SEEDS,TASKS,fresh,split,read,write,digest,
    Concepts,Matcher,prepare,item,panels,AUDIT,BASE,old_panels,draw,stress_sample,panel,sample)
from ..micrograph.experiment import Plant,make_env,execute
from ..coevolution.experiment import PREVIOUS
from .control import GoalLoop,learn_roles

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
CASES=('normal','inertia','compound','unseen','switch')
MODES=('prior','single','similar','context')


def tasks(f):
    previous=fresh(f)
    group=read(AUDIT/'grouped/design.json')
    used=set(sum(read(AUDIT/'panel.json')['groups'].values(),[]))
    for ts in [group['tasks'],read(BASE/'11/protocol.json')['tasks'],*old_panels(f).values(),
               *draw(f).values(),stress_sample(f),*panel(f).values(),*sample(f).values(),
               *panels(f).values(),*split(f).values(),previous]:
        used.update(t['episode'] for t in ts)
    starts=np.flatnonzero(f['step_idx'][:].ravel()==0)
    lengths=np.diff(np.r_[starts,len(f['state'])])
    family=np.array(group['groups'])
    rng=np.random.default_rng(821014)
    rows=[]
    for g in sorted(t['group'] for t in previous):
        e=int(rng.choice([e for e in np.flatnonzero((family==g)&(lengths>=26)) if e not in used]))
        r=int(starts[e]+rng.integers(lengths[e]-25))
        assert f['episode_idx'][r]==f['episode_idx'][r+25]==e
        rows.append(dict(group=g,episode=e,row=r))
    rng.shuffle(rows)
    return rows


class Switch(Plant):
    def __init__(self,env):
        super().__init__(env,'normal')
        self.n=0

    def step(self,u):
        if self.n==15:
            self.case='inertia'
        self.n+=1
        return super().step(u)


def trial(loop,example,i,case):
    def factory(*args):
        env=make_env(*args)
        return Switch(env) if case=='switch' else Plant(env,case)
    with patch('physical_model.adaptive.trials.make_env',factory):
        return execute(loop,example,i,1.,'fixed')


def setup(seed):
    prior=PRIOR/str(seed)
    source=OLD/str(seed)
    old=read(prior/'model.json')
    assert digest(prior/'model.json')==read(prior/'verified.json')['model.json']
    assert all(digest(HERE.parent/k)==v for k,v in old['stamp']['hashes'].items())
    m=Matcher(Concepts.load(read(source/'concept.json')),old['info'])
    roles=learn_roles(m,read(source/'dev-joint.json'))
    graph=read(PREVIOUS/str(seed)/'graphs.json')['recurrent']['selected']
    return m,roles,graph


def run(root,seed,out,verify):
    torch.set_num_threads(1)
    folder=out/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    m,roles,graph=setup(seed)
    bundle,archive=prepare(seed)
    with h5py.File(root/TASKS['pusht']) as f:
        panel=tasks(f)
        examples=[item(f,t) for t in panel]
    paths=[HERE/k for k in ('control.py','experiment.py','protocol.md')]
    paths+=[PRIOR/str(seed)/'model.json',BASE/str(seed)/'weights.pt',PREVIOUS/str(seed)/'graphs.json']
    stamp=dict(tasks=panel,roles=roles,hashes={p.relative_to(HERE.parent).as_posix():digest(p) for p in paths})
    model=folder/'model.json'
    if model.exists() or verify:
        assert read(model)==stamp
    else:
        write(model,stamp)
    hashes={model.name:digest(model)}
    for j,case in enumerate(CASES):
        for mode in MODES[j%4:]+MODES[:j%4]:
            path=folder/f'{case}-{mode}.json'
            if verify or not path.exists():
                loop=GoalLoop(bundle,archive,graph,seed,m,roles,mode)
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
