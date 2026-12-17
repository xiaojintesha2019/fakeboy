"""Same motor, archive and tasks across internal cell variants."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
import h5py
import torch
from ..plasticity.experiment import (AUDIT,BASE,OUT as OLD,SEEDS,TASKS,digest,panel,
    old_panels,draw,stress_sample,make_env,load,item,execute,write)
from ..plasticity.control import PlasticLoop,Archive
from .graph import STATIC
from .control import GraphLoop
from .evolve import sequence,evolve

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
TRAIN=('inertia','load','compound','drag')
CASES=('normal','inertia','load','compound','unseen')
MODES=('prior','static','feedforward','recurrent')


def sample(f):
    previous=panel(f)
    old=json.loads((AUDIT/'panel.json').read_text())
    group=json.loads((AUDIT/'grouped/design.json').read_text())
    exclude=set(sum(old['groups'].values(),[]))
    for tasks in [group['tasks'],json.loads((BASE/'11/protocol.json').read_text())['tasks'],
                  *old_panels(f).values(),*draw(f).values(),stress_sample(f),*previous.values()]:
        exclude.update(t['episode'] for t in tasks)
    fam=np.array(group['groups'])
    starts=np.flatnonzero(f['step_idx'][:].ravel()==0)
    lengths=np.diff(np.r_[starts,len(f['state'])])
    rng=np.random.default_rng(1067421)
    adapt=rng.permutation(sorted({t['group'] for t in previous['adapt']}))
    test=sorted({t['group'] for t in previous['test']})
    result={}
    for part,pool in [('train',np.tile(adapt[:20],2)),('valid',np.tile(adapt[20:],2)),('test',test)]:
        rows=[]
        for g in pool:
            candidates=[int(e) for e in np.flatnonzero((fam==g)&(lengths>=26)) if e not in exclude]
            e=int(rng.choice(candidates))
            exclude.add(e)
            r=int(starts[e]+rng.integers(lengths[e]-25))
            assert f['episode_idx'][r]==f['episode_idx'][r+25]==e
            rows.append(dict(row=r,episode=e,group=int(g)))
        rng.shuffle(rows)
        result[part]=rows
    assert len({t['group'] for ts in result.values() for t in ts})==60
    return result


class Plant:
    """The controller gets neither the transform name nor the state of the plant."""
    def __init__(self,env,case):
        self.env,self.case=env,case
        self.render,self.close=env.render,env.close
        self.h=np.zeros(2)
        self.h2=np.zeros(2)

    def step(self,action):
        u=np.asarray(action,dtype='d')
        self.h=.72*self.h+.28*u
        self.h2=.55*self.h2+.45*self.h
        if self.case=='normal':
            v=u
        elif self.case=='inertia':
            v=.32*u+.68*self.h
        elif self.case=='load':
            v=np.tanh(u*2)*.54+abs(u)*.27
        elif self.case=='compound':
            v=.60*u+.35*self.h-.43*abs(self.h)
        elif self.case=='drag':
            v=u-.64*u*np.linalg.norm(u)
        elif self.case=='unseen':
            v=.45*u+.55*self.h2+.2*np.array([-u[1],u[0]])
        else:
            raise ValueError(self.case)
        return self.env.step(v.clip(-1,1).astype('f'))


def trial(policy,example,i,case):
    def factory(*args):
        return Plant(make_env(*args),case)
    with patch('physical_model.adaptive.trials.make_env',factory):
        return execute(policy,example,i,1.,'fixed')


def prepare(seed):
    bundle=load(BASE/str(seed),seed)
    bank=json.loads((OLD/str(seed)/'archive.json').read_text())['state']
    return bundle,bank


def run(root,out,seed):
    torch.set_num_threads(1)
    folder=out/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    bundle,bank=prepare(seed)
    prior=PlasticLoop(bundle,archive=Archive(bank))
    with h5py.File(root/TASKS['pusht']) as f:
        tasks=sample(f)
        stamp=dict(seed=seed,tasks=tasks,base=digest(BASE/str(seed)/'weights.pt'),
                   archive=digest(OLD/str(seed)/'archive.json'),
                   source={k:digest(HERE/k) for k in ['experiment.py','control.py','graph.py','evolve.py','protocol.md']})
        path=folder/'manifest.json'
        if path.exists():
            assert json.loads(path.read_text())==stamp
        else:
            write(path,stamp)
        datasets={}
        for part in ('train','valid'):
            path=folder/(part+'.json')
            if not path.exists():
                records=[trial(prior,item(f,t),i,TRAIN[i%4]) for i,t in enumerate(tasks[part])]
                write(path,records)
            datasets[part]=sequence(json.loads(path.read_text()))
        model=folder/'graphs.json'
        if not model.exists():
            variants={}
            for mode in ('feedforward','recurrent'):
                start=perf_counter()
                log=evolve(datasets['train'],datasets['valid'],prior.linear,seed,mode=='recurrent')
                log['seconds']=perf_counter()-start
                variants[mode]=log
                print(seed,mode,log['selected'],log['valid'],flush=True)
            write(model,variants)
        variants=json.loads(model.read_text())
        examples=[item(f,t) for t in tasks['test']]
    for ci,case in enumerate(CASES):
        for mi in range(len(MODES)):
            name=MODES[(mi+ci)%len(MODES)]
            path=folder/f'{case}-{name}.json'
            if path.exists():
                assert json.loads(path.read_text())['graphs']==digest(model)
                continue
            policy=prior if name=='prior' else GraphLoop(bundle,bank,
                   STATIC if name=='static' else variants[name]['selected'])
            start=perf_counter()
            records=[trial(policy,data,i,case) for i,data in enumerate(examples)]
            assert policy.archive.state==bank
            write(path,dict(trials=records,graphs=digest(model),seconds=perf_counter()-start))
        print(seed,case,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    run(args.root,args.out,args.seed)
