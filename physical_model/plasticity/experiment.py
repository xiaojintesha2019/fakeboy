"""Frozen panel and streaming preparation. Only the actuator sees hidden conditions."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import h5py
import numpy as np
import torch

from ..adaptive.trials import panels as old_panels, item, execute
from ..coordination.experiment import make_env, load
from ..coordination.train import AUDIT,OUT as BASE,SEEDS,TASKS,digest
from ..functions.experiment import draw,write
from ..functions.stress import sample as stress_sample
from ..functions.response import ResponseLoop
from .control import Archive,PlasticLoop

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
CASES=('normal','rotation','offset','delay','nonlinear','novel')
MODES=('previous','dense','cold','memory')


def panel(f):
    old=json.loads((AUDIT/'panel.json').read_text())
    groups=json.loads((AUDIT/'grouped/design.json').read_text())
    blocked=set(sum(old['groups'].values(),[]))
    prev=json.loads((BASE/'11/protocol.json').read_text())
    for tasks in [prev['tasks'],groups['tasks'],*old_panels(f).values(),*draw(f).values(),stress_sample(f)]:
        blocked.update(t['episode'] for t in tasks)
    fam=np.asarray(groups['groups'])
    earlier=draw(f)
    rng=np.random.default_rng(824913)
    starts=np.flatnonzero(f['step_idx'][:].ravel()==0)
    lengths=np.diff(np.r_[starts,len(f['state'])])
    splits={}
    for part,label,n in [('adapt','accept',2),('test','test',1)]:
        selected=sorted(set(t['group'] for t in earlier[label]))
        assert len(selected)==30
        rows=[]
        for g in np.tile(selected,n):
            candidates=[e for e in np.flatnonzero((fam==g)&(lengths>25)) if e not in blocked]
            e=int(rng.choice(candidates))
            blocked.add(e)
            row=int(starts[e]+rng.integers(lengths[e]-25))
            assert f['episode_idx'][row]==f['episode_idx'][row+25]==e
            rows.append(dict(group=int(g),episode=e,row=row))
        rng.shuffle(rows)
        splits[part]=rows
    assert not {t['group'] for t in splits['adapt']}&{t['group'] for t in splits['test']}
    return splits


class Channel:
    def __init__(self,env,case):
        self.env,self.case=env,case
        self.prev=np.zeros(2)
        self.render,self.close=env.render,env.close

    def step(self,a):
        u=np.asarray(a,dtype='d')
        x,y=u
        if self.case=='normal':
            v=u
        elif self.case=='rotation':
            v=np.array([.69*x-.4*y,.4*x+.69*y])
        elif self.case=='offset':
            v=np.array([.73*x-.22*y+.075,.22*x+.73*y])
        elif self.case=='delay':
            v=.61*u+.39*self.prev
        elif self.case=='nonlinear':
            v=u-.47*np.abs(u)
        elif self.case=='novel':
            # No saturation or two-pole primitive is supplied to the learner.
            v=np.tanh(np.array([1.25*x+.42*y,-.32*x+.67*y]))*.86+.10*self.prev
        else:
            raise ValueError(self.case)
        self.prev=u.copy()
        return self.env.step(v.clip(-1,1).astype('f'))


def act(policy,example,i,case):
    def factory(*args):
        return Channel(make_env(*args),case)
    # This patch is local to the seed's single-threaded worker process.
    with patch('physical_model.adaptive.trials.make_env',factory):
        return execute(policy,example,i,1.,'fixed')


def loop(bundle,mode,state):
    if mode=='previous':
        return ResponseLoop(bundle,('axis','turn'))
    if mode not in MODES:
        raise ValueError(mode)
    archive=Archive(state) if mode=='memory' else None
    return PlasticLoop(bundle,archive=archive,dense=mode=='dense')


def run(root,seed,out):
    torch.set_num_threads(1)
    folder=out/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    bundle=load(BASE/str(seed),seed)
    with h5py.File(root/TASKS['pusht']) as f:
        tasks=panel(f)
        stamp=dict(seed=seed,tasks=tasks,base=digest(BASE/str(seed)/'weights.pt'),
                   sources={n:digest(HERE/n) for n in ['protocol.md','experiment.py','control.py','library.py']})
        path=folder/'manifest.json'
        if path.exists():
            assert json.loads(path.read_text())==stamp
        else:
            write(path,stamp)
        bankfile=folder/'archive.json'
        if not bankfile.exists():
            memory=Archive()
            policy=PlasticLoop(bundle,archive=memory)
            runs=[]
            for i,t in enumerate(tasks['adapt']):
                case=CASES[1+i%4]
                r=act(policy,item(f,t),i,case)
                events=memory.finish(r['success'],policy.evidence)
                runs.append(dict(case=case,trial=r,events=events))
            write(bankfile,dict(state=memory.state,runs=runs))
        print(seed,'frozen',flush=True)
        examples=[item(f,t) for t in tasks['test']]
    bank=json.loads(bankfile.read_text())['state']
    for case in CASES:
        for mode in MODES:
            path=folder/f'{case}-{mode}.json'
            if path.exists():
                assert json.loads(path.read_text())['archive']==digest(bankfile)
                continue
            policy=loop(bundle,mode,bank)
            records=[act(policy,example,i,case) for i,example in enumerate(examples)]
            if mode=='memory':
                assert policy.archive.state==bank
            write(path,dict(archive=digest(bankfile),trials=records))
        print(seed,case,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    run(args.root,args.seed,args.out)
