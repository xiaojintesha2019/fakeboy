"""Train from compound responses and evaluate with no compound calls in the attribute arm."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import h5py
import numpy as np
import torch
from ..compounds.experiment import (OUT as SRC,tasks as prior_tasks,CompoundLoop,RelationLoop,
    old,previous,setup,trial,OLD,PREV,BASE,SEEDS,TASKS,CASES,prepare,item,read,write,digest,
    fresh,split,panels,AUDIT,old_panels,draw,stress_sample,panel,sample)
from ..compounds.model import Population
from ..concepts.memory import signature
from .learn import examples,discover
from .runtime import Bank,features

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
MODES=('prior','compound','direct','attribute')


def tasks(f):
    prior=prior_tasks(f)
    group=read(AUDIT/'grouped/design.json')
    used=set(sum(read(AUDIT/'panel.json')['groups'].values(),[]))
    for ts in [group['tasks'],read(BASE/'11/protocol.json')['tasks'],*old_panels(f).values(),
               *draw(f).values(),stress_sample(f),*panel(f).values(),*sample(f).values(),
               *panels(f).values(),*split(f).values(),fresh(f),previous(f),old(f),prior]:
        used.update(t['episode'] for t in ts)
    starts=np.flatnonzero(f['step_idx'][:].ravel()==0)
    lengths=np.diff(np.r_[starts,len(f['state'])])
    family=np.array(group['groups'])
    rng=np.random.default_rng(417288)
    result=[]
    for g in sorted(t['group'] for t in prior):
        pool=[int(e) for e in np.flatnonzero((family==g)&(lengths>=26)) if e not in used]
        e=int(rng.choice(pool))
        used.add(e)
        r=int(starts[e]+rng.integers(lengths[e]-25))
        assert f['episode_idx'][r]==f['episode_idx'][r+25]==e
        result.append(dict(group=g,episode=e,row=r))
    rng.shuffle(result)
    return result


class PropertyLoop(RelationLoop):
    def __init__(self,*args,net,bank=None,direct=None):
        if (bank is None)==(direct is None):
            raise ValueError('Choose one predictive model')
        self.bank=bank
        self.direct=direct
        super().__init__(*args,net=net,mode='learned')

    def clear_units(self):
        self.trace=np.zeros(7)
        if self.bank is not None:
            self.bank.reset()

    def reset(self):
        super().reset()
        self.clear_units()

    @torch.no_grad()
    def complete(self,y,valid=True):
        if self.pending is None:
            raise RuntimeError('No issued block')
        before=self.pending[0]
        b=super().complete(y,valid)
        if self.previous is None:
            self.clear_units()
            return b
        a=b['allocation']
        k=signature(b['expected'],b['measured'],(y[2:].double()-before[2:].double()).numpy(),
                    b['evolution']['progress'])
        x=np.r_[k,a['contact']]
        if self.bank is not None:
            values,z=self.bank.step(x)
        else:
            values,z={},features(x,self.trace)@self.direct
            self.trace=.55*self.trace+.45*x
        drive=z[:3].copy()
        drive[1:]-=.25*z[3]
        conf=float(np.mean(a['reliability']))
        cost=np.array(a['cost'])*(1+.15*conf*np.tanh(drive))
        b['properties']=dict(input=x.tolist(),activations=values,estimate=z.tolist(),base=a['cost'])
        a['cost']=(cost/cost.mean()).tolist()
        return b


def build(seed):
    matcher,roles,graph=setup(seed)
    folder=OLD/str(seed)
    src=SRC/str(seed)
    assert digest(src/'model.json')==read(src/'verified.json')['model.json']
    source=read(src/'model.json')
    assert all(digest(HERE.parent/k)==v for k,v in source['hashes'].items())
    net=read(PREV/str(seed)/'model.json')['net']
    population=source['population']
    dev=read(folder/'manifest.json')['tasks']['dev']
    data=examples(read(folder/'dev-joint.json'),[t['group'] for t in dev],matcher)
    bank,proof=discover(population,data)
    return matcher,roles,graph,net,population,bank,proof


def run(root,seed,out,verify):
    torch.set_num_threads(1)
    folder=out/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    matcher,roles,graph,net,population,bank,proof=build(seed)
    bundle,archive=prepare(seed)
    with h5py.File(root/TASKS['pusht']) as f:
        panel=tasks(f)
        data=[item(f,t) for t in panel]
    assert not set(t['group'] for t in panel)&set(t['group'] for t in read(
        OLD/str(seed)/'manifest.json')['tasks']['dev'])
    paths=[HERE/k for k in ('learn.py','runtime.py','experiment.py','protocol.md')]
    paths+=[SRC/str(seed)/'model.json',OLD/str(seed)/'dev-joint.json',BASE/str(seed)/'weights.pt']
    model=dict(tasks=panel,proof=proof,hashes={p.relative_to(HERE.parent).as_posix():digest(p) for p in paths})
    hashes={}
    for filename,obj in [('bank.json',bank),('model.json',model)]:
        dst=folder/filename
        if verify or dst.exists():
            assert read(dst)==obj
        else:
            write(dst,obj)
        hashes[filename]=digest(dst)
    for j,case in enumerate(CASES):
        for mode in MODES[j:]+MODES[:j]:
            dst=folder/f'{case}-{mode}.json'
            if verify or not dst.exists():
                args=bundle,archive,graph,seed,matcher,roles
                if mode=='prior':
                    loop=RelationLoop(*args,net=net,mode='learned')
                elif mode=='compound':
                    loop=CompoundLoop(*args,net=net,population=population,variant='linked')
                elif mode=='direct':
                    loop=PropertyLoop(*args,net=net,direct=np.array(proof['direct']))
                else:
                    loop=PropertyLoop(*args,net=net,bank=Bank.load(folder/'bank.json'))
                def play():
                    return [trial(loop,t,i,case) for i,t in enumerate(data)]
                if mode=='attribute':
                    with patch.object(Population,'step',side_effect=AssertionError('compound dependency')):
                        records=play()
                else:
                    records=play()
                assert loop.archive.state==archive
                if verify:
                    assert json.loads(json.dumps(records,allow_nan=False))==read(dst)['trials']
                else:
                    write(dst,dict(model=hashes['model.json'],bank=hashes['bank.json'],trials=records))
            log=read(dst)
            assert log['model']==hashes['model.json'] and log['bank']==hashes['bank.json']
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
