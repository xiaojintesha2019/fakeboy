"""Matched closed-loop controls. New episodes, fixed controller and memory sources."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from ..goal_context.experiment import (tasks as previous,setup,GoalLoop,trial,CASES,OLD,
    PRIOR,BASE,PREVIOUS,SEEDS,TASKS,prepare,item,read,write,digest,fresh,split,panels,
    AUDIT,old_panels,draw,stress_sample,panel,sample)
from .network import RelationLoop,dataset,train

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
MODES=('context','isolated','shuffled','learned')


def tasks(f):
    prior=previous(f)
    group=read(AUDIT/'grouped/design.json')
    used=set(sum(read(AUDIT/'panel.json')['groups'].values(),[]))
    for ts in [group['tasks'],read(BASE/'11/protocol.json')['tasks'],*old_panels(f).values(),
               *draw(f).values(),stress_sample(f),*panel(f).values(),*sample(f).values(),
               *panels(f).values(),*split(f).values(),fresh(f),prior]:
        used.update(t['episode'] for t in ts)
    starts=np.flatnonzero(f['step_idx'][:].ravel()==0)
    lengths=np.diff(np.r_[starts,len(f['state'])])
    family=np.array(group['groups'])
    rng=np.random.default_rng(357191)
    result=[]
    for g in sorted(t['group'] for t in prior):
        e=int(rng.choice([e for e in np.flatnonzero((family==g)&(lengths>=26)) if e not in used]))
        r=int(starts[e]+rng.integers(lengths[e]-25))
        assert f['episode_idx'][r]==f['episode_idx'][r+25]==e
        result.append(dict(group=g,episode=e,row=r))
    rng.shuffle(result)
    return result


def build(seed):
    matcher,roles,graph=setup(seed)
    folder=OLD/str(seed)
    dev=read(folder/'manifest.json')['tasks']['dev']
    samples=dataset(read(folder/'dev-joint.json'),[t['group'] for t in dev],matcher)
    net=train(samples,seed)
    return matcher,roles,graph,net


def run(root,seed,out,verify):
    torch.set_num_threads(1)
    folder=out/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    m,roles,graph,net=build(seed)
    bundle,archive=prepare(seed)
    with h5py.File(root/TASKS['pusht']) as f:
        panel=tasks(f)
        examples=[item(f,t) for t in panel]
    paths=[HERE/k for k in ('network.py','experiment.py','protocol.md')]
    paths+=[PRIOR/str(seed)/'model.json',BASE/str(seed)/'weights.pt',PREVIOUS/str(seed)/'graphs.json',
            OLD/str(seed)/'manifest.json',OLD/str(seed)/'dev-joint.json',
            HERE.parent/'goal_context/control.py',HERE.parent/'goal_context/experiment.py']
    stamp=dict(tasks=panel,roles=roles,net=net,
               hashes={p.relative_to(HERE.parent).as_posix():digest(p) for p in paths})
    model=folder/'model.json'
    if model.exists() or verify:
        assert read(model)==stamp
    else:
        write(model,stamp)
    print(seed,net['samples'],[len(u['edges']) for u in net['units']],flush=True)
    hashes={model.name:digest(model)}
    for j,case in enumerate(CASES):
        for mode in MODES[j%4:]+MODES[:j%4]:
            path=folder/f'{case}-{mode}.json'
            if verify or not path.exists():
                args=bundle,archive,graph,seed,m,roles
                loop=GoalLoop(*args,'context') if mode=='context' else RelationLoop(*args,net=net,mode=mode)
                if mode!='context':
                    assert loop.relation_mode==mode and loop.mode=='joint'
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
