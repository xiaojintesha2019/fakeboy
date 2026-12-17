"""Paired experience for terminal credit, isolated from future evaluation."""
import argparse
from pathlib import Path
import h5py
import numpy as np
import torch
from ..coevolution.experiment import (SEEDS,TASKS,CASES,TRAIN,prepare,policy,trial,item,
    panels,AUDIT,BASE,old_panels,draw,stress_sample,panel,sample,digest,read,write,
    manifest as prior_manifest)

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
CONDITIONS=('normal',*TRAIN)


def split(f):
    old=panels(f)
    group=read(AUDIT/'grouped/design.json')
    used=set(sum(read(AUDIT/'panel.json')['groups'].values(),[]))
    for ts in [group['tasks'],read(BASE/'11/protocol.json')['tasks'],*old_panels(f).values(),
               *draw(f).values(),stress_sample(f),*panel(f).values(),*sample(f).values(),*old.values()]:
        used.update(t['episode'] for t in ts)
    starts=np.flatnonzero(f['step_idx'][:].ravel()==0)
    lengths=np.diff(np.r_[starts,len(f['state'])])
    family=np.array(group['groups'])
    rng=np.random.default_rng(1582374)
    tasks={}
    for key,n in [('dev',6),('test',1)]:
        pool=sorted({t['group'] for t in old[key]})
        rows=[]
        for g in np.tile(pool,n):
            available=[int(e) for e in np.flatnonzero((family==g)&(lengths>=26)) if e not in used]
            e=int(rng.choice(available))
            used.add(e)
            r=int(starts[e]+rng.integers(lengths[e]-25))
            assert f['episode_idx'][r]==f['episode_idx'][r+25]==e
            rows.append(dict(row=r,group=int(g),episode=e))
        rng.shuffle(rows)
        tasks[key]=rows
    assert len({t['group'] for ts in tasks.values() for t in ts})==60
    return tasks


def manifest(seed,tasks):
    stamp=prior_manifest(seed,tasks)
    stamp['collector']=digest(Path(__file__))
    return stamp


def collect(root,out,seed):
    torch.set_num_threads(1)
    folder=out/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    bundle,bank=prepare(seed)
    with h5py.File(root/TASKS['pusht']) as f:
        tasks=split(f)
        path=folder/'manifest.json'
        stamp=manifest(seed,tasks)
        if path.exists():
            assert read(path)==stamp
        else:
            write(path,stamp)
        examples=[item(f,t) for t in tasks['dev']]
    for mode in ('joint','frozen'):
        path=folder/f'dev-{mode}.json'
        if not path.exists():
            agent=policy(bundle,bank,seed,mode)
            rows=[trial(agent,t,i,CONDITIONS[i%len(CONDITIONS)]) for i,t in enumerate(examples)]
            assert agent.archive.state==bank
            write(path,rows)
            print(seed,mode,len(rows),flush=True)


def arguments():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('seed',type=int,choices=SEEDS)
    parser.add_argument('--out',type=Path,default=OUT)
    return parser.parse_args()


if __name__=='__main__':
    args=arguments()
    collect(args.root,args.out,args.seed)
