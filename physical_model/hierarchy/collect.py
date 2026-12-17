"""Generate fixed development and final panels without recursively reading old datasets."""
import argparse
from pathlib import Path
import h5py
import numpy as np
import torch
from ..attributes.experiment import (OUT as OLD,SRC,PREV,SEEDS,CASES,TASKS,AUDIT,read,write,digest,
    setup,prepare,item,trial,PropertyLoop,Bank)

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
DEV=('normal','inertia','compound','load','drag')


def panels(f):
    group=read(AUDIT/'grouped/design.json')
    used=set(sum(read(AUDIT/'panel.json')['groups'].values(),[]))
    def exclude(rows):
        if isinstance(rows,dict):
            for v in rows.values():
                exclude(v)
        else:
            used.update(t['episode'] for t in rows)
    exclude(group['tasks'])
    for stage,filename in [('coordination','protocol'),('adaptive','protocol'),('functions','manifest'),
        ('functions','stress'),('plasticity','manifest'),('micrograph','manifest'),
        ('coevolution','manifest'),('concepts','manifest'),('recognition','model'),('goal_context','model'),
        ('relations','model'),('compounds','model'),('attributes','model')]:
        meta=read(HERE.parent/stage/'results'/'11'/(filename+'.json'))
        if stage=='recognition':
            meta=meta['stamp']
        data=meta['panel' if stage=='adaptive' else 'tasks']
        exclude(data)
        if stage=='concepts':
            dev=sorted({t['group'] for t in data['dev']})
            test=sorted({t['group'] for t in data['test']})
    assert len(set(dev+test))==60
    starts=np.flatnonzero(f['step_idx'][:].ravel()==0)
    lengths=np.diff(np.r_[starts,len(f['state'])])
    family=np.array(group['groups'])
    rng=np.random.default_rng(781309)
    dev=rng.permutation(dev)
    result={}
    for part,groups,n in [('train',dev[:20],6),('valid',dev[20:],6),('test',test,1)]:
        rows=[]
        for g in np.tile(groups,n):
            pool=[int(e) for e in np.flatnonzero((family==g)&(lengths>=26)) if e not in used]
            e=int(rng.choice(pool))
            used.add(e)
            r=int(starts[e]+rng.integers(lengths[e]-25))
            assert f['episode_idx'][r]==f['episode_idx'][r+25]==e
            rows.append(dict(group=int(g),episode=e,row=r))
        rng.shuffle(rows)
        result[part]=rows
    return result


def load(seed):
    m,roles,graph=setup(seed)
    base=OLD/str(seed)
    hashes=read(base/'verified.json')
    for k in ('model.json','bank.json'):
        assert digest(base/k)==hashes[k]
    old=read(base/'model.json')
    assert all(digest(HERE.parent/k)==v for k,v in old['hashes'].items())
    bundle,archive=prepare(seed)
    return (bundle,archive,graph,seed,m,roles),read(PREV/str(seed)/'model.json')['net'],read(base/'bank.json')


def args():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--verify',action='store_true')
    return p.parse_args()


def collect(a):
    torch.set_num_threads(1)
    folder=a.out/str(a.seed)
    folder.mkdir(exist_ok=True,parents=True)
    base,net,bank=load(a.seed)
    with h5py.File(a.root/TASKS['pusht']) as f:
        tasks=panels(f)
        stamp=dict(seed=a.seed,tasks=tasks,collector=digest(Path(__file__)),
                   bank=digest(OLD/str(a.seed)/'bank.json'),net=digest(PREV/str(a.seed)/'model.json'))
        path=folder/'manifest.json'
        if path.exists():
            assert read(path)==stamp
        else:
            write(path,stamp)
        loop=PropertyLoop(*base,net=net,bank=Bank(bank))
        for part in ('train','valid'):
            path=folder/(part+'.json')
            if path.exists():
                continue
            rows=[trial(loop,item(f,t),i,DEV[i%len(DEV)]) for i,t in enumerate(tasks[part])]
            write(path,rows)
            print(a.seed,part,len(rows),flush=True)


if __name__=='__main__':
    collect(args())
