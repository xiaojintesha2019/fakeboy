"""Six delayed acceptance windows and a separate frozen test."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import h5py
import torch
from ..device_check import device_for
from ..coordination.train import splits, SEEDS, TASKS, digest
from ..coordination.experiment import load
from ..benchmarks.central.experiment import samples
from .trials import (HERE, OUT, PREVIOUS, WINDOW, SCHEDULE, MODES, GAINS, panels, item, execute, make_loop)
from .selection import identity, metrics, propose, choose


def save(path,obj):
    tmp = path.with_suffix('.tmp')
    if path.suffix=='.pt':
        torch.save(obj,tmp)
    else:
        tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)


def run(root,seed,out,backend):
    torch.set_num_threads(1)
    bundle = load(PREVIOUS/str(seed),seed)
    train,_,scale,ids = splits(root)
    assert torch.equal(bundle['ids'],torch.from_numpy(ids))
    assert torch.equal(bundle['stats'],torch.from_numpy(scale))
    archive = samples(train,slice(None))
    device,adapter = device_for(backend)
    folder = out/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    with h5py.File(root/TASKS['pusht']) as f:
        panel = panels(f)
        stamp = dict(seed=seed,adapter=adapter,panel=panel,previous=digest(PREVIOUS/str(seed)/'weights.pt'),
                     source={k:digest(HERE/k) for k in ['protocol.md','reflex.py','selection.py','trials.py','experiment.py']})
        if (folder/'protocol.json').exists():
            assert stamp==json.loads((folder/'protocol.json').read_text())
        else:
            save(folder/'protocol.json',stamp)
        stream = [item(f,t) for t in panel['stream']]
    start = active = bundle['versions'][-1]
    previous,history = None,[]
    with ThreadPoolExecutor(max_workers=1) as pool:
        for j,gain in enumerate(SCHEDULE):
            path = folder/f'window-{j}.pt'
            if not path.exists():
                offset = j*WINDOW
                def play(loop):
                    return [execute(loop,stream[i],i,gain,'online') for i in range(offset,offset+WINDOW)]
                loop = make_loop(bundle,active,'online')
                candidate = pool.submit(propose,active,history[-2*WINDOW:],archive,seed+1000*j,device) if j else None
                runs = {'active':play(loop)}
                offers,info = candidate.result() if candidate else ({},{'blocks':0,'updates':{}})
                versions = {'active':active,**offers}
                if previous is not None:
                    versions['previous']=previous
                versions['fixed']=start
                by_id = {identity(active):'active'}
                sources = {'active':'active'}
                for key,v in versions.items():
                    mark = identity(v)
                    if mark not in by_id:
                        runs[key]=play(make_loop(bundle,v,'online'))
                        by_id[mark]=key
                    sources[key]=by_id[mark]
                stats = {k:metrics(v,runs[sources[k]],runs['active']) for k,v in versions.items()}
                decision = choose({k:v for k,v in stats.items() if k!='fixed'})
                save(path,dict(window=j,training_end=offset,versions=versions,info=info,runs=runs,
                               sources=sources,metrics=stats,decision=decision))
            record = torch.load(path,weights_only=True)
            assert record['window']==j and identity(record['versions']['active'])==identity(active)
            history.extend(record['runs']['active'])
            decision = record['decision']
            previous = active if decision not in ('active','previous') else None
            active = record['versions'][decision]
            print(seed,'window',j,decision,flush=True)
    with h5py.File(root/TASKS['pusht']) as f:
        examples = [item(f,t) for t in panel['test']]
    for mode in MODES:
        loop = make_loop(bundle,active if mode=='online' else start,mode)
        for gain in GAINS:
            path = folder/f'{mode}-{gain}.json'
            if path.exists():
                assert json.loads(path.read_text())['final']==identity(active)
                continue
            trials = [execute(loop,t,i,gain,mode) for i,t in enumerate(examples)]
            save(path,dict(final=identity(active),mode=mode,gain=gain,trials=trials))
            print(seed,mode,gain,'done',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('seed',type=int,choices=SEEDS)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--backend',choices=['cpu','directml'],default='directml')
    args = parser.parse_args()
    run(args.root,args.seed,args.out,args.backend)
