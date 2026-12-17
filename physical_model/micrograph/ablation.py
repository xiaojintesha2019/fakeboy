"""Exploratory control: zero the selected decay coefficients without re-searching."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import h5py
import torch
from .experiment import OUT,SEEDS,CASES,TASKS,prepare,item,trial,write,digest,GraphLoop,sample
from .graph import unpack


def remove_memory(graph):
    return unpack([(*node[:4],0.) for node in graph])


def run(root,out,seed):
    torch.set_num_threads(1)
    folder=out/str(seed)
    model=folder/'graphs.json'
    graph=remove_memory(json.loads(model.read_text())['recurrent']['selected'])
    policy=GraphLoop(*prepare(seed),graph)
    with h5py.File(root/TASKS['pusht']) as f:
        tasks=sample(f)
        assert tasks==json.loads((folder/'manifest.json').read_text())['tasks']
        examples=[item(f,t) for t in tasks['test']]
    for case in CASES:
        path=folder/f'{case}-stripped.json'
        if path.exists():
            continue
        start=perf_counter()
        records=[trial(policy,data,i,case) for i,data in enumerate(examples)]
        write(path,dict(trials=records,graphs=digest(model),source=digest(Path(__file__)),
                        seconds=perf_counter()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    run(args.root,args.out,args.seed)
