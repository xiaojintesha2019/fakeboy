"""Learn a prior from old panels; adapt in time order using only executed outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from ..central.experiment import SEEDS, load_variant
from ..dual.experiment import PANELS, target, load_advisor
from ..evaluate import TASKS, evaluate
from ..moments import describe
from .panel import OUT, SIZE, sample, path, fingerprint
from .memory import Trust, SelectiveController, cues, penalty


def read(filename):
    return json.loads(filename.read_text())['trials']


def observe(file,row):
    return describe('pusht',[file['pixels'][row],file['pixels'][row+25]])


def initialize(root):
    # Collapse repeated seeds within each task, avoiding inflated sample counts.
    labels, rows = [], []
    for panel in PANELS:
        seeds = [11] if panel=='holdout' else SEEDS
        table = [[read(target(seed,panel,m)) for m in ('off','dual')] for seed in seeds]
        for i in range(PANELS[panel]):
            row = table[0][0][i]['row']
            assert all(items[i]['row']==row for arms in table for items in arms)
            rows.append(row)
            labels.append(np.mean([[penalty(arm[i]['success'],arm[i]['n'])
                                    for arm in arms] for arms in table],axis=0))
    with h5py.File(root/TASKS['pusht']) as f:
        x, g = torch.stack([observe(f,row) for row in rows]).unbind(1)
    features = cues(x,g)
    losses = torch.tensor(np.array(labels),dtype=torch.float64)
    memory = Trust()
    memory.initialize(features,losses)
    OUT.mkdir(exist_ok=True,parents=True)
    torch.save(dict(weights=memory.state_dict(),rows=rows,features=features,losses=losses),
               OUT/'prior.pt')
    print('historical tasks',len(rows),'threshold',float(memory.threshold))


def prior(share=None):
    data = torch.load(OUT/'prior.pt',weights_only=True)
    memory = Trust()
    if share is None:
        memory.load_state_dict(data['weights'])
    else:
        memory.initialize(data['features'],data['losses'],share)
    return memory


def live(root,seed,rounds=30):
    memory = prior()
    primary = load_variant(seed,'scheduled')
    advisor = load_advisor(root,seed,'directml')
    controller = SelectiveController(primary,advisor,memory)
    mode = 'adaptive' if rounds==30 else 'adaptive20'
    dest = path(seed,mode)
    dest.parent.mkdir(parents=True,exist_ok=True)
    mark = dest.with_suffix('.sha256')
    ids = fingerprint(primary,advisor)
    for filename in (Path(__file__).with_name('memory.py'),OUT/'prior.pt'):
        ids.append(hashlib.sha256(filename.read_bytes()).hexdigest())
    identity = '\n'.join(ids)
    if dest.exists():
        if mark.read_text()!=identity:
            raise ValueError('Cannot resume after weights or policy change')
        # Reconstruct long-term memory from the immutable executed prefix.
        with h5py.File(root/TASKS['pusht']) as f:
            for trial in read(dest):
                x,g = observe(f,trial['row'])
                vector,info = memory.choose(cues(x[None],g[None]))
                assert info==trial['decisions'][0]['trust']
                memory.feedback(vector,info['ask'],trial['success'],trial['n'])
    mark.write_text(identity)
    evaluate(root,'pusht','moments-'+mode,rounds,dest,SIZE,variant=controller,
             sampler=lambda f: sample(root,f))
    torch.save(memory.state_dict(),dest.with_suffix('.pt'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--seed',choices=SEEDS,type=int)
    p.add_argument('--rounds',choices=(20,30),type=int,default=30)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.seed is None:
        initialize(args.root)
    else:
        live(args.root,args.seed,args.rounds)
