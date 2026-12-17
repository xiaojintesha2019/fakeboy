"""Evaluate dynamics under identical dual-controller proposals on a new Push-T panel."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..central.experiment import SEEDS, load_variant
from ..dual.controller import DualController
from ..dual.experiment import load_advisor, OUT as DUAL
from ..trust.panel import sample as previous
from ..evaluate import evaluate
from .evolve import OUT,load
from .cartesian import ALTERNATE,restore

SIZE = 100
MODES = ('root','matched','evolved','uniform','manual','cartesian','cartesian-matched')


def sample(root,file):
    prior,ep,steps = previous(root,file)
    exclusions = set(ep[prior])
    for panel in json.loads((DUAL/'audit.json').read_text()).values():
        exclusions.update(panel['episodes'])
    exclusions.update(torch.load(root/'pusht-moments.pt',weights_only=True)['episode'].tolist())
    pool = np.flatnonzero((ep[:-25]==ep[25:]) & ~np.isin(ep[:-25],list(exclusions)))
    sample_rows = np.random.default_rng(43981).choice(pool,500,replace=False)
    _,first = np.unique(ep[sample_rows],return_index=True)
    rows = sample_rows[np.sort(first)[:SIZE]]
    assert len(rows)==SIZE and not set(ep[rows]) & exclusions
    assert np.all(steps[rows+25]==steps[rows]+25)
    return rows,ep,steps


def version(seed,mode,advisor):
    folder = Path(__file__).parent
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    source = (load_variant(seed,'scheduled').fingerprint if mode=='manual'
              else digest(OUT/str(seed)/'models.pt'))
    if mode.startswith('cartesian'):
        source = digest(ALTERNATE/str(seed)/'models.pt')+'\n'+digest(folder/'cartesian.py')
    return '\n'.join([source,advisor.fingerprint,digest(folder/'tree.py'),
                      digest(folder.parent/'dual'/'controller.py')])


def run(root,seed,modes):
    torch.set_num_threads(1)
    advisor = load_advisor(root,seed,'directml')
    for mode in modes:
        if mode.startswith('cartesian'):
            model = restore(seed,'matched' if mode.endswith('matched') else 'evolved')
        else:
            model = load_variant(seed,'scheduled') if mode=='manual' else load(seed,mode)
        path = OUT/str(seed)/(mode+'.json')
        fingerprint = version(seed,mode,advisor)
        marker = path.with_suffix('.sha256')
        if path.exists() and marker.read_text()!=fingerprint:
            raise RuntimeError('Model changed. Choose a fresh output directory.')
        marker.write_text(fingerprint)
        evaluate(root,'pusht','moments-'+mode,30,path,SIZE,variant=DualController(model,advisor),
                 sampler=lambda f:sample(root,f))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    args = p.parse_args()
    run(args.root,args.seed,args.modes)
