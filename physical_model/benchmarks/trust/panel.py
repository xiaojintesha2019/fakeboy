"""Generate paired, uncensored environment outcomes for unseen starts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..central.experiment import SEEDS, load_variant
from ..dual.controller import DualController
from ..dual.experiment import OUT as PREVIOUS, load_advisor
from ..evaluate import evaluation_rows, evaluate

OUT = Path(__file__).resolve().parent / 'results'
SIZE = 200


def sample(root, file):
    _, ep, steps = evaluation_rows(file)
    past = json.loads((PREVIOUS/'audit.json').read_text())
    prior = torch.load(root/'pusht-moments.pt',weights_only=True)['episode'].tolist()
    forbidden = set(prior)
    for v in past.values():
        forbidden.update(v['episodes'])
    eligible = np.flatnonzero((ep[:-25]==ep[25:]) & ~np.isin(ep[:-25],list(forbidden)))
    draws = np.random.default_rng(27041).choice(eligible, SIZE*3, replace=False)
    _, first = np.unique(ep[draws],return_index=True)
    rows = draws[np.sort(first)[:SIZE]]
    assert len(rows)==SIZE and not set(ep[rows]) & forbidden
    assert np.all(steps[rows+25]==steps[rows]+25)
    # Retain random order so successive tasks are not sorted by trajectory ID.
    return rows,ep,steps


def path(seed, mode):
    return OUT/str(seed)/(mode+'.json')


def fingerprint(primary,advisor):
    controller = Path(__file__).resolve().parents[1]/'dual'/'controller.py'
    return [primary.fingerprint, advisor.fingerprint, hashlib.sha256(controller.read_bytes()).hexdigest()]


def paired(root,seed):
    torch.set_num_threads(1)
    main = load_variant(seed,'scheduled')
    advisor = load_advisor(root,seed,'directml')
    for mode in ('off','dual'):
        dest = path(seed,mode)
        dest.parent.mkdir(exist_ok=True,parents=True)
        mark = dest.with_suffix('.sha256')
        identity = '\n'.join(fingerprint(main,advisor))
        if dest.exists() and mark.read_text()!=identity:
            raise ValueError('Model changed, use a separate results directory')
        mark.write_text(identity)
        evaluate(root,'pusht','moments-'+mode,30,dest,limit=SIZE,
                 variant=DualController(main,advisor,mode),sampler=lambda f:sample(root,f))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('seed',type=int,choices=SEEDS)
    args = p.parse_args()
    paired(args.root,args.seed)
