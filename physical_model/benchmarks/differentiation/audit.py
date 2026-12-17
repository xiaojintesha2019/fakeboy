"""Reconstruct every accepted version and replay every real action sequence."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from physical_model.model import BCC_NEIGHBORS
from ..audit import hard_cases,matched_summary
from ..central.audit import check
from ..central.experiment import SEEDS
from ..dual.experiment import load_advisor
from ..evaluate import TASKS, action_stats
from .experiment import MODES, SIZE, sample,version
from .cartesian import ALTERNATE,Cartesian
from .evolve import OUT,Tree,assess,ratio


def validate(seed,folder,kind,data):
    report = json.loads((folder/str(seed)/'events.json').read_text())
    saved = torch.load(folder/str(seed)/'models.pt',weights_only=True)
    assert torch.equal(saved['train_ids'],data['episode'][:500])
    assert torch.equal(saved['valid_ids'],data['episode'][500:600])
    events = [e for e in report['events'] if e['accepted']]
    assert len(events)+1==len(saved['versions'])
    for i, snap in enumerate(saved['versions']):
        model = kind.restore(snap)
        assert len(set(model.sites.values()))==len(model.sites)
        for child in model.sites:
            if child=='r':
                continue
            delta = tuple(a-b for a,b in zip(model.sites[child],model.sites[child[:-1]]))
            assert delta in BCC_NEIGHBORS
        observed = assess(model,data,slice(500,600))
        expected = events[i-1]['validation'] if i else report['initial']
        for key,val in observed.items():
            np.testing.assert_allclose(val,expected[key],rtol=1e-5)
    metrics = assess(model,data,slice(600,None))
    for key,val in metrics.items():
        np.testing.assert_allclose(val,report['test']['evolved'][key],rtol=1e-5)
    return dict(leaves=len(model.leaves),accepted=[e['action'] for e in events],
                updates=report['updates'],test=report['test'])


def run(root):
    torch.set_num_threads(1)
    data = torch.load(root/'pusht-moments.pt',weights_only=True)
    with h5py.File(root/TASKS['pusht']) as f:
        rows,ep,steps = sample(root,f)
        start = np.array([f['state'][r] for r in rows])
        goal = np.array([f['state'][r+25] for r in rows])
        mu,std = action_stats(f)
    hard = np.array([hard_cases('pusht',a,b) for a,b in zip(start,goal)])
    outcomes = {mode:[] for mode in MODES}
    versions = {}
    for seed in SEEDS:
        versions[seed] = dict(normal=validate(seed,OUT,Tree,data),
                              cartesian=validate(seed,ALTERNATE,Cartesian,data))
        advisor = load_advisor(root,seed,'directml')
        for mode in MODES:
            path = OUT/str(seed)/(mode+'.json')
            assert path.with_suffix('.sha256').read_text()==version(seed,mode,advisor)
            success = check(path,mode,rows,ep,steps,start,goal,mu,std)
            outcomes[mode].append(success)
            print(seed,mode,int(success.sum()),flush=True)
    results = dict(tasks=SIZE,total=len(MODES)*SIZE*len(SEEDS),hard=int(hard.sum()),versions=versions)
    results['closed'] = {k:dict(hits=np.sum(v,axis=1).tolist(),hard=np.array(v)[:,hard].sum(1).tolist())
                         for k,v in outcomes.items()}
    results['paired'] = {k:matched_summary(outcomes['evolved'],v) for k,v in outcomes.items() if k!='evolved'}
    results['paired']['cartesian_vs_matched'] = matched_summary(outcomes['cartesian'],outcomes['cartesian-matched'])
    (OUT/'audit.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
