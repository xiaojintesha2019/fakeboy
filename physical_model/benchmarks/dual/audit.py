"""Verify closed-loop trials, proposal counts, episode boundaries and paired outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from ..audit import hard_cases, matched_summary
from ..central.audit import check
from ..central.experiment import HERE, SEEDS, path_for
from ..evaluate import TASKS, action_stats
from .controller import DualController
from .experiment import rows_for, target, PANELS, OUT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(path,mode,seed,panel):
    expected = [digest(path_for(seed,'specialists').with_suffix('.pt')),
                digest(OUT/str(seed)/'advisor.pt'),digest(Path(__file__).with_name('controller.py'))]
    assert path.with_suffix('.sha256').read_text().splitlines()==expected
    runs = json.loads(path.read_text())['trials']
    for item in runs:
        decisions = item['decisions']
        assert len(decisions)==1+int(item['n']>25)
        for cycle,d in enumerate(decisions):
            feedback = cycle==1 and mode in ('dual','linear')
            assert d['observed']==feedback and d['enabled']==(mode!='off')
            assert len(d['rounds'])==(0 if mode=='off' else 12)
            residual = (np.array(d['start'])-decisions[0]['forecast'])*256 if feedback else np.zeros(6)
            np.testing.assert_allclose(residual,d['residual'],atol=.0001)
            np.testing.assert_allclose(d['risk'], min(np.linalg.norm(residual[2:])/40,1),atol=.0001)
            for row in d['rounds']:
                assert 0<=row['selected']<=30 and row['offered']==90+int(30*d['risk'])
                if row['selected']==0:
                    assert row['primary_min']<=row['advice_min']
    if mode=='off' and panel!='fresh':
        baseline = (HERE/('holdout' if panel=='holdout' else str(seed))/'scheduled.json')
        for trial, old in zip(runs,json.loads(baseline.read_text())['trials'],strict=True):
            assert trial['row']==old['row'] and trial['actions']==old['actions']
    return runs


def panel_stats(file,root,panel,mu,std):
    rows,ep,steps = rows_for(panel,root,file)
    start,goal = file['state'][rows],file['state'][rows+25]
    hard = np.array([hard_cases('pusht',x,y) for x,y in zip(start,goal)])
    seeds = (11,) if panel=='holdout' else SEEDS
    results, hits = {}, {}
    for mode in DualController.MODES:
        runs, successes = [], []
        for seed in seeds:
            path = target(seed,panel,mode)
            runs.extend(validate(path,mode,seed,panel))
            successes.append(check(path,mode,rows,ep,steps,start,goal,mu,std))
        score = np.stack(successes)
        hits[mode] = score
        rounds = [r for t in runs for d in t['decisions'] for r in d['rounds']]
        results[mode] = dict(success=score.sum(1).tolist(),hard=score[:,hard].sum(1).tolist(),
            first_cycle=sum(t['success'] and t['n']<=25 for t in runs),
            second_cycle=sum(t['n']>25 for t in runs),
            rescued=sum(t['success'] and t['n']>25 for t in runs),
            selected=sum(r['selected'] for r in rounds),offered=sum(r['offered'] for r in rounds),
            veto=sum(r['selected']==0 for r in rounds), rounds=len(rounds))
        print(panel,mode,results[mode]['success'],flush=True)
    return dict(seeds=seeds,n=len(rows),hard=int(hard.sum()),total=sum(v.size for v in hits.values()),
                methods=results,paired={m:matched_summary(hits['dual'],v) for m,v in hits.items() if m!='dual'},
                episodes=ep[rows].tolist())


def run(root):
    torch.set_num_threads(1)
    data = torch.load(root/'pusht-moments.pt',weights_only=True)
    seen = set(data['episode'].tolist())
    for seed in SEEDS:
        saved = torch.load(OUT/str(seed)/'advisor.pt',weights_only=True)
        assert torch.equal(data['episode'][:500],saved['train_ids'])
    summary = {}
    with h5py.File(root/TASKS['pusht']) as file:
        stats = action_stats(file)
        for panel in PANELS:
            item = panel_stats(file,root,panel,*stats)
            assert not seen.intersection(item['episodes'])
            seen.update(item['episodes'])
            summary[panel] = item
    (OUT/'audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
