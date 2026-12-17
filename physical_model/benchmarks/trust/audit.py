"""Paired action replay, causal decision replay and policy counterfactuals."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from ..audit import matched_summary, hard_cases
from ..central.audit import check
from ..central.experiment import SEEDS, load_variant
from ..dual.experiment import load_advisor
from ..evaluate import TASKS, action_stats
from .experiment import prior, read, observe
from .memory import cues
from .panel import OUT, SIZE, path, sample, fingerprint


def replay(seed, inputs, adapt=True, order=None, share=None, verify=False, mode='adaptive'):
    memory = prior(share)
    off, dual = [read(path(seed,mode)) for mode in ('off','dual')]
    live = read(path(seed,mode)) if verify else None
    indices = range(SIZE) if order is None else order
    decisions = [None]*SIZE
    for i in indices:
        vec,info = memory.choose(inputs[i:i+1])
        ask = info['ask']
        # Select exactly one trajectory before reading its feedback.
        trial = live[i] if mode=='adaptive20' else (dual if ask else off)[i]
        if verify:
            record = live[i]
            if mode=='adaptive':
                assert record['actions']==trial['actions'] and record['success']==trial['success']
            for log in record['decisions']:
                assert log['enabled']==ask
                for key,value in info.items():
                    np.testing.assert_allclose(log['trust'][key],value,atol=1e-10)
        decisions[i] = info
        if adapt:
            memory.feedback(vec,ask,trial['success'],trial['n'])
    if verify:
        saved = torch.load(path(seed,mode).with_suffix('.pt'),weights_only=True)
        for name,weight in memory.state_dict().items():
            torch.testing.assert_close(weight,saved[name],rtol=1e-10,atol=1e-10)
    return decisions


def totals(runs, hard, rounds):
    hits = np.array([[t['success'] for t in r] for r in runs])
    all_trials = [t for r in runs for t in r]
    calls = [d for t in all_trials for d in t['decisions']]
    enabled = [d for d in calls if d['enabled']]
    return dict(success=hits.sum(1).tolist(),hard=hits[:,hard].sum(1).tolist(),
                episodes_with_advice=sum(t['decisions'][0]['enabled'] for t in all_trials),
                advisor_calls=len(enabled),cycles=len(calls),forward_candidates=len(calls)*300*rounds,
                advice_candidates=sum(r['offered'] for d in enabled for r in d['rounds']),
                steps=sum(t['n'] for t in all_trials)),hits


def run(root):
    torch.set_num_threads(1)
    with h5py.File(root/TASKS['pusht']) as f:
        rows,ep,steps = sample(root,f)
        start = np.array([f['state'][r] for r in rows])
        goal = np.array([f['state'][r+25] for r in rows])
        mu,std = action_stats(f)
        images = torch.stack([observe(f,r) for r in rows])
        inputs = cues(images[:,0],images[:,1])
        prior_ids = torch.load(OUT/'prior.pt',weights_only=True)['rows']
        assert not set(ep[rows]) & set(ep[prior_ids])
    hard = np.array([hard_cases('pusht',x,y) for x,y in zip(start,goal)])
    methods = {m:[] for m in ('off','dual','adaptive','adaptive20','frozen')}
    details = {}
    for seed in SEEDS:
        ids = fingerprint(load_variant(seed,'scheduled'),load_advisor(root,seed,'directml'))
        for m in ['off','dual','adaptive','adaptive20']:
            dest = path(seed,m)
            expected = ids.copy()
            if m.startswith('adaptive'):
                expected.extend(hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [Path(__file__).with_name('memory.py'),OUT/'prior.pt'])
            assert dest.with_suffix('.sha256').read_text().splitlines()==expected
            check(dest,m,rows,ep,steps,start,goal,mu,std,20 if m=='adaptive20' else 30)
            methods[m].append(read(dest))
        decisions = replay(seed,inputs,verify=True)
        replay(seed,inputs,verify=True,mode='adaptive20')
        frozen = replay(seed,inputs,adapt=False)
        methods['frozen'].append([methods['dual' if d['ask'] else 'off'][-1][i]
                                  for i,d in enumerate(frozen)])
        details[seed] = []
        for i,d in enumerate(decisions):
            entry = dict(episode=int(ep[rows[i]]), **d, frozen_ask=frozen[i]['ask'],
                         initial_gain=frozen[i]['gain'], hard=bool(hard[i]))
            for key in methods:
                rec = methods[key][-1][i]
                entry[key] = dict(ok=rec['success'],steps=rec['n'])
            details[seed].append(entry)
        print('verified',seed,flush=True)
    stats = dict(episodes=SIZE,hard=int(hard.sum()),replayed=4*SIZE*len(SEEDS))
    scores = {}
    for name,runs in methods.items():
        stats[name],scores[name] = totals(runs,hard,20 if name=='adaptive20' else 30)
    stats['paired'] = {m:matched_summary(scores['adaptive'],v)
                       for m,v in scores.items() if m!='adaptive'}
    flag = np.array([[d['ask'] for d in details[s]] for s in SEEDS])
    stats['changed_vs_frozen'] = sum(d['ask']!=d['frozen_ask'] for group in details.values() for d in group)
    stats['beneficial_available'] = int((~scores['off'] & scores['dual']).sum())
    stats['beneficial_activated'] = int((~scores['off'] & scores['dual'] & flag).sum())
    stats['harmful_available'] = int((scores['off'] & ~scores['dual']).sum())
    stats['harmful_avoided'] = int((scores['off'] & ~scores['dual'] & ~flag).sum())
    stats['equal_budget_random_expected'] = float(sum(((1-p)*a+p*b) for p,a,b in zip(
        flag.mean(1), scores['off'].sum(1), scores['dual'].sum(1))))
    (OUT/'decisions.json').write_text(json.dumps(details,allow_nan=False))
    (OUT/'audit.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(stats)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
