"""Separate activation, use in scoring, and changes to real commands."""
import argparse
import csv
from pathlib import Path
import numpy as np
from ..adaptive.audit import paired
from .control import allocation
from .experiment import OUT,SEEDS,CASES,MODES,read,write,digest


def summary(trial,prior,mode,roles):
    a=trial['actions']
    assert 0<len(a)<=50 and (len(a)==50 or trial['success'])
    assert np.abs(a).max()<=1 and trial['samples']<=6000*trial['cycles']
    assert len(trial['trace'])==len(a)//5
    leading=[]
    multi=changed=scored=0
    for b in trial['trace']:
        if not b['valid']:
            assert 'allocation' not in b
            continue
        r=b['allocation']
        w,c=allocation(r,roles,np.asarray(r['demand']),mode)
        np.testing.assert_allclose(w,r['weights'])
        np.testing.assert_allclose(c,r['cost'])
        assert np.count_nonzero(w)<=(1 if mode=='single' else 3)
        rev=b.get('revision',{})
        if rev.get('samples',0):
            scored+=1
            if w.any():
                leading.append(int(w.argmax()))
            if np.count_nonzero(w)>1:
                multi+=1
                changed+=int(rev['changed'])
    return dict(success=int(trial['success']),steps=len(a),samples=trial['samples'],
          scored=scored,multi=multi,revised=changed,multi_trial=int(multi>0),
          leadership_change=int(len(set(leading))>1),different=int(a!=prior['actions']))


def audit(out):
    rows=[]
    arrays={m:[] for m in MODES}
    transitions=[]
    for seed in SEEDS:
        folder=out/str(seed)
        hashes=read(folder/'verified.json')
        assert len(hashes)==21 and all(digest(folder/k)==v for k,v in hashes.items())
        stamp=read(folder/'model.json')
        tasks=stamp['tasks']
        if seed==SEEDS[0]:
            groups=np.array([t['group'] for t in tasks])
        assert groups.tolist()==[t['group'] for t in tasks]
        for case in CASES:
            for mode in MODES:
                ts=read(folder/f'{case}-{mode}.json')['trials']
                if mode=='prior':
                    base=ts
                arrays[mode].append([int(t['success']) for t in ts])
                for i,(t,p,task) in enumerate(zip(ts,base,tasks,strict=True)):
                    r=summary(t,p,mode,stamp['roles'])
                    rows.append(dict(seed=seed,case=case,mode=mode,i=i,
                                     episode=task['episode'],group=task['group'],**r))
                if mode=='context':
                    if case=='normal':
                        reference=ts
                    elif case=='switch':
                        for i,(t,b) in enumerate(zip(ts,reference,strict=True)):
                            n=min(len(t['actions']),len(b['actions']),20)
                            assert t['actions'][:n]==b['actions'][:n]
                            assert t['trace'][:3]==b['trace'][:3]
                            if min(len(t['trace']),len(b['trace']))<4:
                                continue
                            a,z=[v['trace'][3] for v in (t,b)]
                            if not a['valid'] or not z['valid']:
                                continue
                            u,v=[np.array(k['allocation']['weights']) for k in (a,z)]
                            transitions.append(dict(seed=seed,i=i,distance=float(abs(u-v).sum()),
                                both=bool(u.any() and v.any()),swap=bool(u.any() and v.any() and u.argmax()!=v.argmax()),
                                later=t['actions'][20:]!=b['actions'][20:]))
    a={k:np.array(v).reshape(3,5,30) for k,v in arrays.items()}
    delta={k:dict(**paired(a['context'].mean(1),v.mean(1),groups),
                  wins=int((a['context']>v).sum()),losses=int((a['context']<v).sum()))
           for k,v in a.items() if k!='context'}
    totals={m:{k:sum(e[k] for e in rows if e['mode']==m) for k in r} for m in MODES}
    report=dict(n=len(rows),totals=totals,delta=delta,cases={m:v.sum((0,2)).tolist() for m,v in a.items()},
        seeds={m:v.sum((1,2)).tolist() for m,v in a.items()},
        switch=dict(n=len(transitions),both=sum(t['both'] for t in transitions),
                    swap=sum(t['swap'] for t in transitions),changed=sum(t['distance']>1e-6 for t in transitions)))
    print(report)
    write(out/'audit.json',report)
    write(out/'transitions.json',transitions)
    with (out/'trials.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    audit(p.parse_args().out)
