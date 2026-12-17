"""Separate recognition on identical keys from feedback control on diverging paths."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import numpy as np
from ..adaptive.audit import paired
from .experiment import (OUT,OLD,CASES,MODES,SEEDS,read,write,digest,Matcher,Concepts,damage)

FAULTS=('clean','missing','noise','outlier','mixed','severe','outside')
VARIANTS=('mean','mask','denoise','weighted','full')


def identity(matches):
    return matches[0][2] if matches else None


def evaluate(matcher,key,index,age,kind):
    target=int(np.linalg.norm(matcher.centers-key,axis=1).argmin())
    wanted=identity(matcher.bank.retrieve(key))
    x=damage(key,kind,index,age)
    for mode in VARIANTS:
        r=matcher.recognize(x,mode)
        matches=matcher.candidates(r)
        pick=identity(matches)
        yield dict(fault=kind,mode=mode,target=target,predicted=r['index'],
                   reason=r['reason'] or '',matched=int(r['index']==target),
                   accepted=int(r['index']>=0),gene_equal=int(wanted==pick),
                   proposed=int(pick is not None),error=float(np.mean(np.abs(key-r['restored']))))


def summarize(rows):
    hit=sum(r['matched'] for r in rows)
    accepted=sum(r['accepted'] for r in rows)
    counts=Counter((r['seed'],r['target']) for r in rows)
    correct=Counter((r['seed'],r['target']) for r in rows if r['matched'])
    n=len(rows)
    return dict(n=n,hits=hit,wrong=accepted-hit,abstain=n-accepted,
                recovery=round(100*hit/n,2),coverage=round(100*accepted/n,2),
                precision=round(100*hit/accepted,2) if accepted else None,
                macro=round(100*float(np.mean([correct[k]/v for k,v in counts.items()])),2),
                gene_equal=round(100*sum(r['gene_equal'] for r in rows)/n,2),
                proposed=sum(r['proposed'] for r in rows),
                reasons=dict(Counter(r['reason'] for r in rows if r['reason'])),
                mae=round(float(np.mean([r['error'] for r in rows])),5))


def export(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def audit(out,preliminary=False):
    trials=[]
    rows=[]
    times=Counter()
    arrays={m:[] for m in MODES}
    for s in SEEDS:
        folder=out/str(s)
        if not preliminary:
            hashes=read(folder/'verified.json')
            assert len(hashes)==21 and all(digest(folder/p)==h for p,h in hashes.items())
        model=read(folder/'model.json')
        tasks=model['stamp']['tasks']
        if s==SEEDS[0]:
            groups=np.array([t['group'] for t in tasks])
        assert groups.tolist()==[t['group'] for t in tasks]
        matcher=Matcher(Concepts.load(read(OLD/str(s)/'concept.json')),model['info'])
        for case in CASES:
            for mode in MODES:
                log=read(folder/f'{case}-{mode}.json')
                times[mode]+=log['seconds']
                if mode=='clean':
                    baseline=log['trials']
                arrays[mode].append([int(t['success']) for t in log['trials']])
                for i,(t,task) in enumerate(zip(log['trials'],tasks,strict=True)):
                    assert t['index']==i and (t['success'] or len(t['actions'])==50)
                    assert t['samples']<=6000*t['cycles'] and len(t['trace'])==len(t['actions'])//5
                    events=[b['evolution'] for b in t['trace']]
                    trials.append(dict(seed=s,case=case,index=i,group=task['group'],mode=mode,
                        success=int(t['success']),steps=len(t['actions']),samples=t['samples'],
                        changed=int(t['actions']!=baseline[i]['actions']),
                        recall=sum('recall' in e for e in events),switch=sum(e.get('edit')=='inherit' for e in events)))
                    if mode=='clean':
                        for age,e in enumerate(events,1):
                            if 'key' not in e:
                                continue
                            for kind in FAULTS:
                                for r in evaluate(matcher,np.array(e['key']),i,age,kind):
                                    rows.append(dict(seed=s,case=case,index=i,group=task['group'],age=age,**r))
    stats={k:{m:summarize([r for r in rows if r['mode']==m and r['fault']==k])
              for m in VARIANTS} for k in FAULTS}
    overall={}
    for m in MODES:
        overall[m]={k:sum(r[k] for r in trials if r['mode']==m)
                    for k in ('success','steps','samples','changed','recall','switch')}
    a={m:np.array(v).reshape(3,5,30) for m,v in arrays.items()}
    # Preserve varying numbers of queries per opening in the recovery contrast.
    delta={}
    selected={m:[r for r in rows if r['mode']==m and r['fault']=='mixed'] for m in VARIANTS}
    idx=np.random.default_rng(8128).integers(0,30,(20000,30))
    for mode in VARIANTS[:-1]:
        diffs=[(p['index'],p['matched']-q['matched']) for p,q in
               zip(selected['full'],selected[mode],strict=True)]
        n=np.bincount([k for k,v in diffs],minlength=30)
        d=np.bincount([k for k,v in diffs],weights=[v for k,v in diffs],minlength=30)
        boot=100*d[idx].sum(1)/n[idx].sum(1)
        delta[mode]=dict(pp=round(float(100*d.sum()/n.sum()),3),
                         bounds=np.quantile(boot,[.025,.975]).round(3).tolist())
    ctrl={m:dict(**paired(a['robust'].mean(1),v.mean(1),groups),
                 wins=int((a['robust']>v).sum()),losses=int((a['robust']<v).sum()))
          for m,v in a.items() if m!='robust'}
    print('faults',list(VARIANTS))
    for k,v in stats.items():
        print(k,[v[m]['recovery'] for m in VARIANTS],v['full'])
    print(overall,ctrl,delta)
    if not preliminary:
        write(out/'audit.json',dict(verified=len(trials),recognition=stats,delta=delta,
             control=overall,closed_loop=ctrl,seconds=dict(times),
             cases={k:v.sum((0,2)).tolist() for k,v in a.items()}))
        export(out/'trials.csv',trials)
        export(out/'queries.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    audit(args.out)
