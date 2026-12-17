"""Paired closed-loop analysis and fixed-trajectory relation ablations."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import numpy as np
from ..adaptive.audit import paired
from .experiment import SEEDS,CASES,MODES,OUT,read,write,digest
from .network import activity,predict,route

KINDS=('now','lag','pair','contact')
PROBES=('isolated','shuffled','learned','persistence',*('without_'+k for k in KINDS))


def check_trial(t,roles,net,mode):
    assert 0<len(t['actions'])<=50 and (t['success'] or len(t['actions'])==50)
    assert len(t['trace'])==len(t['actions'])//5 and np.abs(t['actions']).max()<=1
    assert t['samples']==4800*t['cycles']+sum(b.get('revision',{}).get('samples',0) for b in t['trace'])
    assert t['samples']<=6000*t['cycles']
    counts=[]
    h=None
    for b in t['trace']:
        a=b.get('allocation')
        if not a or activity(a) is None:
            h=None
            continue
        if mode!='context':
            h,f,w,c=route(a,roles,net,h,mode)
            np.testing.assert_allclose(f,a['forecast'])
            np.testing.assert_allclose(w,a['weights'])
            np.testing.assert_allclose(c,a['cost'])
        if b.get('revision',{}).get('samples',0):
            counts.append(int(np.count_nonzero(a['weights'])))
    return counts


def probes(ts,net):
    rows=[]
    for i,t in enumerate(ts):
        h=prior=None
        for b in t['trace']:
            a=b.get('allocation')
            if not a or activity(a) is None:
                h=prior=None
                continue
            x=activity(a)
            if prior is not None:
                rows.append((*prior,x,i))
            prior=x,np.zeros_like(x) if h is None else h,a['contact']
            h=x
    x,h,c,y,idx=map(np.array,zip(*rows))
    error={}
    for m in PROBES:
        pred=x if m=='persistence' else predict(net,x,h,c,m)
        error[m]=((pred-y)**2).mean(1)
    return error,idx


def audit(out):
    rows=[]
    outcomes={m:[] for m in MODES}
    errors={m:[] for m in PROBES}
    counts={m:Counter() for m in MODES}
    indices=[]
    edges={}
    seed_loss={}
    for seed in SEEDS:
        folder=out/str(seed)
        hashes=read(folder/'verified.json')
        assert len(hashes)==21 and all(digest(folder/k)==v for k,v in hashes.items())
        model=read(folder/'model.json')
        net=model['net']
        tasks=model['tasks']
        if seed==SEEDS[0]:
            groups=np.array([t['group'] for t in tasks])
        assert groups.tolist()==[t['group'] for t in tasks] and len(set(groups))==30
        terms=[e for unit in net['units'] for e in unit['edges']]
        edges[seed]=dict(n=len(terms),positive=sum(e['coef']>0 for e in terms),
                         kinds=dict(Counter(e['term'][0] for e in terms)))
        for case in CASES:
            data={m:read(folder/f'{case}-{m}.json')['trials'] for m in MODES}
            err,idx=probes(data['context'],net)
            indices.extend(idx)
            for m in PROBES:
                errors[m].append(err[m])
            for mode,ts in data.items():
                outcomes[mode].append([int(t['success']) for t in ts])
                for i,(task,t) in enumerate(zip(tasks,ts,strict=True)):
                    k=check_trial(t,model['roles'],net,mode)
                    counts[mode].update(k)
                    rows.append(dict(seed=seed,case=case,i=i,group=task['group'],episode=task['episode'],
                        mode=mode,success=int(t['success']),steps=len(t['actions']),samples=t['samples'],
                        scored=len(k),over_three=sum(v>3 for v in k),
                        diff_isolated=int(t['actions']!=data['isolated'][i]['actions']),
                        diff_context=int(t['actions']!=data['context'][i]['actions'])))
        seed_loss[seed]={m:float(np.mean(np.concatenate(v[-5:]))) for m,v in errors.items()}
    a={m:np.array(v).reshape(3,len(CASES),30) for m,v in outcomes.items()}
    test={m:dict(**paired(a['learned'].mean(1),v.mean(1),groups),
            wins=int((a['learned']>v).sum()),losses=int((a['learned']<v).sum()))
          for m,v in a.items() if m!='learned'}
    indices=np.asarray(indices)
    sample=np.random.default_rng(8128).integers(0,30,(20000,30))
    n=np.bincount(indices,minlength=30)
    prediction={}
    for m,vs in errors.items():
        z=np.concatenate(vs)
        diff=np.bincount(indices,weights=np.concatenate(errors['learned'])-z,minlength=30)
        boot=diff[sample].sum(1)/n[sample].sum(1)
        prediction[m]=dict(mse=float(z.mean()),delta=float(diff.sum()/len(z)),
                           bounds=np.quantile(boot,[.025,.975]).tolist())
    report=dict(verified=len(rows),transitions=len(indices),edges=edges,by_seed=seed_loss,
        prediction=prediction,delta=test,active=counts,
        totals={m:{k:sum(r[k] for r in rows if r['mode']==m)
                   for k in ('success','steps','samples','scored','over_three','diff_isolated','diff_context')}
                for m in MODES},
        cases={m:v.sum((0,2)).tolist() for m,v in a.items()},
        seeds={m:v.sum((1,2)).tolist() for m,v in a.items()})
    write(out/'audit.json',report)
    with (out/'trials.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    audit(p.parse_args().out)
