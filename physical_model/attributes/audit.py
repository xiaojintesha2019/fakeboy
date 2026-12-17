"""Held-out factor recovery, per-unit interventions and actual command replay checks."""
import argparse
import csv
from pathlib import Path
import numpy as np
from ..adaptive.audit import paired
from ..goal_context.control import key
from .experiment import OUT,SRC,SEEDS,CASES,MODES,read,digest,write
from .learn import responses,examples,design
from .runtime import Bank


def replay(r,bank):
    bank.reset()
    assert len(r['trace'])==len(r['actions'])//5 and (r['success'] or len(r['actions'])==50)
    assert np.abs(r['actions']).max()<=1 and r['samples']<=6000*r['cycles']
    n=0
    for b in r['trace']:
        if not b['valid'] or b['allocation']['reason'] in ('insufficient','unreliable'):
            assert 'properties' not in b
            bank.reset()
            continue
        meta=b['properties']
        v=np.r_[key(b),b['allocation']['contact']]
        np.testing.assert_allclose(v,meta['input'],atol=1e-7)
        a,z=bank.step(v)
        np.testing.assert_allclose(list(a.values()),list(meta['activations'].values()),atol=1e-6)
        np.testing.assert_allclose(z,meta['estimate'],atol=1e-6)
        c=np.asarray(meta['base'])*(1+.15*np.mean(b['allocation']['reliability'])*
            np.tanh(z[:3]-[0.,.25*z[3],.25*z[3]]))
        np.testing.assert_allclose(c/c.mean(),b['allocation']['cost'],atol=1e-6)
        n+=int(b.get('revision',{}).get('samples',0)>0)
    return n


def evaluate(folder,pop,records,spec,proof):
    x,c,reset,target,groups,obs=examples(records,np.tile(np.arange(30),len(CASES)))
    mat,compound=responses(pop,x,c,reset)
    teacher=(mat-proof['center'])/proof['std']
    y=(target-pop['mean'])/pop['scale']
    bank=Bank(spec)
    activations=[]
    preds=[]
    for v,first in zip(obs,reset):
        if first:
            bank.reset()
        a,p=bank.step(v)
        preds.append(p)
        activations.append(list(a.values()))
    pred=np.stack(preds)
    acts=np.stack(activations)
    errors={'attribute':(pred-y)**2,'compound':(compound-y)**2,
            'direct':(design(obs,reset,.55)@proof['direct']-y)**2}
    factors={f['id']:f for f in proof['factors'] if 'id' in f}
    details=[]
    for j,u in enumerate(spec['units']):
        f=factors[u['id']]
        t=teacher@np.array(f['loading']).ravel()/f['sigma']
        # Test whether the student still follows the shared signal when the
        # largest contributor is removed from the evaluation reference only.
        reduced=np.array(f['loading'])
        reduced[np.argmax(f['mass'])]=0.
        residual_teacher=teacher@reduced.ravel()/f['sigma']
        correlation=np.corrcoef(acts[:,j],residual_teacher)[0,1]
        error=np.mean((t-acts[:,j])**2)
        r2=1-error/np.var(t).clip(min=1e-9)
        estimate=pred-np.outer(acts[:,j],u['output'])
        loss=np.mean((estimate-y)**2)
        details.append(dict(id=u['id'],variance=f['variance'],sources=f['sources'],
            cv=f['cv'],test_r2=float(r2),decay=u['decay'],load=u['output'],
            removal_delta=float(loss-np.mean(errors['attribute'])),
            activity_std=float(acts[:,j].std()),without_largest_corr=float(correlation)))
    write(folder/'units.json',details)
    return errors,groups,details


def audit(out):
    rows=[]
    predictions=[]
    ids=[]
    summaries={}
    hits={m:[] for m in MODES}
    for s in SEEDS:
        folder=out/str(s)
        verified=read(folder/'verified.json')
        assert len(verified)==14 and all(digest(folder/k)==v for k,v in verified.items())
        model=read(folder/'model.json')
        spec=read(folder/'bank.json')
        pop=read(SRC/str(s)/'model.json')['population']
        assert all(digest(Path(__file__).resolve().parent.parent/k)==v for k,v in model['hashes'].items())
        tasks=model['tasks']
        if s==SEEDS[0]:
            groups=np.array([t['group'] for t in tasks])
        assert [t['group'] for t in tasks]==groups.tolist() and len(set(groups))==30
        common=[]
        bank=Bank(spec)
        for case in CASES:
            data={m:read(folder/f'{case}-{m}.json')['trials'] for m in MODES}
            common.extend(data['prior'])
            for mode,ts in data.items():
                hits[mode].append([int(r['success']) for r in ts])
                for i,(r,t) in enumerate(zip(ts,tasks,strict=True)):
                    n=replay(r,bank) if mode=='attribute' else 0
                    rows.append(dict(seed=s,case=case,mode=mode,i=i,episode=t['episode'],group=t['group'],
                        success=int(r['success']),steps=len(r['actions']),samples=r['samples'],
                        scored=n,different=int(r['actions']!=data['compound'][i]['actions'])))
        error,idx,units=evaluate(folder,pop,common,spec,model['proof'])
        predictions.append(error)
        ids.extend(idx)
        summaries[s]=dict(count=len(units),explained=sum(u['variance'] for u in units),
            bytes=(folder/'bank.json').stat().st_size,positive=sum(u['test_r2']>0 for u in units),
            beneficial=sum(u['removal_delta']>0 for u in units),
            mse={k:float(v.mean()) for k,v in error.items()})
    a={m:np.array(v).reshape(len(SEEDS),len(CASES),30) for m,v in hits.items()}
    ctrl={m:dict(**paired(a['attribute'].mean(1),v.mean(1),groups),
                 wins=int((a['attribute']>v).sum()),losses=int((a['attribute']<v).sum()))
          for m,v in a.items() if m!='attribute'}
    boot=np.random.default_rng(8128).integers(0,30,(20000,30))
    n=np.bincount(ids,minlength=30)
    scores={}
    for k in predictions[0]:
        v=np.concatenate([e[k] for e in predictions])
        d=np.concatenate([e['attribute']-e[k] for e in predictions]).mean(1)
        draws=np.bincount(ids,weights=d,minlength=30)[boot].sum(1)/n[boot].sum(1)
        scores[k]=dict(mse=float(v.mean()),axes=v.mean(0).tolist(),delta=float(d.mean()),
                       bounds=np.quantile(draws,[.025,.975]).tolist())
    report=dict(verified=len(rows),n=len(ids),seeds=summaries,prediction=scores,control=ctrl,
                cases={m:v.sum((0,2)).tolist() for m,v in a.items()},
                totals={m:{k:sum(r[k] for r in rows if r['mode']==m)
                         for k in ('success','steps','samples','scored','different')} for m in MODES})
    write(out/'audit.json',report)
    with (out/'trials.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    audit(p.parse_args().out)
