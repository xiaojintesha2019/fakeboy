"""Measure message transfer on the same visual transitions and on closed-loop runs."""
from pathlib import Path
import argparse
import csv
import numpy as np
from ..adaptive.audit import paired
from ..relations.network import activity
from .experiment import CASES,MODES,OUT,SEEDS,read,digest,write
from .model import samples,Population,communicate,aggregate,AXES,scan

METHODS=('linear','private','scrambled','no_cross','no_strict','linked')


def predictions(data,net):
    x,c,reset,out,groups=data
    z=(out-net['mean'])/net['scale']
    pop=Population(net)
    rows=[]
    for v,contact,first in zip(x,c,reset):
        if first:
            pop.reset()
        rows.append(pop.step(v,contact))
    gates,private,linear=map(np.stack,zip(*rows))
    estimates={}
    for mode in METHODS:
        pred=linear if mode=='linear' else communicate(net,gates,private,mode)
        estimates[mode]=aggregate(gates,pred)
    return z,gates,private,estimates,groups


def verify_trace(t,net,mode):
    assert 0<len(t['actions'])<=50 and (t['success'] or len(t['actions'])==50)
    assert np.abs(t['actions']).max()<=1 and len(t['trace'])==len(t['actions'])//5
    assert t['samples']==4800*t['cycles']+sum(b.get('revision',{}).get('samples',0) for b in t['trace'])
    assert t['samples']<=6000*t['cycles']
    pop=Population(net)
    for b in t['trace']:
        a=b.get('allocation')
        v=activity(a) if a else None
        if v is None or mode=='prior':
            assert 'compound' not in b
            pop.reset()
            continue
        gates,p,_=pop.step(v,a['contact'])
        z=aggregate(gates,communicate(net,gates,p,mode))
        msg=b['compound']
        np.testing.assert_allclose(z,msg['estimate'])
        cost=np.asarray(msg['base'])*(1+.15*msg['confidence']*np.tanh(
            z[:3]-np.array([0.,.25,.25])*z[3]))
        np.testing.assert_allclose(cost/cost.mean(),a['cost'])


def comparisons(net,z,gates,private):
    sig=np.stack([np.average(z,axis=0,weights=w**2) for w in gates.T])
    result=[]
    linked=communicate(net,gates,private,'linked')
    for a in net['comparisons']:
        i,j=a['i'],a['j']
        gap=sig[j]-sig[i]
        assert not set(net['cells'][i]['parents'])&set(net['cells'][j]['parents'])
        result.append(dict(**a,test_gap=gap.tolist(),test_a=sig[i].tolist(),test_b=sig[j].tolist()))
    details=[]
    for e in net['links']:
        i,j,k,d=e['src'],e['dst'],e['channel'],e['axis']
        assert not set(net['cells'][i]['parents'])&set(net['cells'][j]['parents'])
        w=.08+gates[:,j]
        before=np.average((z[:,d]-private[:,j,d])**2,weights=w)
        after=np.average((z[:,d]-linked[:,j,d])**2,weights=w)
        details.append(dict(**e,before=float(before),after=float(after)))
    return dict(pairs=result,links=details)


def audit(out):
    trials=[]
    arrays={m:[] for m in MODES}
    errors={k:[] for k in METHODS}
    indices=[]
    stats={}
    for seed in SEEDS:
        folder=out/str(seed)
        hashes=read(folder/'verified.json')
        assert len(hashes)==13 and all(digest(folder/p)==h for p,h in hashes.items())
        m=read(folder/'model.json')
        net=m['population']
        groups=np.array([t['group'] for t in m['tasks']])
        if seed==SEEDS[0]:
            first=groups
        np.testing.assert_array_equal(first,groups)
        assert len(set(groups))==30
        common=[]
        for case in CASES:
            data={k:read(folder/f'{case}-{k}.json')['trials'] for k in MODES}
            common.extend(data['prior'])
            for mode,records in data.items():
                arrays[mode].append([int(r['success']) for r in records])
                for i,t in enumerate(records):
                    verify_trace(t,net,mode)
                    trials.append(dict(seed=seed,case=case,mode=mode,group=int(groups[i]),
                                  episode=m['tasks'][i]['episode'],i=i,success=int(t['success']),
                                  steps=len(t['actions']),samples=t['samples'],
                                  changed=int(t['actions']!=data['private'][i]['actions'])))
        dataset=samples(common,np.tile(np.arange(30),len(CASES)))
        z,gates,private,pred,idx=predictions(dataset,net)
        indices.extend(idx)
        for k,v in pred.items():
            errors[k].append((v-z)**2)
        details=comparisons(net,z,gates,private)
        write(folder/'analysis.json',details)
        stats[seed]=dict(reviewed=len(net['reviewed']),generated=len(net['cells']),
            pairs=len(net['comparisons']),links=len(net['links']),cross=sum(
            e['channel']!=e['axis'] for e in net['links']),
            improved=sum(e['before']>e['after'] for e in details['links']),
            mse={k:float(np.mean((v-z)**2)) for k,v in pred.items()})
    x={m:np.array(v).reshape(len(SEEDS),len(CASES),30) for m,v in arrays.items()}
    ctrl={m:dict(**paired(x['linked'].mean(1),v.mean(1),groups),
          wins=int((x['linked']>v).sum()),losses=int((x['linked']<v).sum()))
          for m,v in x.items() if m!='linked'}
    boot=np.random.default_rng(8128).integers(0,30,(20000,30))
    n=np.bincount(indices,minlength=30)
    pred={}
    for m,v in errors.items():
        a=np.concatenate(v)
        diff=(np.concatenate(errors['linked'])-a).mean(1)
        d=np.bincount(indices,weights=diff,minlength=30)
        samples_pp=d[boot].sum(1)/n[boot].sum(1)
        pred[m]=dict(mse=float(a.mean()),axes=a.mean(0).tolist(),delta=float(diff.mean()),
                     bounds=np.quantile(samples_pp,[.025,.975]).tolist())
    report=dict(verified=len(trials),transitions=len(indices),stats=stats,prediction=pred,control=ctrl,
                cases={m:v.sum((0,2)).tolist() for m,v in x.items()},
                total={m:{k:sum(r[k] for r in trials if r['mode']==m)
                          for k in ('success','steps','samples','changed')} for m in MODES})
    write(out/'audit.json',report)
    with (out/'trials.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=trials[0].keys())
        w.writeheader()
        w.writerows(trials)
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    audit(p.parse_args().out)
