"""Match common histories and distinguish deeper contributions from refitting."""
import argparse
import csv
from pathlib import Path
import numpy as np
from ..attributes.learn import design,fit
from ..adaptive.audit import paired
from .collect import OUT,SRC,CASES,SEEDS,read,write,digest
from .experiment import MODES,model
from .learn import sequence
from .runtime import Hierarchy


def check(loop,r):
    loop.reset()
    assert len(r['trace'])==len(r['actions'])//5 and (r['success'] or len(r['actions'])==50)
    assert np.abs(r['actions']).max()<=1 and r['samples']<=6000*r['cycles']
    count=0
    for b in r['trace']:
        if 'properties' not in b:
            assert not b['valid'] or b['allocation']['reason'] in ('unreliable','insufficient')
            loop.reset()
            continue
        info=b['properties']
        activations,y=loop.step(info['input'])
        assert list(activations)==list(info['activations'])
        np.testing.assert_allclose(list(activations.values()),list(info['activations'].values()))
        np.testing.assert_allclose(y,info['estimate'])
        count+=int(b.get('revision',{}).get('samples',0)>0)
    return count


def evaluate(folder,spec,records,pop):
    _,target,reset,obs=sequence(records,spec['base'],pop)
    _,y,first,raw=sequence(read(folder/'train.json'),spec['base'],pop)
    direct=design(obs,reset,.55)@fit(design(raw,first,.55),y)
    def run(loop,disabled=()):
        pred=[]
        for x,start in zip(obs,reset,strict=True):
            if start:
                loop.reset()
            pred.append(loop.step(x,disabled=disabled)[1])
        return np.stack(pred)
    pred={m:run(model(spec,m)) for m in MODES}
    pred['three']=run(Hierarchy(spec,2))
    pred['direct']=direct
    drop=[]
    for layer in spec['layers']:
        for name in layer['names']:
            q=run(Hierarchy(spec),[name])
            drop.append(dict(name=name,delta=float(((q-target)**2-(pred['recursive']-target)**2).mean())))
    write(folder/'ablation.json',drop)
    idx=[i%30 for i,r in enumerate(records) for a,b in zip(r['trace'],r['trace'][1:])
         if 'properties' in a and b['valid']]
    assert len(idx)==len(target)
    return {k:(v-target)**2 for k,v in pred.items()},idx,drop


def audit(out):
    rows=[]
    arrays={m:[] for m in MODES}
    errors=[]
    indices=[]
    stats={}
    for seed in SEEDS:
        folder=out/str(seed)
        hashes=read(folder/'verified.json')
        assert len(hashes)==14 and all(digest(folder/k)==v for k,v in hashes.items())
        panel=read(folder/'manifest.json')['tasks']
        assert len({t['episode'] for ts in panel.values() for t in ts})==210
        assert len({t['group'] for ts in panel.values() for t in ts})==60
        if seed==SEEDS[0]:
            ref=panel
        assert ref==panel
        spec=read(folder/'hierarchy.json')
        pop=read(SRC/str(seed)/'model.json')['population']
        common=[]
        for case in CASES:
            data={m:read(folder/f'{case}-{m}.json')['trials'] for m in MODES}
            common.extend(data['original'])
            for m,trials in data.items():
                loop=model(spec,m)
                arrays[m].append([int(t['success']) for t in trials])
                for i,(r,t) in enumerate(zip(trials,panel['test'],strict=True)):
                    rows.append(dict(seed=seed,case=case,i=i,episode=t['episode'],group=t['group'],mode=m,
                        success=int(r['success']),steps=len(r['actions']),samples=r['samples'],scored=check(loop,r),
                        changed=int(r['actions']!=data['flat'][i]['actions'])))
        err,idx,drop=evaluate(folder,spec,common,pop)
        errors.append(err)
        indices.extend(idx)
        stats[seed]=dict(units=[len(l['names']) for l in spec['layers']],
            helpful=sum(d['delta']>0 for d in drop),mse={m:float(v.mean()) for m,v in err.items()})
    groups=np.array([t['group'] for t in ref['test']])
    a={m:np.array(v).reshape(len(SEEDS),len(CASES),30) for m,v in arrays.items()}
    control={m:dict(**paired(a['recursive'].mean(1),v.mean(1),groups),
        wins=int((a['recursive']>v).sum()),losses=int((a['recursive']<v).sum()))
        for m,v in a.items() if m!='recursive'}
    n=np.bincount(indices,minlength=30)
    boot=np.random.default_rng(8128).integers(0,30,(20000,30))
    pred={}
    for m in errors[0]:
        v=np.concatenate([e[m] for e in errors])
        d=np.concatenate([e['recursive']-e[m] for e in errors]).mean(1)
        b=np.bincount(indices,weights=d,minlength=30)[boot].sum(1)/n[boot].sum(1)
        pred[m]=dict(mse=float(v.mean()),axes=v.mean(0).tolist(),delta=float(d.mean()),
                     bounds=np.quantile(b,[.025,.975]).tolist())
    report=dict(test=len(rows),development=sum(len(ts) for k,ts in ref.items() if k!='test')*len(SEEDS),
                transitions=len(indices),stats=stats,prediction=pred,control=control,
                cases={m:v.sum((0,2)).tolist() for m,v in a.items()},
                totals={m:{k:sum(r[k] for r in rows if r['mode']==m)
                          for k in ('success','steps','samples','scored','changed')} for m in MODES})
    write(out/'audit.json',report)
    with (out/'trials.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    audit(p.parse_args().out)
