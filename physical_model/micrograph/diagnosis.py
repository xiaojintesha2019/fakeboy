"""Exploratory matched-action and common-prefix comparisons on the frozen logs."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .experiment import SEEDS,CASES,OUT,prepare,PlasticLoop,Archive,write
from .graph import STATIC,compute,fit
from .evolve import sequence
from .ablation import remove_memory


def errors(graph,data,linear):
    u,y,mask=data
    f=compute(graph,u)[0].reshape(len(u),10,10,len(graph))
    f=linear@f
    losses=[]
    for z,d,valid in zip(f,y,mask):
        x,t=z[valid],d[valid]
        errors=[np.linalg.norm(x[j]@fit(x[:j],t[:j])-t[j]) for j in range(2,len(x))]
        losses.append(np.mean(errors) if errors else np.nan)
    return losses


def first_divergence(a,b,motor):
    # Include only the first differing five-step block starting at an identical pose and plan.
    for j,(x,y) in enumerate(zip(a['trace'],b['trace'])):
        sl=slice(5*j,5*j+5)
        if a['actions'][sl]==b['actions'][sl]:
            continue
        if not (x['valid'] and y['valid'] and x['x']==y['x'] and x['a']==y['a']):
            return None
        target=motor(torch.tensor(x['a'])).numpy()
        return [float(np.linalg.norm(target-torch_obs)) for torch_obs in
                (np.array(x['measured']),np.array(y['measured']))]


def summary(pairs):
    if not pairs:
        return dict(n=0)
    a,b=np.array(pairs).T
    return dict(n=len(pairs),recurrent=float(a.mean()),control=float(b.mean()),
                closer=int((a<b).sum()),further=int((a>b).sum()))


@torch.no_grad()
def diagnose(out):
    audit=json.loads((out/'audit.json').read_text())
    raw={c:[] for c in CASES}
    matched={k:{c:[] for c in CASES} for k in ('static','prior')}
    for seed in SEEDS:
        folder=out/str(seed)
        bundle,bank=prepare(seed)
        loop=PlasticLoop(bundle,archive=Archive(bank))
        variants=json.loads((folder/'graphs.json').read_text())
        graphs={k:v['selected'] for k,v in variants.items()}
        graphs.update(static=STATIC,stripped=remove_memory(graphs['recurrent']))
        for c in CASES:
            trials={m:json.loads((folder/f'{c}-{m}.json').read_text())['trials']
                    for m in ('static','prior','recurrent')}
            data=sequence(trials['prior'])
            raw[c].append({k:errors(g,data,loop.linear) for k,g in graphs.items()})
            for k in matched:
                for a,b in zip(trials['recurrent'],trials[k],strict=True):
                    pair=first_divergence(a,b,loop.model.motor)
                    if pair is not None:
                        matched[k][c].append(pair)
    report=dict(first={},predictions={},differences={})
    for k,v in matched.items():
        report['first'][k]={c:summary(pairs) for c,pairs in v.items()}
        report['first'][k]['all']=summary(sum(v.values(),[]))
    for c in CASES:
        report['predictions'][c]={k:float(np.nanmean([p[k] for p in raw[c]])) for k in graphs}
    # Resample matched opening groups, keeping all available seeds and conditions together.
    a={k:np.array([p[k] for c in CASES for p in raw[c]]) for k in graphs}
    idx=np.random.default_rng(8128).integers(0,30,(20000,30))
    for k,v in a.items():
        np.testing.assert_allclose(np.nanmean(v),audit['common'][k]['error'])
        if k=='recurrent':
            continue
        d=a['recurrent']-v
        boot=np.nansum(d,0)[idx].sum(1)/np.isfinite(d).sum(0)[idx].sum(1)
        report['differences'][k]=dict(delta=float(np.nanmean(d)),bounds=np.quantile(boot,[.025,.975]).tolist())
    write(out/'diagnosis.json',report)
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    diagnose(p.parse_args().out)
