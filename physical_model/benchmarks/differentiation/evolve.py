"""Bounded evolution. Only local training error proposes divisions, validation admits them."""
import argparse
import copy
import json
from pathlib import Path

import torch

from physical_model.device_check import device_for
from ..central.experiment import SEEDS, samples
from ..central.routing import local_fit
from .tree import Tree

OUT = Path(__file__).resolve().parent/'results'
BASE = 800
LOCAL = 360
BUDGET = 9  # independent training blocks after initialization
TAX = .004


def robust(pred, target):
    return ((pred-target).square()+.01).sqrt().mean()


@torch.no_grad()
def assess(model, data, subset):
    x,a,y = samples(data,subset)
    feature, truth = model.examples(x,a,y)
    loss = (model.predict(feature)-truth).square().mean(1)
    z,actions = data['emb'][subset],data['action'][subset]
    # All six 25-step spans per clip. Count the clip only once in reports.
    inputs = torch.cat([z[:,j] for j in range(6)])
    plans = torch.cat([actions[:,j:j+5] for j in range(6)])
    finish = torch.cat([z[:,j+5] for j in range(6)])
    pred = model.rollout(inputs,plans)[:,-1]
    diff = (pred[:,2:]-finish[:,2:])*256
    return dict(local=float(loss.sqrt().mean()), terminal=float(diff.norm(dim=1).mean()),
                center=float(diff[:,:2].square().mean().sqrt()))


def ratio(metrics,baseline):
    return .5*(metrics['local']/baseline['local']+metrics['terminal']/baseline['terminal'])


@torch.no_grad()
def propose(model,x,y):
    # Divisions must explain persistent heterogeneity in local prediction residuals.
    output = model.predict(x)
    residual = (output-y).clamp(-1.5,1.5)
    severity = residual.square().mean(1).sqrt()
    weights = model.routing(x)
    proposals = []
    for leaf in model.leaves:
        idx = (weights[leaf][:,0]>.45).nonzero().flatten()
        if len(idx)<480:
            continue
        windows = [float(severity[w].mean()) for w in idx.chunk(3)]
        if min(windows)<.055:
            continue
        signals = torch.cat([residual[idx],severity[idx,None]*2],1)
        for axis,values in enumerate(x[idx].T):
            if values.max()==values.min():
                continue
            order = values.argsort()
            csum = signals[order].cumsum(0)
            size = len(values)
            cuts = torch.arange(max(200,size//5),min(size-200,4*size//5)+1)
            left = csum[cuts-1]/cuts[:,None]
            right = (csum[-1]-csum[cuts-1])/(size-cuts)[:,None]
            gain = (left-right).square().sum(1)*cuts*(size-cuts)/size
            i = gain.argmax()
            threshold = float(values[order[cuts[i]]])
            if (values<threshold).sum()<200 or (values>=threshold).sum()<200:
                continue
            proposals.append(dict(parent=leaf,axis=axis,threshold=threshold,
                softness=max(.035,.12*float(values.std())),priority=float(gain[i]),
                windows=windows,count=len(idx)))
    return sorted(proposals,key=lambda p:-p['priority'])


def train_branch(model,proposal,x,y,device,seed):
    parent = proposal['parent']
    branch = model.split(parent,tuple(proposal[k] for k in ('axis','threshold','softness')))
    weights = branch.routing(x)
    for i in (0,1):
        key = parent+str(i)
        idx = weights[key][:,0]>.12
        local_fit(branch.leaves[key],(x[idx],y[idx]),robust,LOCAL,seed+i,device)
    return branch


def record(model):
    return dict(leaves=list(model.leaves),gates=model.gates.copy(),sites=model.sites.copy())


def evolve(model,train,data,seed,device):
    x,y = model.examples(*train)
    valid = slice(500,600)
    initial = assess(model,data,valid)
    score = initial
    events = []
    versions = [model.snapshot()]
    remaining = BUDGET
    while remaining>=2:
        choices = propose(model,x,y)
        if not choices:
            break
        # Compete the two most informative observable partitions before switching.
        candidates = []
        for p in choices[:2]:
            if remaining<2:
                break
            branch = train_branch(model,p,x,y,device,seed+remaining*101)
            remaining-=2
            value = assess(branch,data,valid)
            gain = 1-ratio(value,score)
            event = dict(action='split',proposal=p,validation=value,gain=gain,
                         balance=remaining,accepted=False)
            events.append(event)
            if gain>TAX and value['local']<=score['local']*1.01 and value['terminal']<=score['terminal']*1.025:
                candidates.append((gain,branch,event))
        if not candidates:
            break
        _,model,winner = max(candidates,key=lambda c:c[0])
        score = winner['validation']
        winner.update(accepted=True,version=len(versions))
        versions.append(model.snapshot())
    # Siblings compete against direct pruning and a compact student trained on their joint output.
    for p in model.siblings():
        if remaining<1:
            break
        weights = model.routing(x)
        mask = weights[p][:,0]>.25
        reach = [float(weights[p+k].mean()) for k in ('0','1')]
        keep = str(int(reach[1]>reach[0]))
        compact = model.collapse(p,keep)
        prune = assess(compact,data,valid)
        events.append(dict(action='prune',parent=p,keep=keep,validation=prune,
                           gain=1-ratio(prune,score),balance=remaining,accepted=False))
        if ratio(prune,score)<=1+TAX:
            model,score = compact,prune
        else:
            with torch.no_grad():
                teacher = model.predict(x[mask])
            local_fit(compact.leaves[p],(x[mask],.65*y[mask]+.35*teacher),robust,
                      LOCAL,seed+3000+remaining,device)
            remaining-=1
            value = assess(compact,data,valid)
            events.append(dict(action='merge',parent=p,validation=value,gain=1-ratio(value,score),
                               balance=remaining,accepted=False))
            if ratio(value,score)>1+TAX:
                continue
            model,score = compact,value
        events[-1].update(accepted=True,version=len(versions))
        versions.append(model.snapshot())
    return model,versions,dict(initial=initial,final=score,events=events,used=BUDGET-remaining)


def train(root, seed, backend, *, kind=Tree, out=OUT):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data = torch.load(root/'pusht-moments.pt',weights_only=True)
    assert len(data['episode'].unique())==700
    folder = out/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'models.pt').exists():
        raise FileExistsError('Use a fresh output directory for a new training run')
    device,name = device_for(backend)
    train = samples(data,slice(500))
    base = kind()
    base.fit_motor(*train)
    x,y = base.examples(*train)
    local_fit(base.leaves['r'],(x,y),robust,BASE,seed,device)
    evolved,versions,report = evolve(base,train,data,seed,device)
    print(seed,name,report,flush=True)
    # Include all candidate training in the single-network optimization budget.
    matched = copy.deepcopy(base)
    for i in range(report['used']):
        local_fit(matched.leaves['r'],(x,y),robust,LOCAL,seed+10000+i,device)
    uniform = copy.deepcopy(evolved)
    uniform.uniform = True
    results = {k:assess(v,data,slice(600,None)) for k,v in
               [('root',base),('matched',matched),('evolved',evolved),('uniform',uniform)]}
    report.update(seed=seed,device=name,tree=record(evolved),test=results,
                  updates=BASE+LOCAL*report['used'])
    print(seed,results,flush=True)
    (folder/'events.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    torch.save(dict(versions=versions,matched=matched.snapshot(),train_ids=data['episode'][:500],
                    valid_ids=data['episode'][500:600]),folder/'models.pt')


def load(seed,mode,version=None,*,kind=Tree,out=OUT):
    store = torch.load(out/str(seed)/'models.pt',weights_only=True)
    if version is not None:
        return kind.restore(store['versions'][version])
    if mode not in ('root','matched','evolved','uniform'):
        raise ValueError(mode)
    snap = store['matched'] if mode=='matched' else store['versions'][0 if mode=='root' else -1]
    model = kind.restore(snap)
    model.uniform = mode=='uniform'
    return model


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--backend',choices=('directml','cpu'),default='directml')
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    args = p.parse_args()
    for seed in args.seeds:
        train(args.root,seed,args.backend)
