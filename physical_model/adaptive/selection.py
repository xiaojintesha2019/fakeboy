"""Propose reversible edits from past live feedback only."""
import copy
import hashlib
import torch
from ..coordination.network import Assembly
from ..benchmarks.central.specialists import outcome,frame
from ..benchmarks.central.routing import local_fit
from ..benchmarks.differentiation.tree import effective_inputs
from ..benchmarks.differentiation.evolve import robust

STEPS = 80
MAX_UNITS = 4


def identity(version):
    tree = version['tree']
    h = hashlib.sha256(repr((tree['gates'],tree['leaves'],tree['sites'],version['linked'])).encode())
    for source in (tree['weights'],version['router']):
        for k,v in source.items():
            h.update(k.encode())
            h.update(v.numpy().tobytes())
    return h.hexdigest()


def live_data(trials):
    rows = [r for t in trials for r in t['trace'] if r['valid']]
    if not rows:
        return None
    x,a,y = [torch.tensor([r[k] for r in rows]) for k in ('x','a','y')]
    return x,a,y


def measured(batch):
    x,a,y = batch
    return effective_inputs(x,(y[:,:2]-x[:,:2])*256),outcome(x,y,frame(x))


@torch.no_grad()
def division(net,x,y):
    # Split on persistent differences in the residual vector, including magnitude.
    routing = net.tree.routing(x)
    best = None
    for key,leaf in net.tree.leaves.items():
        idx = (routing[key][:,0]>.35).nonzero().flatten()
        if len(idx)<20:
            continue
        diff = (leaf(x[idx])-y[idx]).clamp(-1.5,1.5)
        signals = torch.cat((diff,diff.norm(dim=1,keepdim=True)),1)
        if min(float(p[:,-1].mean()) for p in signals.chunk(2))<.045:
            continue
        for axis,v in enumerate(x[idx].T):
            for q in (.33,.5,.67):
                threshold = v.quantile(q)
                left = v<threshold
                if min(int(left.sum()),int((~left).sum()))<8:
                    continue
                contrast = (signals[left].mean(0)-signals[~left].mean(0)).square().sum()
                score = float(contrast*left.sum()*(~left).sum()/len(idx))
                if best is None or score>best['score']:
                    best = dict(parent=key,axis=axis,cut=float(threshold),
                                width=max(.04,float(v.std())*.15),score=score,count=len(idx))
    return best if best and best['score']>.05 else None


def inherit(net,tree):
    """Map the old link MLP onto the expanded or compacted input/output channels."""
    result = Assembly(tree)
    if not result.linked or not net.linked:
        return result
    old,new = list(net.tree.leaves),list(tree.leaves)
    with torch.no_grad():
        for i in [0,2]:
            result.router[i].bias.copy_(net.router[i].bias)
        result.router[2].weight.copy_(net.router[2].weight)
        result.router[0].weight[:,:10].copy_(net.router[0].weight[:,:10])
        for k,name in enumerate(new):
            source = [j for j,s in enumerate(old) if s==name or s==name[:-1] or s[:-1]==name]
            assert source
            channels = [10+j*3+d for j in source for d in range(3)]
            divisor = 2 if name[:-1] in old else 1
            cols = net.router[0].weight[:,channels].reshape(48,-1,3).sum(1)/divisor
            result.router[0].weight[:,10+3*k:13+3*k].copy_(cols)
            for g in range(2):
                rows = [g*len(old)+j for j in source]
                for attr in ('weight','bias'):
                    getattr(result.router[4],attr)[g*len(new)+k].copy_(getattr(net.router[4],attr)[rows].mean(0))
    return result


def propose(version,history,archive,seed,device):
    torch.manual_seed(seed)
    net = Assembly.restore(version)
    batch = live_data(history)
    info = dict(blocks=0,updates={},split=None)
    if batch is None or len(batch[0])<20:
        return {},info
    x,y = measured(batch)
    info['blocks'] = len(x)
    split = division(net,x,y)
    info['split'] = split
    # Original training transitions keep new leaves usable outside the current window.
    repeat = max(1,min(24,round(len(archive[0])/(2*len(x)))))
    mixed = tuple(torch.cat((a,b.repeat(repeat,1))) for a,b in zip(archive,batch))
    features,truth = measured(mixed)
    candidates = {}
    def finish(name,model,offset,steps):
        if model.linked:
            model.fit_links(*mixed,seed+offset,device,STEPS)
            steps += STEPS
        info['updates'][name] = steps
        candidates[name] = model.snapshot()
    if net.linked:
        finish('relink',copy.deepcopy(net),1,0)
    if net.count<MAX_UNITS and split is not None:
        parent = split['parent']
        tree = net.tree.split(parent,(split['axis'],split['cut'],split['width']))
        route = tree.routing(features)
        for i in range(2):
            key = parent+str(i)
            local = route[key][:,0]>.12
            local_fit(tree.leaves[key].requires_grad_(True),(features[local],truth[local]),
                      robust,STEPS,seed+3+i,device)
        finish('split',inherit(net,tree),5,2*STEPS)
    pairs = net.tree.siblings()
    if pairs:
        # Siblings agree on the measured contexts, so they may be redundant.
        with torch.no_grad():
            route = net.tree.routing(x)
            def discrepancy(p):
                d = net.tree.leaves[p+'0'](x)-net.tree.leaves[p+'1'](x)
                return float((route[p]*d.abs()).mean())
            parent = min(pairs,key=discrepancy)
            info['merge'] = dict(parent=parent,disagreement=discrepancy(parent))
            keep = str(int(route[parent+'1'].mean()>route[parent+'0'].mean()))
            student = net.tree.collapse(parent,keep)
            mask = net.tree.routing(features)[parent][:,0]>.12
            target = .65*truth+.35*net.predict_block(*mixed[:2])[-1]
        if mask.any():
            local_fit(student.leaves[parent].requires_grad_(True),(features[mask],target[mask]),
                      robust,STEPS,seed+6,device)
            finish('merge',inherit(net,student),7,STEPS)
    return candidates,info


@torch.no_grad()
def metrics(version,trials,common):
    net = Assembly.restore(version)
    data = live_data(common)
    value = None
    if data is not None:
        x,a,y = data
        _,truth = measured(data)
        pred = net.predict_block(x,a)[-1]
        value = float((pred-truth).norm(dim=1).clamp_max(3).mean())
    return dict(hits=sum(t['success'] for t in trials),steps=sum(len(t['actions']) for t in trials),
                units=net.count,error=value)


def choose(scores):
    base = scores['active']
    if base['error'] is None:
        return 'active'
    if 'previous' in scores:
        prev = scores['previous']
        if prev['hits']>=base['hits']+2 or (prev['hits']>=base['hits'] and
              prev['error']*1.30<base['error']):
            return 'previous'
    def rank(v):
        return v['hits']-.8*v['error']-.001*v['steps']-.02*v['units']
    safe = [k for k,s in scores.items() if k not in ('active','previous')
            and s['hits']>=base['hits'] and s['error']<=1.12*base['error']]
    if safe:
        k = max(safe,key=lambda k:rank(scores[k]))
        if rank(scores[k])>rank(base)+.012:
            return k
    return 'active'
