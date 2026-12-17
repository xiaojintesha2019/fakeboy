"""Each receiver selects its inputs independently by group-held-out prediction."""
from itertools import combinations
import numpy as np
import torch
from ..goal_context.control import GoalLoop,key,need


def activity(report):
    if report['reason'] in ('unreliable','insufficient'):
        return None
    return np.exp(-.5*(np.asarray(report['distances'])/.48)**2)


def dataset(records,groups,matcher):
    samples=[]
    for trial,group in zip(records,groups,strict=True):
        prev=last=None
        for b in trial['trace']:
            if not b['valid']:
                prev=last=None
                continue
            now=activity(matcher.recognize(key(b)))
            if now is None:
                prev=last=None
                continue
            if last is not None:
                samples.append((*last,now,group))
            x=torch.tensor(b['y'])
            proximity=need(x,x,0.)[1]
            last=(now,np.zeros_like(now) if prev is None else prev,proximity)
            prev=now
    return tuple(map(np.array,zip(*samples)))


def features(n,i):
    others=[j for j in range(n) if j!=i]
    return ([('now',j) for j in others]+[('lag',j) for j in others]+
            [('contact',j) for j in others]+[('pair',j,k) for j,k in combinations(others,2)])


def channel(term,x,h,c):
    kind,j=term[:2]
    if kind=='lag':
        return h[...,j]
    if kind=='contact':
        return x[...,j]*c
    if kind=='pair':
        return x[...,j]*x[...,term[2]]
    return x[...,j]


def base(x,h,c,i):
    return np.stack([np.ones_like(c),x[...,i],h[...,i],c,x[...,i]*c],axis=-1)


def solve(x,y):
    p=np.eye(x.shape[1])*.8
    p[0,0]=0.
    return np.linalg.solve(x.T@x+p,x.T@y)


def train(samples,seed):
    x,h,c,y,groups=samples
    rng=np.random.default_rng(89000+seed)
    items=np.unique(groups)
    if x.shape[1]<3:
        raise ValueError('At least three concepts required for the shuffle control')
    if len(items)<5:
        raise ValueError('At least five groups required')
    folds=[np.isin(groups,f) for f in np.array_split(items,5)]
    units=[]
    for i in range(x.shape[1]):
        candidates=features(x.shape[1],i)
        source=np.column_stack([channel(t,x,h,c) for t in candidates])
        design=base(x,h,c,i)
        target=y[:,i]
        def loss(z):
            total=0.
            for valid in folds:
                fit=solve(z[~valid],target[~valid])
                total+=np.sum((target[valid]-z[valid]@fit)**2)
            return float(total/len(z))
        self_coef=solve(design,target)
        history=[loss(design)]
        selected=[]
        for _ in range(5):
            scores=[loss(np.column_stack([design,source[:,j]])) if j not in selected else np.inf
                    for j in range(len(candidates))]
            j=int(np.argmin(scores))
            if scores[j]>=history[-1]*.997:
                break
            history.append(scores[j])
            selected.append(j)
            design=np.column_stack([design,source[:,j]])
        weights=solve(design,target)
        others=[j for j in range(x.shape[1]) if j!=i]
        # One derangement per receiver preserves sign, type and number of inputs.
        perm=list(map(int,rng.permutation(others)))
        while any(a==b for a,b in zip(perm,others)):
            perm=list(map(int,rng.permutation(others)))
        shuffle=dict(zip(others,perm))
        edges=[]
        for j,w in zip(selected,weights[5:]):
            t=candidates[j]
            edges.append(dict(term=list(t),coef=float(w),
                              scrambled=[t[0],*[shuffle[k] for k in t[1:]]]))
        units.append(dict(self_only=self_coef.tolist(),local=weights[:5].tolist(),edges=edges,cv=history))
    return dict(samples=len(x),groups=len(items),units=units)


def predict(net,x,h,c,mode='learned'):
    outputs=[]
    for i,u in enumerate(net['units']):
        local=base(x,h,c,i)
        if mode=='isolated':
            value=local@u['self_only']
        else:
            value=local@u['local']
            for edge in u['edges']:
                term=edge['scrambled'] if mode=='shuffled' else edge['term']
                if mode=='without_'+term[0]:
                    continue
                value=value+channel(term,x,h,c)*edge['coef']
        outputs.append(value)
    return np.stack(outputs,axis=-1).clip(0,1)


def route(report,roles,net,previous,mode):
    now=activity(report)
    if now is None:
        return None
    history=np.zeros_like(now) if previous is None else previous
    forecast=predict(net,now,history,report['contact'],mode)
    profile=np.asarray(roles['profile'])
    focus=np.exp(3.5*((profile-1)@np.array(report['demand'])))
    # Current sensory evidence is required even for a strong prediction.
    mask=(np.array(report['distances'])<=1.1)&(np.array(roles['support'])>=3)
    w=mask*now*focus*(.25+forecast)
    w[w<.18*w.max()]=0.
    if w.any():
        w/=w.sum()
    confidence=float(np.mean(report['reliability']))*(.5 if report['reason']=='ambiguous' else 1.)
    cost=1.+confidence*np.clip((w@profile-1)*.85,-.4,.4) if w.any() else np.ones(3)
    return now,forecast,w,cost/cost.mean()


class RelationLoop(GoalLoop):
    def __init__(self,*args,net,mode):
        if mode not in ('isolated','shuffled','learned'):
            raise ValueError(mode)
        self.net,self.relation_mode=net,mode
        super().__init__(*args,'context')

    def reset(self):
        super().reset()
        self.previous=None

    @torch.no_grad()
    def complete(self,y,valid=True):
        b=super().complete(y,valid)
        a=b.get('allocation')
        result=route(a,self.roles,self.net,self.previous,self.relation_mode) if a else None
        if result is None:
            self.previous=None
            return b
        self.previous,forecast,w,cost=result
        a.update(weights=w.tolist(),cost=cost.tolist(),forecast=forecast.tolist())
        return b
