"""Generate predictive units from repeated co-activation and compare by behavior."""
from itertools import combinations
import numpy as np
import torch
from ..relations.network import activity
from ..goal_context.control import key,need

AXES=('drive','translation','rotation','progress')


def outcome(b):
    delta=np.subtract(b['y'][2:],b['x'][2:]).reshape(2,2)*256
    return np.array([np.linalg.norm(np.subtract(b['measured'],b['expected'])),
                     *np.linalg.norm(delta,axis=1),b['evolution']['progress']]).clip(-90,90)


def samples(records,groups,matcher=None):
    rows=[]
    for r,g in zip(records,groups,strict=True):
        reset=True
        trace=r['trace']
        for a,b in zip(trace,trace[1:]):
            if not a['valid'] or not b['valid']:
                reset=True
                continue
            if matcher is None:
                report=a['allocation']
                c=report['contact']
            else:
                report=matcher.recognize(key(a))
                state=torch.tensor(a['y'])
                c=need(state,state,0.)[1]
            x=activity(report)
            if x is None:
                reset=True
                continue
            rows.append((x,c,reset,outcome(b),g))
            reset=False
    return tuple(map(np.asarray,zip(*rows)))


def feature(a,b,c,h):
    joint=a*b
    return np.stack([np.ones_like(a),a,b,c,joint,abs(a-b),h,joint-h,
                     c*joint,np.tanh(4*(joint-h))],axis=-1)


def scan(x,c,reset,pair,decay):
    a,b=x[:,pair].T
    h=0.
    memory=[]
    for start,v in zip(reset,a*b):
        if start:
            h=0.
        memory.append(h)
        h=decay*h+(1-decay)*v
    return feature(a,b,c,np.asarray(memory))


def regress(f,y,w):
    reg=np.eye(f.shape[1])*.45
    reg[0,0]=.0001
    return np.linalg.solve(f.T@(f*w[:,None])+reg,f.T@(y*w[:,None]))


def crossfit(f,y,w,folds):
    pred=np.empty_like(y)
    for v in folds:
        pred[v]=f[v]@regress(f[~v],y[~v],w[~v])
    return pred


def links_in(net):
    return {tuple(sorted((i,k))) for i,u in enumerate(net['units'])
            for e in u['edges'] for k in e['term'][1:]}


def compare(a,b,base_edges):
    if not set(a['parents']).isdisjoint(b['parents']):
        return None
    baseline=any(tuple(sorted((i,j))) in base_edges for i in a['parents'] for j in b['parents'])
    left,right=np.array(a['signature']),np.array(b['signature'])
    return dict(strict=not baseline,gap=(right-left).tolist(),
                opposite=((left*right<0)&(np.minimum(abs(left),abs(right))>.05)).tolist())


def generate(data,net):
    x,c,reset,target,groups=data
    splits=np.array_split(np.unique(groups),5)
    if min(map(len,splits))<1:
        raise ValueError('Need five distinct opening groups')
    folds=[np.isin(groups,g) for g in splits]
    mu=target.mean(0)
    scale=target.std(0).clip(min=1.)
    y=(target-mu)/scale
    cells=[]
    gates=[]
    predictions=[]
    reviewed=[]
    for pair in combinations(range(x.shape[1]),2):
        g=x[:,pair].prod(1)
        count=len(np.unique(groups[g>.04]))
        if count<6:
            continue
        w=.08+g
        f=scan(x,c,reset,pair,.5)
        def error(p):
            return float(np.average(((y-p)**2).mean(1),weights=w))
        baseline=error(crossfit(f[:,:4],y,w,folds))
        options=[]
        for decay in (.25,.65,.9):
            z=scan(x,c,reset,pair,decay)
            p=crossfit(z,y,w,folds)
            options.append((error(p),decay,z,p))
        loss,decay,z,p=min(options,key=lambda a:a[0])
        reviewed.append(dict(pair=list(pair),groups=count,baseline=baseline,loss=loss))
        if loss>=.998*baseline:
            continue
        # Deviations in future physical outcomes, conditioned on activation of both parents.
        signature=np.average(y,axis=0,weights=g**2)
        cells.append(dict(parents=list(pair),decay=decay,support=count,loss=loss,
            baseline=baseline,weights=regress(z,y,w).tolist(),linear=regress(f[:,:4],y,w).tolist(),
            signature=signature.tolist()))
        gates.append(g)
        predictions.append(p)
    if not cells:
        raise ValueError('No predictive compound passed admission')
    comparisons=[]
    for i,j in combinations(range(len(cells)),2):
        detail=compare(cells[i],cells[j],links_in(net))
        if detail is not None:
            comparisons.append(dict(i=i,j=j,**detail))
    return dict(cells=cells,comparisons=comparisons,reviewed=reviewed,
                mean=mu.tolist(),scale=scale.tolist(),samples=len(x)),np.stack(gates,1),np.stack(predictions,1),y,folds


def connect(net,gates,predictions,y,folds):
    """Receiver fits one source/channel per output to its own out-of-fold error."""
    links=[]
    for i,cell in enumerate(net['cells']):
        w=.08+gates[:,i]
        options=[]
        for comp in net['comparisons']:
            if i not in (comp['i'],comp['j']):
                continue
            j=comp['j'] if i==comp['i'] else comp['i']
            for dim in range(4):
                options.append((j,dim,comp))
        if not options:
            continue
        messages=np.stack([np.sqrt(gates[:,j])*predictions[:,j,d] for j,d,_ in options],1)
        residual=y-predictions[:,i]
        def coefficients(idx):
            f=messages[idx]
            return ((f*w[idx,None]).T@residual[idx]) / ((f*f).T@w[idx]+2.)[:,None]
        errors=np.zeros((len(options),4))
        for v in folds:
            diff=residual[v,None,:]-messages[v,:,None]*coefficients(~v)
            errors+=np.sum(w[v,None,None]*diff**2,0)
        baseline=w@(residual**2)
        coefs=coefficients(slice(None))
        for axis in range(4):
            best=int(errors[:,axis].argmin())
            gain=1-errors[best,axis]/max(baseline[axis],1e-12)
            if gain<.003:
                continue
            j,d,comp=options[best]
            links.append(dict(src=j,channel=d,dst=i,axis=axis,coef=float(coefs[best,axis]),
                              gain=float(gain),strict=comp['strict']))
    net['links']=links
    return net


def communicate(net,gates,private,mode):
    # Synchronous send: all receivers use the unmodified donor states.
    if mode in ('private','linear'):
        return private
    if mode not in ('linked','scrambled','no_strict','no_cross'):
        raise ValueError(mode)
    result=private.copy()
    for e in net['links']:
        if mode=='no_strict' and e['strict']:
            continue
        if mode=='no_cross' and e['channel']!=e['axis']:
            continue
        src=e['src']
        dim=(e['channel']+1)%4 if mode=='scrambled' else e['channel']
        result[...,e['dst'],e['axis']]+=e['coef']*np.sqrt(gates[...,src])*private[...,src,dim]
    return result


class Population:
    def __init__(self,net):
        self.net=net
        self.parents=np.array([u['parents'] for u in net['cells']])
        self.decay=np.array([u['decay'] for u in net['cells']])
        self.weights=np.array([u['weights'] for u in net['cells']])
        self.linear=np.array([u['linear'] for u in net['cells']])
        self.reset()

    def reset(self):
        self.h=np.zeros(len(self.parents))

    def step(self,x,c):
        a,b=np.asarray(x)[self.parents].T
        f=feature(a,b,np.full_like(a,c,dtype=float),self.h)
        gates=a*b
        self.h=self.decay*self.h+(1-self.decay)*gates
        private=np.einsum('ik,ikd->id',f,self.weights)
        linear=np.einsum('ik,ikd->id',f[:,:4],self.linear)
        return gates,private,linear


def aggregate(gates,pred):
    w=gates**2
    return np.einsum('...i,...id->...d',w,pred)/np.maximum(w.sum(-1,keepdims=True),1e-10)
