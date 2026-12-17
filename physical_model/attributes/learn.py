"""Discover factors of compound activity, then distill each one to a sensory unit."""
from itertools import combinations
import numpy as np
from ..compounds.model import Population,aggregate,communicate,samples
from ..goal_context.control import key
from ..relations.network import activity
from .runtime import features


def examples(records,groups,matcher=None):
    x,c,resets,target,g=samples(records,groups,matcher)
    observed=[]
    for r in records:
        for a,b in zip(r['trace'],r['trace'][1:]):
            if not (a['valid'] and b['valid']):
                continue
            k=key(a)
            rep=matcher.recognize(k) if matcher else a['allocation']
            if activity(rep) is not None:
                observed.append(k)
    return x,c,resets,target,g,np.column_stack((observed,c))


def responses(population,x,c,resets):
    pop=Population(population)
    rows=[]
    for current,proximity,first in zip(x,c,resets,strict=True):
        if first:
            pop.reset()
        rows.append(pop.step(current,proximity))
    gates,private,_=map(np.stack,zip(*rows))
    # Discover shared behavior before messages, to avoid counting relayed signals twice.
    matrix=(np.sqrt(gates[...,None])*private).reshape(len(x),-1)
    prediction=aggregate(gates,communicate(population,gates,private,'linked'))
    return matrix,prediction


def design(observed,resets,decay):
    h=np.zeros(7)
    history=[]
    for x,first in zip(observed,resets,strict=True):
        if first:
            h=np.zeros(7)
        history.append(h)
        h=decay*h+(1-decay)*x
    return features(observed,np.stack(history))


def fit(x,y):
    reg=np.eye(x.shape[1])*1.5
    reg[0,0]=0.
    return np.linalg.solve(x.T@x+reg,x.T@y)


def cv(x,y,groups):
    pred=np.zeros_like(y)
    for fold in np.array_split(np.unique(groups),5):
        v=np.isin(groups,fold)
        pred[v]=x[v]@fit(x[~v],y[~v])
    return 1.-np.mean((pred-y)**2,axis=0)/np.var(y,axis=0).clip(min=1e-10)


def discover(population,data):
    x,c,reset,target,groups,observed=data
    matrix,_=responses(population,x,c,reset)
    mean=matrix.mean(0)
    std=matrix.std(0).clip(min=.03)
    z=(matrix-mean)/std
    # Use an eigensystem of the small feature covariance, with a fixed sign convention.
    eig,v=np.linalg.eigh(z.T@z/len(z))
    ix=np.argsort(-eig)
    eig,v=eig[ix],v[:,ix]
    v*=np.where(v[np.abs(v).argmax(0),np.arange(len(eig))]<0,-1.,1.)
    shares=eig/eig.sum()
    factors=(z@v)/np.sqrt(eig.clip(min=1e-10))
    y=(target-population['mean'])/population['scale']
    designs={d:design(observed,reset,d) for d in (.15,.55,.9)}
    scores={d:cv(f,factors,groups) for d,f in designs.items()}
    units=[]
    provenance=[]
    for j,share in enumerate(shares):
        if share<.02:
            break
        loading=v[:,j].reshape(-1,4)
        mass=np.sum(loading**2,axis=1)
        contributors=np.flatnonzero(mass>=.04).tolist()
        parents=[set(a['parents']) for a in population['cells']]
        disjoint=any(not parents[a]&parents[b] for a,b in combinations(contributors,2))
        decay=max(scores,key=lambda d:scores[d][j])
        quality=float(scores[decay][j])
        admitted=len(contributors)>=3 and disjoint and mass.max()<=.55 and quality>=.2
        report=dict(component=j+1,variance=float(share),mass=mass.tolist(),sources=contributors,
                    disjoint=disjoint,cv=quality,loading=loading.tolist(),sigma=float(np.sqrt(eig[j])))
        provenance.append(report)
        if admitted:
            label='A'+str(j+1)
            report['id']=label
            t=factors[:,j]
            # Orthogonal teacher targets allow a separate, local output projection per unit.
            units.append(dict(id=label,decay=decay,encoder=fit(designs[decay],t).tolist(),
                              output=(t@y/(t@t+1.5)).tolist()))
    if not units:
        raise ValueError('No shared factor met admission criteria')
    direct=fit(designs[.55],y)
    return dict(version=1,units=units,bias=y.mean(0).tolist()),dict(
        n=len(x),center=mean.tolist(),std=std.tolist(),factors=provenance,direct=direct.tolist())
