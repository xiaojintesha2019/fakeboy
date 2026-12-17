"""Evolve topology by how well a local readout can adapt on past blocks."""
from collections import Counter
import numpy as np
from .graph import mutate,compute,node,STATIC,unpack

POPULATION=24
GENERATIONS=12


def sequence(trials):
    # Right padding is strictly after the episode. Invalid transitions provide
    # no labels, but the actuator and recurrent nodes still receive commands.
    u=np.zeros((len(trials),50,2))
    y=np.zeros((len(trials),10,2))
    mask=np.zeros((len(trials),10),bool)
    for i,t in enumerate(trials):
        u[i,:len(t['actions'])]=t['actions']
        for j,b in enumerate(t['trace']):
            if b['valid']:
                mask[i,j]=True
                y[i,j]=np.subtract(b['measured'],b['expected'])
    return u,y,mask


def prefix(n):
    return np.concatenate([np.zeros_like(n[:,:1]),np.cumsum(n[:,:-1],axis=1)],axis=1)


def assess(g,data,linear):
    u,y,mask=data
    k=len(g)
    values,_=compute(g,u)
    f=np.einsum('od,btdk->btok',linear,values.reshape(len(u),10,10,k))
    f=f*mask[:,:,None,None]
    # Fit separately for each prefix, never using the segment being predicted.
    gram=prefix(np.einsum('btik,btil->btkl',f,f))+np.eye(k)*100
    rhs=prefix(np.einsum('btik,bti->btk',f,y))
    w=np.linalg.solve(gram,rhs[...,None])[...,0]
    residual=np.linalg.norm(np.einsum('btik,btk->bti',f,w)-y,axis=-1)
    usable=mask & (prefix(mask.astype(int))>=2)
    count=usable.sum(1)
    if not count.any():
        raise ValueError('Too few complete observations')
    losses=(residual*usable).sum(1)/count.clip(min=1)
    error=float(losses[count>0].mean())
    cost=.08*k+.04*sum(bool(n[4]) for n in g)
    return dict(error=error,episodes=int((count>0).sum()),blocks=int(usable.sum()),
                complexity=cost,objective=error+cost)


def evolve(train,valid,linear,seed,stateful):
    rng=np.random.default_rng(8400+seed)
    root=(STATIC[0],)
    population=[root]
    visited=set()
    history=[]
    edits=Counter()
    rankings={}
    birth={}
    for step in range(GENERATIONS):
        batch=[]
        for _ in range(10000):
            if len(batch)==POPULATION:
                break
            source=population[int(rng.integers(len(population)))]
            if rng.random()<.18:
                g=tuple(node(rng,j,stateful) for j in range(int(rng.integers(1,5))))
                op='restart'
            else:
                g,op=mutate(source,rng,stateful)
            # The seed has no parent. Rediscovering it would close a lineage cycle.
            if g==root or g in visited:
                continue
            visited.add(g)
            edits[op]+=1
            birth[g]=(op,source if op!='restart' else None)
            batch.append(g)
        assert len(batch)==POPULATION
        for g in batch:
            rankings[g]=assess(g,train,linear)
        population=sorted(rankings,key=lambda g:rankings[g]['objective'])[:6]
        leader=population[0]
        history.append(dict(generation=step+1,graph=leader,train=rankings[leader]))
    # Only the six training finalists are scored on validation.
    finalists=[dict(graph=g,train=rankings[g],valid=assess(g,valid,linear)) for g in population]
    best=min(finalists,key=lambda e:e['valid']['objective'])
    path=[]
    g=best['graph']
    while g in birth:
        assert len(path)<len(birth)
        op,parent=birth[g]
        path.append(dict(graph=g,edit=op))
        g=parent
    return dict(edits=dict(edits),searched=len(visited),history=history,finalists=finalists,
                selected=best['graph'],lineage=path[::-1],valid=best['valid'])
