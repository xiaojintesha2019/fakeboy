"""Fit new local residual units, testing structural admission on separate groups."""
import numpy as np
from itertools import combinations
from ..compounds.model import outcome
from .runtime import terms,layer_output


def sequence(records,bank,population):
    x,y,reset,observations=[],[],[],[]
    names=[u['id'] for u in bank['units']]
    for t in records:
        start=True
        for a,b in zip(t['trace'],t['trace'][1:]):
            if 'properties' not in a or not b['valid']:
                start=True
                continue
            p=a['properties']
            x.append([p['activations'][name] for name in names])
            observations.append(p['input'])
            y.append((outcome(b)-population['mean'])/population['scale'])
            reset.append(start)
            start=False
    return tuple(map(np.asarray,(x,y,reset,observations)))


def history(x,reset,decay):
    h=np.zeros(x.shape[1])
    past=[]
    for first,v in zip(reset,x,strict=True):
        if first:
            h=np.zeros_like(h)
        past.append(h)
        h=decay*h+(1-decay)*v
    return np.stack(past)


def fit(x,y):
    f=np.column_stack((np.ones(len(x)),x))
    penalty=2*np.eye(f.shape[1])
    penalty[0,0]=0.
    return np.linalg.solve(f.T@f+penalty,f.T@y)


def mse(x,y):
    return float(np.mean((x-y)**2))


def grow(bank,train,valid,depth=3):
    x,y,reset,_=train
    v,t,first,_=valid
    beta=fit(x,y)
    a=x@beta[1:]+beta[0]
    b=v@beta[1:]+beta[0]
    names=[u['id'] for u in bank['units']]
    spec=dict(base=bank,readout=beta.tolist(),layers=[])
    log=[]
    newest=0
    for level in range(depth):
        pairs=[list(p) for p in combinations(range(len(names)),2) if p[1]>=newest]
        if not pairs:
            break
        left,right=np.array(pairs).T
        h=history(x,reset,.55)
        hv=history(v,first,.55)
        joint=terms(x,h,left,right)
        linear=fit(x,joint)
        residual=joint-x@linear[1:]-linear[0]
        scale=residual.std(0).clip(min=.08)
        u=residual/scale
        eigen,axes=np.linalg.eigh(u.T@u/len(u))
        choices=[]
        for k in np.argsort(-eigen)[:16]:
            if eigen[k]<1e-6:
                continue
            direction=axes[:,k].copy()
            if direction[np.argmax(abs(direction))]<0:
                direction*=-1
            mass=(direction.reshape(-1,3)**2).sum(1)
            # A single source pair must not account for most of a shared property.
            if (mass>=.04).sum()<3 or mass.max()>.65:
                continue
            w=direction/scale/np.sqrt(eigen[k])
            z=(residual@w).clip(-4,4)
            q=(terms(v,hv,left,right)-v@linear[1:]-linear[0])@w
            q=q.clip(-4,4)
            coefficient=z@(y-a)/(z@z+12.)
            choices.append((z,q,w,coefficient,mass))
        baseline=mse(b,t)
        selected=[]
        while choices and len(selected)<4:
            losses=[mse(b+np.outer(q,coef),t) for _,q,_,coef,_ in choices]
            j=int(np.argmin(losses))
            if losses[j]>=.999*mse(b,t):
                break
            z,q,w,coef,mass=choices.pop(j)
            b=b+np.outer(q,coef)
            a=a+np.outer(z,coef)
            selected.append((w,coef,mass))
        log.append(dict(level=level+1,pairs=len(pairs),eligible=len(choices)+len(selected),
                        retained=len(selected),before=baseline,after=mse(b,t)))
        if not selected:
            break
        labels=[f'L{level+2}.{k+1}' for k in range(len(selected))]
        layer=dict(inputs=names.copy(),decay=.55,pairs=pairs,names=labels,
                   offset=linear[0].tolist(),linear=linear[1:].tolist(),
                   encoder=np.column_stack([p[0] for p in selected]).tolist(),
                   output=[p[1].tolist() for p in selected],mass=[p[2].tolist() for p in selected])
        newest=len(names)
        names.extend(labels)
        x=np.column_stack([x,layer_output(x,h,layer)])
        v=np.column_stack([v,layer_output(v,hv,layer)])
        spec['layers'].append(layer)
    return spec,log
