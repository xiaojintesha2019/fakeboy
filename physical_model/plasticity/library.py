"""Construct a local action correction from elementary operations."""
from itertools import combinations
import numpy as np

NAMES = ('gain','stretch','spin','shear','bias_x','bias_y','lag','amplitude','rectify')
K = len(NAMES)
# Each row selects up to three independent input paths. Zero rows are padding.
BASE = np.eye(K)
MASKS = [np.asarray([BASE[list(indices)] for indices in combinations(range(K),n)])
         for n in (1,2,3)]


def features(commands,previous):
    x,y = commands.T
    prev = np.vstack([previous,commands[:-1]])
    basis = [commands,np.stack([x,-y],1),np.stack([-y,x],1),commands[:,::-1],
             np.tile([.15,0.],(len(x),1)),np.tile([0.,.15],(len(x),1)),
             prev-commands,commands*np.abs(commands),np.abs(commands)]
    return np.stack(basis,axis=-1)


def design(motor,commands,previous):
    return motor@features(commands,previous).reshape(-1,K)


def matrix(w):
    a,b,c,d = w[:4]
    return np.array([[1+a+b-w[6],d-c],[d+c,1+a-b-w[6]]])


def valid(w):
    # Reject unstable or non-invertible combinations before issuing any action.
    if not np.isfinite(w).all() or abs(w[6])>.46 or np.max(abs(w[4:6]))>1.1:
        return False
    maps = matrix(w)[None]+np.eye(2)[None]*np.array(
        [0.,w[8],-w[8],w[7]+w[8],w[7]-w[8]])[:,None,None]
    singular = np.linalg.svd(maps,compute_uv=False)
    return bool(singular.min()>.34 and singular.max()<1.75)


def invert(target,previous,w):
    if not valid(w):
        raise ValueError('Unsafe inverse')
    m = matrix(w)
    prev = np.asarray(previous,dtype=float)
    out = []
    for desired in target:
        rhs = desired-w[4:6]*.15-w[6]*prev
        u = np.linalg.solve(m,rhs).clip(-1,1)
        # Damped Newton updates for nonlinear maps. Never exceed command limits.
        for _ in range(3):
            residual = m@u+w[7]*u*abs(u)+w[8]*abs(u)-rhs
            jac = m+np.diag(2*w[7]*abs(u)+w[8]*np.sign(u))
            if abs(np.linalg.det(jac))<.12:
                break
            step = np.linalg.solve(jac,residual).clip(-.3,.3)
            trial = (u-step).clip(-1,1)
            if np.linalg.norm(m@trial+w[7]*trial*abs(trial)+w[8]*abs(trial)-rhs)>np.linalg.norm(residual):
                break
            u = trial
        prev = u
        out.append(u)
    return np.asarray(out)


def score(err,goal):
    unit = goal/max(float(np.linalg.norm(goal)),1e-6)
    return np.sqrt(np.mean((err**2).sum(-1)+.5*(err@unit)**2,axis=-1))


def search(records,goal,dense=False):
    """Batched leave-one-block-out ridge fits and complexity-penalized selection."""
    if len(records)<2:
        return None
    x=np.stack([r[0] for r in records])
    y=np.stack([r[1] for r in records])
    best=None
    for masks in ([BASE[None]] if dense else MASKS[:min(len(x),3)]):
        k = masks.shape[1]
        f = np.einsum('ndp,ckp->cndk',x,masks)
        gram = np.einsum('cndk,cndl->cnkl',f,f)
        rhs = np.einsum('cndk,nd->cnk',f,y)
        # Withhold both coordinates of one completed segment together.
        G = gram.sum(1,keepdims=True)+100*np.eye(k)
        B = rhs.sum(1,keepdims=True)
        partial = np.linalg.solve(G-gram,(B-rhs)[...,None])[...,0]
        err = np.einsum('cndk,cnk->cnd',f,partial)-y
        loss = score(err,goal)
        index = int(np.argmin(loss))
        value = float(loss[index])+(0 if dense else .85*(k-1))
        w = np.linalg.solve(G[index,0],B[index,0])@masks[index]
        if valid(w) and (best is None or value<best[0]):
            best = (value,w)
    return best


def active(w):
    return [key for key,v in zip(NAMES,w) if abs(v)>.025]
