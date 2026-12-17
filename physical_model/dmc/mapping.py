"""Identify two position/velocity pairs and actuator polarity from local transitions."""
from itertools import permutations
import numpy as np
from scipy.linalg import solve_discrete_are


def identify(samples,gain):
    x,u,y = (np.array(v,dtype=float) for v in zip(*samples))
    if x.shape!=(len(u),4) or y.shape!=x.shape or not np.isfinite(np.c_[x,u,y]).all():
        raise ValueError('Invalid probes')
    design = np.column_stack([x,u])
    if np.linalg.matrix_rank(design)<5:
        raise ValueError('Probes do not identify local dynamics')
    f = np.linalg.lstsq(design,y,rcond=None)[0].T
    # Match displacements to the velocity at the start or midpoint of each step.
    def score(order):
        q,v = list(order[:2]),list(order[2:])
        change = y[:,q]-x[:,q]
        losses = []
        for weight in (0.,.5):
            velocity = (1-weight)*x[:,v]+weight*y[:,v]
            dt = np.clip(np.sum(change*velocity)/max(1e-12,np.sum(velocity**2)),.001,.2)
            losses.append(np.mean((change-velocity*dt)**2)/(np.mean(change**2)+1e-12))
        return min(losses)
    pairs = min(permutations(range(4)),key=score)
    # The angular coordinate has the larger effect on acceleration.
    if np.linalg.norm(f[list(pairs[2:]),pairs[0]])>np.linalg.norm(f[list(pairs[2:]),pairs[1]]):
        pairs = pairs[1],pairs[0],pairs[3],pairs[2]
    direction = np.sign(f[pairs[2],4])
    mapped = np.zeros(4)
    mapped[list(pairs)] = direction*np.array(gain)
    a,b = f[:,:4],f[:,4:]
    q = np.eye(4)
    r = np.array([[.35]])
    p = solve_discrete_are(a,b,q,r)
    local = -np.linalg.solve(r+b.T@p@b,b.T@p@a)[0]
    radius = float(max(abs(np.linalg.eigvals(a+b@mapped[None,:]))))
    return dict(order=list(pairs),direction=int(direction),mapped=mapped.tolist(),local=local.tolist(),
                error=float(score(pairs)),radius=radius)
