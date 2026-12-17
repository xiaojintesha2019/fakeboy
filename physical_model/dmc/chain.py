"""Learn and store a feedback approach to a saved stabilisation skill."""
import numpy as np
from scipy.optimize import least_squares


def coords(s):
    return np.stack((s[...,0],np.arctan2(s[...,2],s[...,1]),s[...,3],s[...,4]),axis=-1)


def difference(a,b):
    e = a-b
    e[...,1] = (e[...,1]+np.pi)%(2*np.pi)-np.pi
    return e


def features(theta,w,u):
    # Angular harmonics with velocity and actuator interactions.
    c,s = np.cos(theta),np.sin(theta)
    return np.stack([s,s*c,s*c*c,u,u*c,u*c*c,w*w*s,w*w*s*c,
                     w,w*c,w*c*c,w*u*s,w*u*s*c,w**3,w**3*c,u*u*s,u*u*s*c],axis=-1)


def fit(history):
    x,y = (np.concatenate(v) for v in zip(*history))
    z = coords(x)
    # Learn changes in velocities and residual from constant-velocity integration.
    delta = difference(coords(x[:,:5]+y[:,:5]),z)
    delta[:,:2] -= .1*z[:,2:]
    a = features(z[:,1],z[:,3],x[:,-1])
    keep = (abs(z[:,0])<1.5)&(abs(z[:,0]+y[:,0])<1.5)
    a = a[keep]
    return np.linalg.solve(a.T@a+.001*np.eye(a.shape[1]),a.T@delta[keep])


def step(z,u,weights):
    delta = features(z[...,1],z[...,3],u)@weights
    delta[...,:2] += .1*z[...,2:]
    return z+delta


def rollout(z,actions,w):
    states = [np.broadcast_to(z,actions.shape[:-1]+(4,))]
    for u in np.moveaxis(actions,-1,0):
        states.append(step(states[-1],u,w))
    return np.stack(states,axis=-2)


def build(history,skill,seed,extra=()):
    w = fit([*history,*extra])
    start = coords(np.mean([x[0,:5] for x,y in history],0))
    target = coords(np.array(skill['center']))
    def residual(actions):
        states = rollout(start,actions,w)
        e = difference(states[...,-1,:],target)*[1,3,.6,.6]
        return np.concatenate((e,.015*actions,.025*states[...,1:,0]),axis=-1)
    rng = np.random.default_rng(seed)
    n = 20
    candidates = rng.uniform(-.95,.95,(2048,n))
    cost = np.linalg.norm(residual(candidates),axis=1)
    def jac(a):
        return ((residual(a+np.eye(n)*1e-5)-residual(a))/1e-5).T
    plans = [least_squares(residual,candidates[i],jac=jac,bounds=(-.98,.98),max_nfev=35)
             for i in np.argsort(cost)[:3]]
    plan = min(plans,key=lambda p:p.cost)
    path = rollout(start,plan.x,w)
    # Back up feedback gains about the selected approach trajectory.
    q = np.diag([1.,6.,.2,.25])
    p = q*80
    gains = []
    for z,u in reversed(list(zip(path[:-1],plan.x))):
        a = np.r_[z,u]+np.eye(5)*1e-5
        f = ((step(a[:,:4],a[:,4],w)-step(z,u,w))/1e-5).T
        h = f.T@p@f
        k = -h[4,:4]/(.15+h[4,4])
        p = q+h[:4,:4]+np.outer(h[:4,4],k)
        p = (p+p.T)/2
        gains.append(k)
    return dict(start=start.tolist(),goal=target.tolist(),actions=plan.x.tolist(),
                path=path.tolist(),gains=np.array(gains[::-1]).tolist(),
                terminal_error=float(np.linalg.norm(difference(path[-1],target))),
                weights=w.tolist(),successor=skill)


class Approach:
    def __init__(self,plan,mode):
        self.plan = plan
        self.mode = mode
        self.events = []

    def __call__(self,state,dim,rng,memory):
        i = len(self.events)
        s = self.plan['successor']
        diff = state-s['center']
        inside = np.linalg.norm(diff/s['metric'])<=s['radius']
        z = diff/s['scale']
        ok = memory is None or np.linalg.norm(z-memory)<=s['threshold']
        if inside and ok and self.mode!='approach_only':
            head = s['heads']
            k = sum(p*np.array(head[h]['gain']) for p,h in
                    zip([.05,.15,.8],['reflex','stage','value']))
            act = (k@z).clip(-1,1)
            self.events.append('hold')
            return act,np.array(s['transition'])@np.r_[z,act]
        if i<len(self.plan['actions']):
            u = self.plan['actions'][i]
            if self.mode!='open':
                u += np.dot(self.plan['gains'][i],difference(coords(state),self.plan['path'][i]))
            self.events.append('approach')
            return np.clip([u],-1,1),None
        self.events.append('idle')
        return np.zeros(dim),None
