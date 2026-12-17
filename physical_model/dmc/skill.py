"""Distil a local stabilisation option from episodic (state, action, delta, reward) data."""
import numpy as np


def reinforce(f, reward_weights, action_dim):
    """Independent finite-horizon Bellman backups of local quadratic costs."""
    d = f.shape[0]
    result = {}
    for name, horizon, weights, effort in (
        ('reflex',1,np.ones(d),.12),
        ('stage',6,.3+reward_weights,.18),
        ('value',40,.05+reward_weights,.25)):
        q = np.diag(weights)
        p = q.copy()
        for _ in range(horizon):
            h = .98*f.T@p@f
            h[d:,d:] += effort*np.eye(action_dim)
            gain = -np.linalg.solve(h[d:,d:],h[d:,:d])
            p = q+h[:d,:d]+h[:d,d:]@gain
            p = (p+p.T)/2
        result[name] = dict(horizon=horizon,gain=gain.tolist(),cost=p.tolist())
    return result


def extract(episodes,source,local=True):
    x,y = (np.concatenate(v) for v in zip(*episodes))
    r = y[:,-1]
    if np.ptp(r)<1e-6:
        return None
    d = y.shape[1]-1
    s,u = x[:,:d],x[:,d:]
    delta = y[:,:d]
    scale = s.std(0).clip(.1)
    # Search for high-reward, slowly changing fragments even in failed episodes.
    merit = r-.15*np.linalg.norm(delta/scale,axis=1)
    best = np.argsort(-merit)[:max(8,len(episodes))]
    center = np.median(s[best],axis=0)
    distance = np.linalg.norm((s-center)/scale,axis=1)
    idx = np.argsort(distance)[:max(32,4*x.shape[1])]
    ids = np.repeat(np.arange(len(episodes)),[len(a) for a,b in episodes])
    if len(np.unique(ids[idx]))<3:
        return None
    zscale = np.maximum(np.std(s[idx],axis=0),.05)
    z = (s-center)/zscale
    design = np.column_stack((z,u))
    w = np.exp(-4*(distance/max(.001,distance[idx[-1]]))**2) if local else np.ones(len(s))
    def regression(a,b):
        return np.linalg.solve((a.T*w)@a+.01*np.eye(a.shape[1]),(a.T*w)@b)
    f = regression(design,delta/zscale).T
    # Ignore nearly constant coordinates in the local tangent dynamics.
    f[:,np.flatnonzero(s[idx].std(0)<.06*scale)] = 0
    f[:,:d] += np.eye(d)
    penalties = regression(design**2,r.max()-r)[:d].clip(0)
    weights = penalties/max(1e-6,penalties.mean())
    heads = reinforce(f,weights,u.shape[1])
    residual = np.linalg.norm(z+delta/zscale-design@f.T,axis=1)
    return dict(version=1,source=source,center=center.tolist(),scale=zscale.tolist(),
                metric=scale.tolist(),radius=float(distance[idx[-1]]),transition=f.tolist(),
                support=int(len(idx)),episodes=np.unique(ids[idx]).tolist(),top=best.tolist(),
                threshold=float(max(.1,np.quantile(residual[idx],.9)*2)),
                heads=heads,local=local,weights=weights.tolist())


class SkillPolicy:
    """Only the executed action updates the recurrent base and the feedback check."""
    def __init__(self,model,skill,mode='multi',draw_shape=None):
        self.model = model
        self.fallback = model.policy('recursive')
        self.skill = skill
        self.draw_shape = draw_shape
        self.calls = self.rejected = 0
        if skill is not None:
            if skill['version']!=1:
                raise ValueError('Unknown skill schema')
            self.gains = np.array([skill['heads'][k]['gain'] for k in ('reflex','stage','value')])
            self.mix = np.array(dict(multi=[.05,.15,.8],value=[0,0,1],reflex=[1,0,0])[mode])

    def __call__(self,state,dim,rng,memory):
        history,expected = (None,None) if memory is None else memory
        s = self.skill
        if s is not None:
            diff = state-np.array(s['center'])
            z = diff/s['scale']
            reliable = expected is None or np.linalg.norm(z-expected)<=s['threshold']
            if not reliable:
                self.rejected += 1
            if reliable and np.linalg.norm(diff/s['metric'])<=s['radius']:
                action = (self.mix@(self.gains@z)).clip(-1,1)
                _,after = self.model.predict('recursive',np.r_[state,action],history)
                self.calls += 1
                if self.draw_shape:
                    rng.random((*self.draw_shape,dim))
                return action,(after,np.asarray(s['transition'])@np.r_[z,action])
        action,after = self.fallback(state,dim,rng,history)
        return action,(after,None)
