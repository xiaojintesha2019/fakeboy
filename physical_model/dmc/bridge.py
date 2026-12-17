"""Feedback for reaching a successor's activation region after the planned approach."""
import numpy as np
from .chain import step,coords,difference,Approach


def bridge(plan):
    # Project the learned target to a stationary fixed point of the learned model.
    goal = np.array(plan['goal'])
    goal[1:] = 0.
    w = np.array(plan['weights'])
    a = np.r_[goal,0.]+np.eye(5)*1e-5
    f = ((step(a[:,:4],a[:,4],w)-step(goal,0.,w))/1e-5).T
    q = np.diag([1.,8.,.4,.4])
    p = q.copy()
    for _ in range(60):
        h = f.T@p@f
        k = -h[4,:4]/(.35+h[4,4])
        p = q+h[:4,:4]+np.outer(h[:4,4],k)
        p = (p+p.T)/2
    return dict(**plan,bridge_goal=goal.tolist(),bridge_gain=k.tolist())


class Capture(Approach):
    def __call__(self,state,dim,rng,memory):
        act,mem=super().__call__(state,dim,rng,memory)
        if self.events[-1]=='idle':
            self.events[-1]='bridge'
            e = difference(coords(state),self.plan['bridge_goal'])
            return np.clip([np.dot(self.plan['bridge_gain'],e)],-1,1),None
        return act,mem
