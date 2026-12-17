"""Supplement: grow local response maps only after repeated unexplained motion."""
import torch
from .scheduler import FunctionalLoop


def fit_map(kind,x,y,scale):
    """Estimate a local two-coordinate map from issued to observed motion (column vectors)."""
    prior=torch.eye(2)*scale
    ridge=100.
    if kind=='axis':
        g=((x*y).sum(0)+ridge*scale)/(x.square().sum(0)+ridge)
        return torch.diag(g.clamp(.42,1.4))
    if kind=='turn':
        norm=x.square().sum()+ridge
        c=((x*y).sum()+ridge*scale)/norm
        s=(x[:,0]*y[:,1]-x[:,1]*y[:,0]).sum()/norm
        return torch.stack([c,-s,s,c]).reshape(2,2)
    raise ValueError(kind)


def select(records,goal_error,scale,ports):
    """Cross-check each candidate against prior blocks it did not fit."""
    if len(records)<2:
        return None,None,{}
    x,y=map(torch.stack,zip(*records))
    axis=goal_error/goal_error.norm().clamp_min(1.)
    def loss(d):
        return (d.square().sum(-1)+.5*(d@axis).square()).mean().sqrt().item()
    cost=loss(x*scale-y)
    log={'scalar':cost}
    if cost<5.:
        return None,None,log
    best,chosen,adjust=cost*.62,None,None
    for k in ports:
        left=[]
        for i in range(len(x)):
            keep=torch.arange(len(x))!=i
            m=fit_map(k,x[keep],y[keep],scale)
            left.append(m@x[i]-y[i])
        v=loss(torch.stack(left))
        log[k]=v
        if v<best and cost-v>2.5:
            m=fit_map(k,x,y,scale)
            if torch.linalg.svdvals(m).min()>=.40 and torch.linalg.svdvals(m).max()<=1.45:
                best,chosen,adjust=v,k,m
    return chosen,adjust,log


class ResponseLoop(FunctionalLoop):
    """Delayed local least squares. No environment parameters or extra rollouts."""
    def __init__(self,bundle,ports):
        self.ports=ports
        super().__init__(bundle,{},'base')

    def reset(self):
        super().reset()
        self.records=[]
        self.map=None
        self.kind=None
        self.goal=None

    def plan(self,state,goal,random,rounds):
        self.goal=goal.clone()
        return super().plan(state,goal,random,rounds)

    def issue(self,x,block,valid=True):
        if self.map is None or not valid:
            return super().issue(x,block,valid)
        # Parent applies a scalar inverse. Replace it with the admitted matrix inverse.
        nominal=block*self.std+self.mu
        sent=torch.linalg.solve(self.map,nominal.T).T
        adjusted=(sent*self.gain-self.mu)/self.std
        command=super().issue(x,adjusted,valid)
        # Weight attribution uses the intended nominal motion, not inverse commands.
        state,issued,_,ok=self.pending
        self.pending=(state,issued,block.flatten().clone(),ok)
        return command

    @torch.no_grad()
    def complete(self,y,valid=True):
        detail=super().complete(y,valid)
        detail['used']=self.kind
        if not detail['valid']:
            self.records=[]
            self.map=self.kind=None
            return detail
        x,v=torch.tensor(detail['expected']),torch.tensor(detail['measured'])
        if x.norm()>12 and 3<v.norm()<160:
            self.records=(self.records+[(x,v)])[-5:]
        self.kind,self.map,score=select(self.records,self.goal[:2]-y[:2],self.gain,self.ports)
        detail.update(admitted=self.kind,cost=score,matrix=None if self.map is None else self.map.tolist())
        return detail
