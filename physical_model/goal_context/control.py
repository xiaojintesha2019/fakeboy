"""Several memories can shape one goal. Goal weights never change the physical model."""
import numpy as np
import torch
from ..concepts.experiment import Inherited
from ..concepts.memory import signature
from ..adaptive.reflex import LOCAL_ROUNDS,LOCAL_BATCH
from ..benchmarks.central.specialists import contact_features,frame,project


def key(b):
    return signature(b['expected'],b['measured'],np.subtract(b['y'][2:],b['x'][2:]),
                     b['evolution']['progress'])


def learn_roles(matcher,records):
    # Learn a conditional profile from the following block. Each cell has its own
    # weighted sufficient statistics and cannot send gradients into the planner.
    weights=[]
    targets=[]
    for episode in records:
        trace=episode['trace']
        for a,b in zip(trace,trace[1:]):
            if not (a['valid'] and b['valid']):
                continue
            d=np.array(matcher.recognize(key(a))['distances'])
            w=np.exp(-.5*(d/.4)**2)
            delta=np.subtract(b['y'],b['x']).reshape(3,2)*256
            delta[0]-=np.asarray(b['expected'])
            weights.append(w)
            targets.append(np.linalg.norm(delta,axis=1).clip(max=90))
    w,y=np.stack(weights),np.stack(targets)
    base=y.mean(0).clip(min=1.)
    support=w.sum(0)
    relative=(w.T@y/base+4)/(support[:,None]+4)
    profile=relative/relative.mean(1,keepdims=True)
    return dict(profile=profile.tolist(),support=support.tolist(),base=base.tolist(),n=len(y))


def need(x,goal,residual):
    # Contact is estimated from vision, with no environment handle or response label.
    offset=project((x[:2]-x[2:4])[None]*256,frame(x[None]))
    _,gaps=contact_features(offset,torch.zeros_like(offset))
    proximity=float(torch.sigmoid(-gaps.min()/10))
    remaining=((goal-x)*256).view(3,2).norm(dim=1).numpy()
    demand=np.array([.12+(1-proximity)*min(remaining[0]/50,1.)+min(residual/35,1.),
                     .12+(.35+.65*proximity)*min(remaining[1]/50,1.),
                     .12+(.35+.65*proximity)*min(remaining[2]/35,1.)])
    return demand/demand.sum(),proximity,remaining


def allocation(report,roles,demand,mode):
    profile=np.asarray(roles['profile'])
    d=np.asarray(report['distances'])
    weights=np.zeros(len(d))
    if mode=='prior' or report['reason'] in ('insufficient','unreliable'):
        return weights,np.ones(3)
    allowed=(d<=1.1)&(np.asarray(roles['support'])>=3)
    affinity=np.exp(-.5*(d/.48)**2)*allowed
    if mode in ('single','context'):
        affinity*=np.exp(3.5*((profile-1)@demand))
    if not affinity.any():
        return weights,np.ones(3)
    top=np.argsort(-affinity)[:1 if mode=='single' else 3]
    weights[top]=affinity[top]
    weights[weights<.12*weights.max()]=0.
    weights/=weights.sum()
    # Blend conflicting advice, retaining a bounded contribution from the original cost.
    confidence=float(np.mean(report['reliability']))*(.5 if report['reason']=='ambiguous' else 1.)
    cost=1.+confidence*np.clip((weights@profile-1)*.85,-.4,.4)
    return weights,cost/cost.mean()


class GoalLoop(Inherited):
    def __init__(self,bundle,archive,graph,seed,matcher,roles,variant):
        self.roles=roles
        self.variant=variant
        super().__init__(bundle,archive,graph,seed,matcher)

    @torch.no_grad()
    def complete(self,y,valid=True):
        if self.pending is None:
            raise RuntimeError('Missing command')
        before=self.pending[0]
        b=super().complete(y,valid)
        if b['valid']:
            delta=(y[2:].double()-before[2:].double()).numpy()
            features=signature(b['expected'],b['measured'],delta,b['evolution']['progress'])
            report=self.memory.recognize(features)
            error=float(np.linalg.norm(np.subtract(b['measured'],b['expected'])))
            demand,contact,remaining=need(y,self.goal,error)
            weights,cost=allocation(report,self.roles,demand,self.variant)
            b['allocation']=dict(contact=contact,remaining=remaining.tolist(),error=error,
                demand=demand.tolist(),weights=weights.tolist(),cost=cost.tolist(),
                reason=report['reason'],distances=report['distances'],reliability=report['reliability'])
        return b

    @torch.no_grad()
    def revise(self,x,goal,tail,expected,report,generator):
        if self.variant=='prior' or not report['valid'] or not len(tail):
            return super().revise(x,goal,tail,expected,report,generator)
        if self.pending is not None:
            raise RuntimeError('Feedback required')
        # Mirror the frozen Reflex revision protocol. Only the endpoint metric changes.
        coeff=x.new_tensor(report['allocation']['cost']).repeat_interleave(2)
        residual=(expected-x)*256
        err=float(residual.norm())
        if err<6 and abs(report['gain']-report['before'])<.12:
            return tail,dict(samples=0,changed=False,error=err)
        original=tail.flatten(1)
        seed=original.clone()
        correction=residual[:2].clamp(-40,40)@self.controller.inverse
        seed[0]+=correction*(.8 if len(seed)>1 else 1.)
        if len(seed)>1:
            seed[1]+=.2*correction
        mean=seed
        std=torch.full_like(mean,min(.65,.22+err/100))
        best,initial,best_cost=original,None,float('inf')
        for _ in range(LOCAL_ROUNDS):
            noise=torch.randn((LOCAL_BATCH,*mean.shape),generator=generator)
            proposals=mean+noise*std
            proposals[:4]=torch.stack([original,seed,mean,best])
            actions=self.achievable(proposals)
            pred=self.model.rollout(x,actions)[:,-1]
            change=(actions-original).square().mean((1,2))
            cost=(((pred-goal)*256).square()*coeff).sum(1)+24*change
            if not torch.isfinite(cost).all():
                raise FloatingPointError('Non-finite local plan')
            if initial is None:
                initial=float(cost[0])
            indices=cost.topk(12,largest=False).indices
            if float(cost[indices[0]])<best_cost:
                best=actions[indices[0]].clone()
                best_cost=float(cost[indices[0]])
            elite=actions[indices]
            mean,std=elite.mean(0),elite.std(0).clamp_min(.06)
        changed=initial-best_cost>max(4.,.04*initial)
        if changed:
            self.last_correction+=1
            self.controller.forecast=self.model.rollout(x,best[None])[0,-1].clone()
        return (best.view_as(tail) if changed else tail),dict(
            samples=LOCAL_ROUNDS*LOCAL_BATCH,changed=changed,error=err,baseline=initial,
            selected=best_cost,remaining=len(tail))
