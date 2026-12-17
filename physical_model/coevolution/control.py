"""Prospective tournaments on issued commands, isolated from planning and simulation."""
import numpy as np
import torch
from ..adaptive.reflex import ContextAssembly
from ..coordination.network import mix
from ..benchmarks.central.specialists import frame,combine
from ..micrograph.control import GraphLoop
from ..micrograph.graph import mutate,compute,fit,unpack
from ..plasticity.library import score

OFF=(-1,-1)
WIDTH=6


def blend(w,links):
    """Each head may acquire one direct edge to a local expert."""
    if all(pair==OFF for pair in links):
        return w
    idx=torch.tensor(links,device=w.device)
    direct=torch.nn.functional.one_hot(idx.clamp_min(0),w.shape[-1]).to(w)
    return torch.where((idx>=0).unsqueeze(-1),.65*w+.35*direct,w)


class Linked(ContextAssembly):
    links=OFF

    def weights(self,context,prior,adjust=None):
        w=super().weights(context,prior,adjust)
        return w if self.links==OFF else blend(w,[self.links])


def spawn(parent,costs,rng,mode):
    graph,links=parent
    options=[parent]
    edits=['current']
    costs=np.asarray(costs).mean(0)
    best=tuple(map(int,costs.argmin(1)))
    for _ in range(256):
        g,edit=mutate(graph,rng,True)
        if g in [p[0] for p in options]:
            continue
        k=len(options)
        edge=OFF
        if mode=='joint' and costs.shape[1]>1:
            edge=[links,OFF,(best[0],-1),(-1,best[1]),best,best][k-1]
        options.append((g,edge))
        edits.append(edit)
        if k==WIDTH:
            return options,edits
    raise RuntimeError('Insufficient mutations')


def history(graph,cmd,linear):
    values,h=compute(graph,np.concatenate(cmd))
    return linear@values.reshape(len(cmd),10,len(graph)),h


def loss(forecasts,y,goal,mode):
    e=(forecasts-y)*256
    drive=e[:,:2].norm(dim=1)
    pose=e[:,2:].norm(dim=1)
    gap=(forecasts[:,2:]-goal[2:]).norm(dim=1)
    progress=(gap-(y[2:]-goal[2:]).norm()).abs()*256
    return (drive if mode=='local' else .4*drive+pose+.5*progress).numpy()


def complexity(pair):
    graph,links=pair
    return .08*len(graph)+.04*sum(bool(n[-1]) for n in graph)+.06*sum(i>=0 for i in links)


def decide(values,progress,probation):
    if probation:
        return 'rollback' if values[0]>values[1]+1. or progress < -12. else 'retain'
    winner=int(np.argmin(values))
    return winner if values[winner]+.35<values[0] else 0


class Online(GraphLoop):
    def __init__(self,bundle,bank,graph,mode,seed):
        if mode not in ('local','task','joint'):
            raise ValueError(mode)
        self.initial=(unpack(graph),OFF)
        self.mode=mode
        self.seed=seed
        super().__init__(bundle,bank,graph)
        self.model=Linked.restore(bundle['versions'][-1]).requires_grad_(False)
        self.controller.primary=self.model
        self.reset()

    def reset(self):
        super().reset()
        self.graph,self.model.links=self.initial
        self.rng=np.random.default_rng(98710+self.seed)
        self.cmd=[]
        self.targets=[]
        self.costs=[]
        self.pool=None
        self.backup=None
        self.forecasts=None
        self.scores=[]
        self.age=0
        self.version=0

    @property
    def pair(self):
        return self.graph,self.model.links

    def forecast(self,x,commands):
        """No observation from the pending block is available when this runs."""
        predicted=[]
        for graph,_ in self.pool:
            f,h=history(graph,self.cmd,self.linear)
            w=fit(f,np.stack(self.targets))
            values,_=compute(graph,commands,h)
            if not np.isfinite(w).all() or np.linalg.norm(w)>=2.5:
                w=np.zeros_like(w)
            predicted.append(commands+values@w)
        a=(torch.tensor(np.stack(predicted),dtype=x.dtype)-self.mu)/self.std
        states=x.expand(len(a),-1)
        drive,ctx,prior,pred=self.model.messages(states,a.flatten(1))
        base=ContextAssembly.weights(self.model,ctx,prior)
        w=blend(base,[link for _,link in self.pool])
        return combine(states,drive,frame(states),mix(w,pred))

    @torch.no_grad()
    def issue(self,x,block,valid=True):
        sent=super().issue(x,block,valid)
        self.forecasts=None
        if valid and self.pool:
            self.forecasts=self.forecast(x,sent.double().numpy())
        return sent

    def install(self,pair,y,detail):
        # Reconstruct only from already issued actions, never copy node states by index.
        self.graph,self.model.links=pair
        self.version+=1
        f,self.hidden=history(self.graph,self.cmd,self.linear)
        d=np.stack(self.targets)
        xs=np.stack([x for _,_,x in self.local])
        self.local=list(zip(f,d,xs))
        self.readout=None
        old=detail.get('choice',{})
        self.weights=np.array(old['weights']) if 'weights' in old else None
        self.ref=old.get('ref')
        if len(d)<2:
            return
        goal=(self.goal[:2]-y[:2]).numpy()
        baseline=float(score(d-(self.gain-1)*xs,goal))
        if baseline<4.5:
            return
        other=np.where(~np.eye(len(d),dtype=bool))[1].reshape(len(d),-1)
        loo=fit(f[other],d[other])
        err=float(score(d-np.einsum('ndk,nk->nd',f,loo),goal))
        limit=min(.7*baseline,baseline-2.5,old.get('estimated',float('inf')))
        w=fit(f,d)
        if err<limit and np.isfinite(w).all() and np.linalg.norm(w)<2.5:
            self.readout=w
            self.weights=self.ref=None

    @torch.no_grad()
    def complete(self,y,valid=True):
        if self.pending is None:
            raise RuntimeError('No pending block')
        x,a,_,_=self.pending
        actions=(a.view(5,2)*self.std+self.mu).double().numpy()
        detail=super().complete(y,valid)
        self.age+=1
        event=dict(version=self.version,links=self.model.links,changed=self.graph!=self.initial[0],
                   probes=0,decision='wait')
        detail['evolution']=event
        if not detail['valid']:
            self.graph,self.model.links=self.initial
            self.hidden=self.backup=self.pool=self.forecasts=None
            self.cmd,self.targets,self.costs,self.scores=[],[],[],[]
            self.version+=1
            event['decision']='reset'
            return detail
        self.cmd.append(actions)
        self.targets.append(np.subtract(detail['measured'],detail['expected']))
        self.costs.append(detail['costs'])
        progress=float(((x[2:]-self.goal[2:]).norm()-(y[2:]-self.goal[2:]).norm())*256)
        event['progress']=progress
        if self.forecasts is not None:
            errors=loss(self.forecasts,y,self.goal,self.mode)
            self.scores.append(errors)
            event.update(probes=len(errors),errors=errors.tolist())
            if self.backup is not None or len(self.scores)==2:
                v=np.mean(self.scores,axis=0)+np.array(list(map(complexity,self.pool)))
                result=decide(v,progress if self.mode!='local' else 0.,self.backup is not None)
                event['scores']=v.tolist()
                if self.backup is not None:
                    event['decision']=result
                    if result=='rollback':
                        self.install(self.backup,y,detail)
                    self.backup=None
                elif result:
                    self.backup=self.pair
                    self.install(self.pool[result],y,detail)
                    event.update(decision='switch',index=result,edit=self.edits[result])
                else:
                    event['decision']='reject'
                self.pool=None
                self.scores=[]
        if self.pool is None and self.age<10:
            if self.backup is not None:
                self.pool=[self.pair,self.backup]
            elif self.age<=8:
                self.pool,self.edits=spawn(self.pair,self.costs[-3:],self.rng,self.mode)
                event['proposed']=self.pool[1:]
        event.update(next_version=self.version,next_links=self.model.links,
                     next_readout=None if self.readout is None else self.readout.tolist())
        if event['decision'] in ('switch','rollback'):
            event['graph']=self.graph
        return detail
