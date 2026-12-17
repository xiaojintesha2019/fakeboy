"""A learned internal graph competes with the prior response library."""
import numpy as np
import torch
from ..plasticity.control import PlasticLoop,Archive
from ..plasticity.library import score
from ..functions.scheduler import FunctionalLoop
from .graph import compute,fit,inverse,unpack


class GraphLoop(PlasticLoop):
    def __init__(self,bundle,bank,graph):
        self.graph=unpack(graph)
        super().__init__(bundle,archive=Archive(bank))

    def reset(self):
        super().reset()
        self.hidden=None
        self.local=[]
        self.readout=None

    @torch.no_grad()
    def issue(self,x,block,valid=True):
        if self.readout is None or not valid:
            return super().issue(x,block,valid)
        desired=(block*self.std+self.mu).double().numpy()
        cmd=torch.from_numpy(inverse(self.graph,self.readout,desired,self.hidden)).float()
        sent=FunctionalLoop.issue(self,x,(cmd*self.gain-self.mu)/self.std,valid)
        state,issued,_,ok=self.pending
        self.pending=(state,issued,block.flatten().clone(),ok)
        return sent

    @torch.no_grad()
    def complete(self,y,valid=True):
        if self.pending is None:
            raise RuntimeError('No issued block')
        actions=(self.pending[1].view(5,2)*self.std+self.mu).double().numpy()
        values,state=compute(self.graph,actions,self.hidden)
        used=self.readout
        info=super().complete(y,valid)
        self.hidden=state
        self.readout=None
        info['graph_used']=used is not None
        if not info['valid']:
            self.local=[]
            return info
        x=np.array(info['expected'])
        diff=np.array(info['measured'])-x
        features=self.linear@values.reshape(10,-1)
        if used is not None:
            info['graph_error']=float(np.linalg.norm(diff-features@used))
            # Credit belongs to this graph, not to the inactive archive candidate.
            info['used']=[]
            info['recalled']=None
        self.local.append((features,diff,x))
        if len(self.local)<2:
            return info
        f,d,xs=map(np.stack,zip(*self.local))
        goal=(self.goal[:2]-y[:2]).numpy()
        baseline=float(score(d-(self.gain-1)*xs,goal))
        if baseline<4.5:
            return info
        idx=~np.eye(len(d),dtype=bool)
        other=np.where(idx)[1].reshape(len(d),-1)
        loo=fit(f[other],d[other])
        error=float(score(d-np.einsum('ndk,nk->nd',f,loo),goal))
        threshold=min(baseline*.7,baseline-2.5,info['choice'].get('estimated',float('inf')))
        w=fit(f,d)
        info['comparison']=dict(error=error,threshold=threshold)
        if error<threshold and np.isfinite(w).all() and np.linalg.norm(w)<2.5:
            self.readout=w
            self.weights=None
            self.ref=None
            info['comparison']['accepted']=w.tolist()
        return info
