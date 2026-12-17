"""Goal-aware switching, local synthesis and a persistent finite memory."""
import copy
import numpy as np
import torch
from ..functions.scheduler import FunctionalLoop
from .library import design,search,valid,invert,score,active


class Archive:
    """Non-parametric consolidation. An item needs evidence from distinct successful trials."""
    def __init__(self,state=None,capacity=5):
        self.state=copy.deepcopy(state) if state is not None else dict(clock=0,next_id=0,items=[])
        self.capacity=capacity

    def recall(self,records,goal):
        for e in self.state['items']:
            if e['support']<2 or e['value']<1:
                continue
            w=np.array(e['weights'])
            err=np.stack([f@w-y for f,y,_ in records])
            yield float(score(err,goal)),w,e['id']

    def finish(self,success,evidence):
        # Only prospective reductions on commands issued AFTER fitting may count.
        self.state['clock']+=1
        now=self.state['clock']
        items=self.state['items']
        log=[]
        for e in items:
            e['value']*=.97
        if evidence:
            weights,improvement,ref=max(evidence,key=lambda v:v[1])
            if success and improvement>2 and valid(weights):
                match=min(items,key=lambda e:np.linalg.norm(weights-e['weights']),default=None)
                if match is not None and np.linalg.norm(weights-match['weights'])<.19:
                    blend=.75*np.array(match['weights'])+.25*weights
                    if valid(blend):
                        match['weights']=blend.tolist()
                    match['support']+=1
                    match['last']=now
                    match['value']=min(6.,match['value']+1)
                    log.append(['promote' if match['support']==2 else 'reinforce',match['id']])
                else:
                    i=self.state['next_id']
                    self.state['next_id']+=1
                    items.append(dict(id=i,weights=weights.tolist(),support=1,value=1.,last=now))
                    log.append(['new',i])
            elif not success:
                for e in items:
                    if e['id']==ref and improvement<0:
                        e['value']-=1
                        log.append(['penalty',ref])
        for e in items.copy():
            if now-e['last']>18 or e['value']<.2:
                items.remove(e)
                log.append(['expire',e['id']])
        while len(items)>self.capacity:
            loser=min(items,key=lambda e:(e['value'],e['last']))
            items.remove(loser)
            log.append(['evict',loser['id']])
        return log


class PlasticLoop(FunctionalLoop):
    def __init__(self,bundle,*,archive=None,dense=False):
        self.archive=archive
        self.dense=dense
        super().__init__(bundle,{},'base')
        self.linear=self.model.motor.weight.detach().numpy().astype('d')/np.tile(self.std.numpy(),5)

    def reset(self):
        super().reset()
        self.records=[]
        self.last_command=np.zeros(2)
        self.weights=None
        self.ref=None
        self.evidence=[]
        self.goal=None

    def plan(self,state,goal,random,rounds):
        self.goal=goal.clone()
        return super().plan(state,goal,random,rounds)

    @torch.no_grad()
    def issue(self,x,block,valid=True):
        if self.weights is None or not valid:
            return super().issue(x,block,valid)
        desired=(block*self.std+self.mu).numpy()
        corrected=torch.tensor(invert(desired,self.last_command,self.weights),dtype=block.dtype)
        adjusted=(corrected*self.gain-self.mu)/self.std
        actual=super().issue(x,adjusted,valid)
        before,issued,_,ok=self.pending
        self.pending=(before,issued,block.flatten().clone(),ok)
        return actual

    def choose(self,goal):
        self.weights,self.ref=None,None
        if not self.records:
            return {}
        base=np.stack([y-(self.gain-1)*x for _,y,x in self.records])
        baseline=float(score(base,goal))
        info=dict(scalar=baseline,count=len(base))
        if baseline<4.5:
            return info
        # Do not reuse anything before a live observation supports retrieval.
        best=min(.70*baseline,baseline-2.5)
        if self.archive is not None:
            for loss,w,ref in self.archive.recall(self.records,goal):
                if loss<best and loss<(4.5 if len(base)==1 else 7.):
                    self.weights,self.ref,best=w,ref,loss
        if len(base)>1:
            candidate=search(self.records,goal,self.dense)
            if candidate is not None:
                loss,w=candidate
                if loss<best:
                    self.weights,self.ref,best=w,None,loss
        if self.weights is not None:
            info.update(terms=active(self.weights),weights=self.weights.tolist(),ref=self.ref,estimated=best)
        return info

    @torch.no_grad()
    def complete(self,y,valid=True):
        if self.pending is None:
            raise RuntimeError('Expected a pending command')
        a=(self.pending[1].view(5,2)*self.std+self.mu).numpy().astype('d')
        f=design(self.linear,a,self.last_command)
        self.last_command=a[-1].copy()
        detail=super().complete(y,valid)
        detail['used']=active(self.weights) if self.weights is not None else []
        detail['recalled']=self.ref
        if not detail['valid']:
            self.records=[]
            self.weights,self.ref=None,None
            return detail
        x=np.array(detail['expected'])
        measured=np.array(detail['measured'])
        residual=measured-x
        if np.linalg.norm(x)>10 and np.linalg.norm(measured)<160:
            if self.weights is not None:
                before=np.linalg.norm(measured-x*detail['before'])
                after=np.linalg.norm(residual-f@self.weights)
                self.evidence.append((self.weights.copy(),float(before-after),self.ref))
                detail['benefit']=float(before-after)
            self.records=(self.records+[(f,residual,x)])[-6:]
        detail['choice']=self.choose((self.goal[:2]-y[:2]).numpy())
        return detail
