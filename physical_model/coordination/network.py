"""A motor-aware scheduler with separate translation and rotation links."""
import torch
from torch import nn
from ..benchmarks.central.routing import network, local_fit
from ..benchmarks.central.specialists import frame, project, combine, outcome
from ..benchmarks.differentiation.tree import effective_inputs, Tree


def errors(estimate, truth):
    """Two losses per unit, in the local dimensionless output coordinates."""
    diff = (estimate-truth[:,None]).abs()
    return torch.stack((diff[:,:,:2].mean(-1),diff[:,:,2]),1)


def mix(weights, proposals):
    translation = (weights[:,0,:,None]*proposals[:,:,:2]).sum(1)
    rotation = (weights[:,1]*proposals[:,:,2]).sum(1,keepdim=True)
    return torch.cat([translation,rotation],1)


class Assembly(nn.Module):
    """One graph per task. Only observe() can change the short-term routing bias."""
    def __init__(self, tree, linked=True):
        super().__init__()
        self.tree = tree.requires_grad_(False)
        self.count = len(tree.leaves)
        self.linked = linked and self.count>1
        self.router = network(10+3*self.count,2*self.count,48)
        self.register_buffer('credit',torch.zeros(2,self.count),persistent=False)

    @property
    def motor(self):
        return self.tree.motor

    def messages(self,x,a):
        drive = self.motor(a).detach()
        feat = effective_inputs(x,drive)
        route = self.tree.routing(feat)
        prior = torch.cat([route[k] for k in self.tree.leaves],1)
        proposals = torch.stack([m(feat) for m in self.tree.leaves.values()],1).detach()
        # Contribution from the first two commands. Equal endpoint displacements
        # need not have the same timing inside a five-step block.
        early = a[:,:4] @ self.motor.weight[:,:4].T
        context = torch.cat((feat,project(early,frame(x))/40,proposals.flatten(1)),1)
        return drive,context.detach(),prior.detach(),proposals

    def weights(self,context,prior,adjust=None):
        if not self.linked:
            return prior[:,None].expand(-1,2,-1)
        logits = self.router(context).reshape(-1,2,self.count)
        return self.normalize(logits,prior,self.credit if adjust is None else adjust)

    @staticmethod
    def normalize(logits,prior,adjust):
        # A small floor lets complementary leaves outside a saturated split contribute.
        return ((prior[:,None]+.03).log()+2*logits.tanh()+adjust).softmax(-1)

    def fit_links(self,x,a,y,seed,device,steps):
        if not self.linked:
            return
        _,ctx,prior,proposals = self.messages(x,a)
        truth = outcome(x,y,frame(x)).detach()
        def loss(logits,pred,base,target):
            w = self.normalize(logits.reshape(-1,2,self.count),base,0.)
            delta = mix(w,pred)-target
            return (delta.square()+.01).sqrt().mean()+.003*(w-base[:,None]).square().mean()
        local_fit(self.router,(ctx,proposals,prior,truth),loss,steps,seed,device)

    def predict_block(self,x,a):
        drive,ctx,prior,pred = self.messages(x,a)
        w = self.weights(ctx,prior)
        return drive,pred,w,mix(w,pred)

    def step(self,x,a):
        if not self.linked:
            return self.tree.step(x,a)
        drive,_,_,motion = self.predict_block(x,a)
        return combine(x,drive,frame(x),motion)

    def rollout(self,start,actions):
        state = start.expand(len(actions),-1)
        path = []
        for action in actions.unbind(1):
            state = self.step(state,action)
            path.append(state)
        return torch.stack(path,1)

    @torch.no_grad()
    def observe(self,x,a,y,update):
        # Completed execution only. Use the *measured* displacement to isolate
        # actuator error from disagreement about the object's motion.
        measured = (y[:2]-x[:2])*256
        real = effective_inputs(x[None],measured[None])
        pred = torch.stack([m(real) for m in self.tree.leaves.values()],1)
        truth = outcome(x[None],y[None],frame(x[None]))
        costs = errors(pred,truth)[0].clamp_max(2)
        _,ctx,prior,_ = self.messages(x[None],a[None])
        before = self.weights(ctx,prior)[0].clone()
        if update and self.linked:
            advantage = costs.mean(1,keepdim=True)-costs
            self.credit.mul_(.75).add_(advantage,alpha=.8).clamp_(-.8,.8)
        return dict(costs=costs.tolist(),credit=self.credit.tolist(),
                    weights=before.tolist(),after=self.weights(ctx,prior)[0].tolist())

    def snapshot(self):
        return dict(tree=self.tree.snapshot(),router=self.router.state_dict(),linked=self.linked)

    @classmethod
    def restore(cls,record):
        obj = cls(Tree.restore(record['tree']),record['linked'])
        obj.router.load_state_dict(record['router'])
        return obj.eval()
