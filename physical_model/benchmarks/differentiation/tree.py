"""Binary specialization of independent dynamics units. No part identifiers or T dimensions."""
import copy
import torch
from torch import nn

from physical_model.model import BCC_NEIGHBORS
from ..central.routing import network
from ..central.specialists import frame, project, combine, outcome


def effective_inputs(x, motor):
    basis = frame(x)
    p = project((x[:,:2]-x[:,2:4])*256,basis)/80
    u = project(motor,basis)/40
    q = p+u*.5
    return torch.cat((p,u,q,p.norm(dim=1,keepdim=True),q.norm(dim=1,keepdim=True)),1).clamp(-4,4)


def adjacent(origin,occupied):
    # One hop on the 3-D body-centred cubic lattice. Do not create overlapping cells.
    sites = [tuple(a+b for a,b in zip(origin,offset)) for offset in BCC_NEIGHBORS]
    free = [s for s in sites if s not in occupied]
    if not free:
        raise ValueError('No adjacent site')
    return max(free,key=lambda p:min(sum((a-b)**2 for a,b in zip(p,q)) for q in occupied if q!=origin)
               if len(occupied)>1 else 0)


class Tree(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.width = width
        self.motor = nn.Linear(10,2)
        self.leaves = nn.ModuleDict({'r':network(8,3,width)})
        self.gates = {}
        self.sites = {'r':(0,0,0)}
        self.uniform = False

    @torch.no_grad()
    def fit_motor(self, x, a, y):
        matrix = torch.cat((a,torch.ones_like(a[:,:1])),1).double()
        w = torch.linalg.lstsq(matrix,((y[:,:2]-x[:,:2])*256).double()).solution
        self.motor.weight.copy_(w[:-1].T)
        self.motor.bias.copy_(w[-1])

    def examples(self,x,a,y):
        return effective_inputs(x,self.motor(a).detach()), outcome(x,y,frame(x))

    def routing(self, features):
        weights = {'r':torch.ones_like(features[:,:1])}
        for parent,(axis,threshold,softness) in self.gates.items():
            p = ((features[:,axis:axis+1]-threshold)/softness).sigmoid()
            reach = weights[parent]
            weights[parent+'0'] = reach*(1-p)
            weights[parent+'1'] = reach*p
        return weights

    def predict(self, features):
        weights = self.routing(features)
        result = 0.
        for key,unit in self.leaves.items():
            weight = 1/len(self.leaves) if self.uniform else weights[key]
            result = result + weight*unit(features)
        return result

    def step(self,x,a):
        motor = self.motor(a)
        delta = self.predict(effective_inputs(x,motor))
        return combine(x,motor,frame(x),delta)

    def rollout(self,start,actions):
        x = start.expand(len(actions),-1)
        path = []
        for a in actions.unbind(1):
            x = self.step(x,a)
            path.append(x)
        return torch.stack(path,1)

    def split(self,parent,gate):
        branch = copy.deepcopy(self)
        unit = branch.leaves.pop(parent)
        branch.gates[parent] = gate
        for suffix in ('0','1'):
            key = parent+suffix
            branch.sites[key] = adjacent(branch.sites[parent],set(branch.sites.values()))
            branch.leaves[key] = copy.deepcopy(unit)
        return branch

    def siblings(self):
        return [p for p in self.gates if p+'0' in self.leaves and p+'1' in self.leaves]

    def collapse(self,parent,keep):
        if parent not in self.siblings() or keep not in ('0','1'):
            raise ValueError('Expected a terminal pair')
        result = copy.deepcopy(self)
        result.leaves[parent] = result.leaves[parent+keep]
        for suffix in ('0','1'):
            del result.leaves[parent+suffix]
            del result.sites[parent+suffix]
        del result.gates[parent]
        return result

    def snapshot(self):
        return dict(width=self.width,leaves=list(self.leaves),gates=self.gates.copy(),
                    sites=self.sites.copy(),weights=copy.deepcopy(self.state_dict()))

    @classmethod
    def restore(cls, obj):
        model = cls(obj['width'])
        model.leaves = nn.ModuleDict({k:network(8,3,model.width) for k in obj['leaves']})
        model.gates = obj['gates'].copy()
        model.sites = obj['sites'].copy()
        model.load_state_dict(obj['weights'])
        return model.eval()
