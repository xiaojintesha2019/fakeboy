"""Two independently updated outcome predictors operating before the first plan."""
import torch
from torch import nn

from ..central.specialists import contact_features, frame, project
from ..dual.controller import DualController


def cues(x, goal):
    """Observable geometric cues from RGB. No proposal, simulator or future action needed."""
    axes = frame(x)
    start = project((x[:,:2]-x[:,2:4])*256, axes)
    move = project((goal[:,:2]-x[:,:2])*256, axes)
    shift = project((goal[:,2:4]-x[:,2:4])*256, axes)
    direction = project(goal[:,4:],axes)
    turn = torch.atan2(-direction[:,0],direction[:,1]).abs()
    _, gaps = contact_features(start,move)
    block = shift.norm(dim=1)
    travel = move.norm(dim=1)
    mismatch = (move-shift).norm(dim=1)
    nearest = gaps.amin(2)
    unit = move/travel.clamp_min(1)[:,None]
    cross = (start[:,0]*unit[:,1]-start[:,1]*unit[:,0]).abs()
    # A direct pusher path through a nearly stationary T typically needs a detour.
    depth = (-nearest.amin(1)).relu()
    return torch.stack((travel/100,block/80,turn,mismatch/100,depth/30,
                        nearest[:,0]/60,cross/80,depth/(10+block),travel*turn/150,
                        (move*shift).sum(1)/(travel.clamp_min(1)*block.clamp_min(1)),
                        start[:,1].abs()/100, start[:,0].abs()/100),1).clamp(-4,4).double()


def penalty(success, steps):
    # Prioritize completion. Replanning incurs 25% of the cost of failure.
    return float(not success)+.25*float(steps>25)


class Outcome(nn.Module):
    """Regularized recursive least squares. Each controller owns its own evidence."""
    def __init__(self, dimension):
        super().__init__()
        self.register_buffer('precision',torch.eye(dimension,dtype=torch.float64))
        self.register_buffer('weights',torch.zeros(dimension,dtype=torch.float64))
        self.register_buffer('count',torch.zeros((),dtype=torch.int64))

    @torch.no_grad()
    def initialize(self, x, loss):
        reg = torch.eye(x.size(1),dtype=x.dtype)*60
        reg[0,0] = 1
        self.precision.copy_(reg+x.T@x)
        self.weights.copy_(torch.linalg.solve(self.precision, x.T@loss))
        self.count.fill_(len(x))

    def forward(self, x):
        return x@self.weights

    @torch.no_grad()
    def update(self, x, loss):
        self.precision.add_(torch.outer(x,x))
        innovation = loss-self(x)
        self.weights.add_(torch.linalg.solve(self.precision,x)*innovation)
        self.count.add_(1)


class Trust(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center', torch.zeros(12,dtype=torch.float64))
        self.register_buffer('scale', torch.ones(12,dtype=torch.float64))
        self.register_buffer('threshold',torch.zeros((),dtype=torch.float64))
        self.solo = Outcome(13)
        self.assisted = Outcome(13)

    def encode(self, features):
        z = ((features-self.center)/self.scale).clamp(-3,3)
        return torch.cat([torch.ones_like(z[:,:1]),z],dim=1)

    def initialize(self, features, losses, share=.6):
        self.center.copy_(features.mean(0))
        self.scale.copy_(features.std(0).clamp_min(.01))
        x = self.encode(features)
        self.solo.initialize(x,losses[:,0])
        self.assisted.initialize(x,losses[:,1])
        # Operating point fixed solely on historical experience.
        margins = self.solo(x)-self.assisted(x)
        self.threshold.copy_(torch.quantile(margins,1-share).clamp_min(0))

    def choose(self, features):
        x = self.encode(features)[0]
        solo, assisted = float(self.solo(x)),float(self.assisted(x))
        gain = solo-assisted
        return x,dict(solo=solo,assisted=assisted,gain=gain,threshold=float(self.threshold),
                      ask=bool(gain>self.threshold))

    def feedback(self, x, ask, success, steps):
        (self.assisted if ask else self.solo).update(x,penalty(success,steps))


class SelectiveController(DualController):
    """Commit to one configuration per episode, learn after its terminal observation."""
    def __init__(self,primary,advisor,memory):
        super().__init__(primary,advisor)
        self.memory = memory

    def reset_episode(self):
        super().reset_episode()
        self.choice = None
        self.finished = False

    def plan(self,start,goal,random,rounds):
        if self.finished:
            raise RuntimeError('Reset before starting the next episode')
        if self.choice is None:
            self.choice = self.memory.choose(cues(start[None],goal[None]))
            self.mode = 'dual' if self.choice[1]['ask'] else 'off'
        actions, log = super().plan(start,goal,random,rounds)
        log['trust'] = self.choice[1]
        return actions,log

    def finish_episode(self,success,steps):
        if self.choice is None or self.finished:
            raise RuntimeError('Feedback requires one pending decision')
        x, info = self.choice
        self.memory.feedback(x,info['ask'],success,steps)
        self.finished = True
