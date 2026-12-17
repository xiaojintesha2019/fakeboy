"""Goal decomposition, local error feedback, and bounded motor pre-compensation."""
import torch
from ..adaptive.reflex import Reflex,ContextAssembly
from ..benchmarks.central.specialists import frame,project
from ..benchmarks.dual.controller import Advisor
from .growth import spatial

# Neither the time separating recorded frames nor the actuator response is an input.
RECIPES = dict(base=(),line=('horizon',),stage=('horizon','pusher','object','orientation'),
               memory=('carry',),full=('horizon','pusher','object','orientation','carry'))


def call(units,name,x):
    cols,net = units[name]
    return net(x[:,cols])


def distance(x,g):
    return float(((x-g)*256).norm())


@torch.no_grad()
def subgoal(units,x,g):
    if 'horizon' not in units:
        return g,0.,False
    feature = spatial(x[None],g[None])
    probability = float(call(units,'horizon',feature).sigmoid().item())
    if probability<.60:
        return g,probability,False
    waypoint = (x+g)*.5
    axes = frame(x[None]).transpose(1,2)
    for i,name in enumerate(['pusher','object','orientation']):
        if name in units:
            bend = call(units,name,feature).clamp(-1.5,1.5)
            waypoint[2*i:2*i+2] += project(bend,axes)[0]*48/256
    waypoint[:4].clamp_(-.96,.96)
    direction = waypoint[4:].norm()
    if direction<.04:
        return g,probability,False
    waypoint[4:] *= .3/direction
    if distance(waypoint,g)>distance(x,g)*.95 or distance(x,waypoint)>distance(x,g)*.95:
        return g,probability,False
    return waypoint,probability,True


class FunctionalLoop(Reflex):
    """A short-lived scheduler. The parent model and expert heads remain frozen."""
    def __init__(self,bundle,bank,recipe,*,feedback=True):
        self.units = {k:bank[k] for k in RECIPES[recipe] if k in bank}
        self.feedback = feedback
        model = ContextAssembly.restore(bundle['versions'][-1])
        advisor = Advisor()
        advisor.load_state_dict(bundle['advisor'])
        super().__init__(model,advisor,bundle['stats'])

    def reset(self):
        super().reset()
        self.history_action = None
        self.pending_carry = None
        self.reliability = .7
        self.stage = None
        self.cycle = 0
        self.progress = 0.
        self.events = []

    @torch.no_grad()
    def plan(self,state,goal,random,rounds):
        if self.cycle==0:
            aim,likelihood,active = subgoal(self.units,state,goal)
            self.stage = aim if active else None
            self.progress = distance(state,aim)
            self.events.append(dict(event='goal',probability=likelihood,staged=active,
                                    aim=aim.tolist(),final=goal.tolist()))
        else:
            self.stage = None
            aim = goal
        self.cycle += 1
        return super().plan(state,aim,random,rounds)

    @torch.no_grad()
    def issue(self,x,block,valid=True):
        if self.pending is not None:
            raise RuntimeError('Await feedback before issuing a second command')
        self.pending_carry = None
        if 'carry' in self.units and self.history_action is not None and valid:
            context = torch.cat((self.history_action[-4:],block.flatten()))[None]
            carry = (8*call(self.units,'carry',context)[0]).clamp(-10,10)
            adjusted = block.flatten()-(self.reliability*carry)@self.controller.inverse
            self.pending_carry = carry
            block = adjusted.view_as(block)
        return super().issue(x,block,valid)

    @torch.no_grad()
    def complete(self,y,valid=True):
        if self.pending is None:
            raise RuntimeError('No pending command')
        _,command,_,_ = self.pending
        detail = super().complete(y,valid)
        if not detail['valid']:
            self.history_action = None
            self.pending_carry = None
            return detail
        # Use the actual sent command and the observable gain estimate, never the
        # injected response. Counterfactual errors refer to the same executed block.
        self.history_action = (((command.view(5,2)*self.std+self.mu)*self.gain-self.mu)/self.std).flatten()
        if self.pending_carry is not None:
            error = torch.tensor(detail['measured'])-self.model.motor(self.history_action)
            benefit = float(error.norm()-(error-self.pending_carry).norm())
            weight = self.reliability
            if self.feedback:
                self.reliability = max(.05,min(.95,.8*weight+.2*(.5+.5*max(-1.,min(1.,benefit/3)))))
            detail['carry'] = dict(before=weight,after=self.reliability,benefit=benefit,
                                    correction=self.pending_carry.tolist())
        self.pending_carry = None
        return detail

    @torch.no_grad()
    def revise(self,x,goal,tail,expected,report,generator):
        if self.stage is None or not report['valid']:
            return super().revise(x,goal,tail,expected,report,generator)
        remaining = distance(x,self.stage)
        # Release the temporary goal if it has been reached or is pulling us away.
        release = self.feedback and (remaining<18 or remaining>self.progress+14 or
                                     distance(x,goal)<remaining)
        self.progress = remaining
        if release:
            self.stage = None
        aim = goal if self.stage is None else self.stage
        new,log = super().revise(x,aim,tail,expected,report,generator)
        log.update(release=release,distance=remaining)
        return new,log
