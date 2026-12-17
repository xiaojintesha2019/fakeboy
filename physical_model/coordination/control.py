"""Drive, scheduling and return links. No environment handle or hidden gain."""
import torch
from ..benchmarks.dual.controller import DualController


class DriveLoop:
    def __init__(self,assembly,advisor,stats,*,calibrate=True,credit=True):
        self.controller = DualController(assembly,advisor).eval()
        self.model = assembly
        self.mu,self.std = stats
        self.calibrate,self.credit = calibrate,credit
        self.reset()

    def reset(self):
        self.model.credit.zero_()
        self.controller.reset_episode()
        self.pending = None
        self.history = []
        self.gain = 1.

    @torch.no_grad()
    def plan(self,state,goal,random,rounds):
        if self.pending is not None:
            raise RuntimeError('Previous motor command has not completed')
        plan,_ = self.controller.plan(state,goal,random,rounds)
        return torch.from_numpy(plan).view(5,5,2)

    def issue(self,x,block,valid=True):
        if self.pending is not None:
            raise RuntimeError('A feedback observation is still pending')
        if block.shape!=(5,2) or not torch.isfinite(block).all():
            raise ValueError('Expected five finite 2-D actions')
        # Plan in nominal actuator coordinates, then apply the local inverse.
        command = ((block*self.std+self.mu)/self.gain).clamp(-1,1)
        actual = ((command-self.mu)/self.std).flatten()
        self.pending = (x.clone(),actual,block.flatten().clone(),valid)
        return command

    @torch.no_grad()
    def complete(self,y,valid=True):
        if self.pending is None:
            raise RuntimeError('Cannot assign feedback without an issued command')
        x,issued,desired,start_valid = self.pending
        self.pending = None
        before = self.gain
        if not (valid and start_valid and torch.isfinite(y).all()):
            return dict(valid=False,before=before,gain=before)
        # The unit sees exactly the physical command it sent, including clipping.
        expected = self.model.motor(issued)
        measured = (y[:2]-x[:2])*256
        scale = float(expected.norm())
        if scale>10 and 2<float(measured.norm())<160:
            ratio = float(measured@expected/(expected@expected))
            cosine = float(measured@expected/(measured.norm()*scale))
            if cosine>.85 and .25<ratio<1.9:
                self.history = (self.history+[ratio])[-5:]
        if self.calibrate and len(self.history)>=2:
            estimate = float(torch.tensor(self.history).quantile(.5).clamp(.45,1.65))
            if abs(estimate-self.gain)>.13:
                self.gain = 1. if abs(estimate-1)<.13 else estimate
        edges = self.model.observe(x,desired,y,self.credit)
        return dict(valid=True,before=before,gain=self.gain,expected=expected.tolist(),
                    measured=measured.tolist(),**edges)
