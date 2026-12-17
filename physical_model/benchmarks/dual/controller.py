"""Asymmetric paired control. Only the forward model evaluates and selects plans."""
import torch
from torch import nn

from ..central.routing import local_fit, network
from ..central.specialists import frame, project


class Advisor(nn.Module):
    """Inverse model predicts the four intermediate pusher waypoints in object coordinates."""
    def __init__(self):
        super().__init__()
        self.path = network(8, 8, 96)
        self.register_buffer('time', torch.arange(1,6,dtype=torch.float32).view(1,5,1)/5)

    @staticmethod
    def features(x, goal):
        basis = frame(x)
        features = torch.cat([project(v, basis) for v in (
            x[:,:2]-x[:,2:4], goal[:,:2]-x[:,:2], goal[:,2:4]-x[:,2:4], goal[:,4:])], 1)
        return features*2, basis

    def forward(self, x, goal):
        features, basis = self.features(x,goal)
        bends = self.path(features).reshape(-1,4,2)
        offsets = torch.bmm(bends, basis.transpose(1,2))*48
        straight = self.time * (goal[:,:2]-x[:,:2])[:,None]*256
        return torch.cat((straight[:,:4]+offsets,straight[:,4:]),1)

    def fit(self, clips, seed, device):
        samples = torch.cat([clips[:,i:i+6] for i in range(6)])
        x, goal = samples[:,0], samples[:,-1]
        features, basis = self.features(x,goal)
        line = self.time[:,:4]*(goal[:,:2]-x[:,:2])[:,None]
        truth = torch.bmm(samples[:,1:5,:2]-x[:,None,:2]-line,basis).flatten(1)*256/48
        def error(pred, target):
            return ((pred-target).square()+.04).sqrt().mean()
        local_fit(self.path,(features,truth),error,1200,seed,device)

    def propose(self, x, goal, inverse, bias, previous_error, linear=False):
        if linear:
            points = self.time[0]*(goal[:2]-x[:2])*256
        else:
            points = self(x[None],goal[None])[0]
        # Bounded compensation for the observed error in the previous motor forecast.
        points = points - self.time[0]*previous_error[:2].clamp(-12,12)*.5
        steps = torch.diff(points,dim=0,prepend=torch.zeros_like(points[:1]))
        return ((steps-bias)@inverse).clamp(-3,3)


class DualController(nn.Module):
    """Primary CEM can reject all advice. No mutable state is shared across candidates."""
    MODES = ('dual','open','nomemory','linear','off')

    def __init__(self, primary, advisor, mode='dual'):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(mode)
        self.mode = mode
        self.primary = primary.requires_grad_(False)
        self.advisor = advisor.requires_grad_(False)
        self.register_buffer('inverse',torch.linalg.pinv(primary.motor.weight.T))
        self.reset_episode()

    def reset_episode(self):
        self.forecast = None

    @torch.no_grad()
    def plan(self, start, goal, random, rounds):
        # The proposal unit can query primary motor messages, never the simulator.
        observed = self.forecast is not None and self.mode in ('dual','linear')
        residual = (start-self.forecast)*256 if observed else torch.zeros_like(start)
        risk = float((residual[2:].norm()/40).clamp(max=1))
        enabled = self.mode!='off'
        response = self.mode!='open'
        mean = start.new_zeros(5,10)
        scale = torch.ones_like(mean)
        advice = None
        if enabled:
            advice = self.advisor.propose(start,goal,self.inverse,self.primary.motor.bias,
                                          residual,self.mode=='linear')
            if not torch.isfinite(advice).all():
                enabled = False
        log = dict(observed=observed, residual=residual.tolist(), risk=risk,
                   enabled=enabled, rounds=[], advice=advice.tolist() if enabled else [])
        for k in range(rounds):
            noise = torch.randn((300,5,10), generator=random)
            candidates = noise * scale + mean
            candidates[0] = mean
            # Preserve at least 60% autonomous proposals, then let primary refine alone.
            n = 90+int(30*risk) if enabled and k<12 else 0
            if n:
                spread = (.48+.32*risk) * (1-.45*k/12)
                candidates[-n:] = advice + noise[-n:] * spread
                candidates[-1] = advice
            prediction = self.primary.rollout(start,candidates)[:,-1]
            cost = (prediction-goal).square().sum(1)
            if not torch.isfinite(cost).all():
                raise FloatingPointError('Non-finite primary forecast')
            indices = cost.topk(30,largest=False).indices
            elite = candidates[indices]
            mean,scale = elite.mean(0),elite.std(0)
            used = indices>=300-n
            count = int(used.sum())
            if n:
                log['rounds'].append(dict(offered=n, selected=count,
                    primary_min=float(cost[:-n].min()), advice_min=float(cost[-n:].min())))
                if response and count:
                    # Return primary-approved candidates to refine the auxiliary route.
                    advice = torch.lerp(advice, elite[used].mean(0), .5)
        # Estimate expected endpoint from already evaluated elites at no extra rollout cost.
        self.forecast = prediction[indices].mean(0).clone()
        log['forecast'] = self.forecast.tolist()
        log['start'] = start.tolist()
        return mean.reshape(25,2).numpy(),log
