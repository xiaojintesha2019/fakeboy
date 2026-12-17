"""Role-specific local physics in a moving frame estimated solely from RGB moments."""
import torch
from torch import nn
from torch.nn import functional as F

from .routing import CentralUnit, local_fit, network


def frame(x):
    # Columns are the T crossbar and stem directions. Unit length prevents angle drift.
    u, v = F.normalize(x[:, 4:], dim=-1).unbind(1)
    return torch.stack((v, u, -u, v), dim=-1).view(-1, 2, 2)


def project(v, axes):
    return torch.bmm(v[:, None], axes).squeeze(1)


def contact_features(relative, motion):
    # RGB centroid is about 41 units from the top. Approximate each bar by a box.
    # Signed gaps at the beginning, midpoint and end of the predicted free path.
    path = torch.stack((relative, relative + motion * .5, relative + motion), dim=1)
    x, y = path.unbind(2)
    def gap(dx, dy):
        return ((dx.relu().square()+dy.relu().square()).sqrt()
                + torch.maximum(dx, dy).clamp_max(0) - 15)
    cross = gap(x.abs()-60, (y+26).abs()-15)
    stem = gap(x.abs()-15, (y-34).abs()-45)
    gaps = torch.stack((cross, stem), -1)
    return torch.cat((relative/80, motion/40, gaps.flatten(1)/32), -1).clamp(-4,4), gaps


def outcome(x, y, axes):
    motion = project((y[:, 2:4]-x[:, 2:4])*256, axes)
    direction = project(y[:, 4:], axes)
    angle = torch.atan2(-direction[:, 0], direction[:, 1])
    return torch.cat((motion/20, angle[:, None]*4), 1)


def combine(x, effector, axes, delta):
    local_translation = delta[:, :2]*20
    angle = delta[:, 2]*.25
    rotated = torch.stack((-angle.sin(), angle.cos()), 1)*.3
    update = project(local_translation, axes.transpose(1, 2))
    return torch.cat((x[:, :2]+effector/256, x[:, 2:4]+update/256,
                      project(rotated, axes.transpose(1, 2))), 1)


class SpecialistSystem(nn.Module):
    """Directed connections: pusher -> relative contact -> local units -> arbitration."""
    def __init__(self, mode='scheduled'):
        super().__init__()
        if mode not in ('scheduled', 'static', 'pooled', 'rule', 'context'):
            raise ValueError(mode)
        self.mode = mode
        self.motor = nn.Linear(10, 2)
        self.units = nn.ModuleDict({name: network(10, 3, 64)
                                    for name in ('idle','crossbar','stem')})
        self.central = CentralUnit(10+9, 3)
        self.pooled = network(10, 3, 128)
        self.register_buffer('constant', torch.ones(1, 1, 3)/3)

    def messages(self, x, a):
        axes = frame(x)
        motor = self.motor(a).detach()
        relative = project((x[:, :2]-x[:, 2:4])*256, axes)
        features, gaps = contact_features(relative, project(motor, axes))
        return axes, motor, features, gaps

    def propose(self, features):
        return torch.stack([unit(features).detach() for unit in self.units.values()], 1)

    def fit_context_only(self, x, a, y, seed, device):
        axes, _, features, gaps = self.messages(x,a)
        target = outcome(x,y,axes)
        labels = gaps.amin(1).argmin(1)+1
        labels[target.norm(dim=1)<.17] = 0
        proposals = self.propose(features)
        context = torch.cat((features, torch.zeros_like(proposals.flatten(1))),1)
        self.central.learn(context,proposals.unsqueeze(2),target.unsqueeze(1),
                           seed+3,device,F.one_hot(labels,3).float().unsqueeze(1),900)

    def learn(self, x, a, y, seed, device):
        # Independent linear motor fit. No state labels from the simulator.
        aug = torch.cat((a, torch.ones_like(a[:, :1])), 1)
        coef = torch.linalg.lstsq(aug, (y[:, :2]-x[:, :2])*256).solution
        with torch.no_grad():
            self.motor.weight.copy_(coef[:-1].T)
            self.motor.bias.copy_(coef[-1])
        axes, motor, inputs, gaps = self.messages(x,a)
        target = outcome(x, y, axes)
        # Local credit uses realized visual motion during training only.
        labels = gaps.amin(1).argmin(1)+1
        labels[target.norm(dim=1)<.17] = 0
        def robust(pred, truth):
            return ((pred-truth).square()+.01).sqrt().mean()
        for k, unit in enumerate(self.units.values()):
            selected = labels == k
            local_fit(unit, (inputs[selected], target[selected]), robust, 800, seed+k, device)
        proposals = self.propose(inputs)
        context = torch.cat((inputs, proposals.flatten(1)), 1)
        guidance = F.one_hot(labels, 3).float().unsqueeze(1)
        self.central.learn(context, proposals.unsqueeze(2), target.unsqueeze(1),
                           seed+3, device, guidance, 900)
        # One full-data predictor, same contact inputs without conditional experts.
        local_fit(self.pooled, (inputs, target), robust, 1200, seed+4, device)
        return dict(counts=labels.bincount(minlength=3).tolist(),
                    motor_rmse=float((motor-(y[:, :2]-x[:, :2])*256).square().mean().sqrt()))

    @torch.no_grad()
    def calibrate(self, x, a, y):
        # Strong static control. Minimize held-out squared error on the probability simplex.
        axes, _, features, _ = self.messages(x, a)
        target = outcome(x, y, axes).reshape(-1)
        preds = self.propose(features).transpose(1, 2).reshape(-1, 3)
        candidates = torch.tensor([[i, j, 100-i-j] for i in range(101)
                                    for j in range(101-i)], dtype=x.dtype)/100
        loss = ((candidates @ (preds.T@preds))*candidates).sum(1)-2*candidates@(preds.T@target)
        self.constant.copy_(candidates[loss.argmin()])

    def step(self, x, a):
        axes, motor, features, gaps = self.messages(x, a)
        if self.mode == 'pooled':
            return combine(x, motor, axes, self.pooled(features)), None
        proposals = self.propose(features)
        if self.mode in ('scheduled','context'):
            output = proposals.flatten(1)
            if self.mode == 'context':
                output = torch.zeros_like(output)
            context = torch.cat((features, output), 1)
            weights = self.central(context)
        elif self.mode == 'static':
            weights = self.constant.expand(len(x), -1, -1)
        else:
            # Hand-coded proximity only. No learned central weights.
            gap = gaps.amin(1)
            weights = torch.cat((gap.new_zeros(len(x),1), -gap/3), 1).softmax(1)[:,None]
        delta = self.central.blend(weights, proposals.unsqueeze(2)).squeeze(1)
        return combine(x, motor, axes, delta), weights

    def rollout(self, start, actions):
        state = start.expand(len(actions), -1)
        path = []
        for action in actions.unbind(1):
            state, _ = self.step(state, action)
            path.append(state)
        return torch.stack(path, 1)

    def cost(self, start, goal, actions):
        return (self.rollout(start, actions)[:, -1] - goal).square().sum(-1)
