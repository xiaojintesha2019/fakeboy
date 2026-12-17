"""Local credit assignment. The arbiter only updates its own parameters."""
import torch
from torch import nn

from physical_model.model import DirectMLAdamW


def network(inputs, outputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width),
                         nn.SiLU(), nn.Linear(width, outputs))


def local_fit(unit, inputs, loss_fn, steps, seed, device, batch=256):
    """All inputs including predictions of adjacent units are fixed messages."""
    directml = torch.device(device).type == 'privateuseone'
    unit.to(device)
    optimizer = (DirectMLAdamW if directml else torch.optim.AdamW)(
        unit.parameters(), lr=.003, foreach=False)
    rng = torch.Generator().manual_seed(seed)
    for step in range(steps):
        if step == steps * 4 // 5:
            optimizer.param_groups[0]['lr'] = .0007
        idx = torch.randint(len(inputs[0]), (batch,), generator=rng)
        x, *args = (item.detach()[idx].to(device) for item in inputs)
        optimizer.zero_grad(set_to_none=True)
        loss_fn(unit(x), *args).backward()
        optimizer.step()
    unit.cpu().eval()
    if not all(torch.isfinite(p).all() for p in unit.parameters()):
        raise FloatingPointError('Non-finite local model')


class CentralUnit(nn.Module):
    """One simplex of activation weights per output group, no direct state decoder."""
    def __init__(self, inputs, count, groups=1):
        super().__init__()
        self.count = count
        self.groups = groups
        self.router = network(inputs, count * groups, 48)

    def forward(self, context):
        logits = self.router(context.detach()).reshape(-1, self.groups, self.count)
        return logits.softmax(-1)

    @staticmethod
    def blend(weights, proposals):
        # B x G x E, B x E x G x D -> B x G x D
        return (weights.unsqueeze(-1) * proposals.detach().transpose(1, 2)).sum(2)

    def learn(self, context, proposals, target, seed, device, guidance=None, steps=600):
        def objective(weights, messages, goal, labels):
            delta = self.blend(weights, messages) - goal
            cost = (delta.square() + .01).sqrt().mean()
            return cost + .12 * (weights - labels).square().sum(-1).mean()
        if guidance is None:
            guidance = context.new_full((len(context), self.groups, self.count), 1/self.count)
        local_fit(self, (context, proposals, target, guidance), objective, steps, seed, device)


class Reweighted(nn.Module):
    """Keep the four original GRUs, including their messages and parameters, unchanged."""
    def __init__(self, original):
        super().__init__()
        self.original = original.requires_grad_(False)
        self.central = CentralUnit(6 + 10 + 4 + 24, 4, groups=3)

    def messages(self, state, action):
        net = self.original.net
        x = self.original.project(state)
        memory = net(x, action * 0, x)[1]
        _, _, parts, variances = net(x, action, x, memory)
        pred = torch.stack(list(parts.values()), dim=1) * self.original.scale
        deviation = pred - pred.mean(1, keepdim=True)
        context = torch.cat((x, action, torch.stack(list(variances.values()), 1)/5,
                             deviation.flatten(1)*100), dim=1)
        return context, pred.reshape(-1, 4, 3, 2)

    def learn(self, x, a, y, seed, device):
        context, proposals = self.messages(x, a)
        self.central.learn(context, proposals*100, y.reshape(-1, 3, 2)*100, seed, device)

    def step(self, state, action):
        context, proposals = self.messages(state, action)
        weights = self.central(context)
        return self.central.blend(weights, proposals).flatten(1), weights

    def rollout(self, start, actions):
        state = start.expand(len(actions), -1)
        path = []
        for action in actions.unbind(1):
            state, _ = self.step(state, action)
            path.append(state)
        return torch.stack(path, 1)

    def cost(self, start, goal, actions):
        return (self.rollout(start, actions)[:, -1] - goal).square().sum(-1)
