from __future__ import annotations

import copy
import itertools
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


Coordinate = tuple[int, int, int]
BCC_NEIGHBORS = tuple(itertools.product((-1, 1), repeat=3)) + (
    (2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2),
)


@dataclass(frozen=True)
class Batch:
    state: torch.Tensor
    action: torch.Tensor
    feedback: torch.Tensor
    next_state: torch.Tensor

    def __getitem__(self, index):
        return Batch(self.state[index], self.action[index], self.feedback[index],
                     self.next_state[index])

    def to(self, device):
        return Batch(self.state.to(device), self.action.to(device),
                     self.feedback.to(device), self.next_state.to(device))

    def __len__(self):
        return len(self.state)

    @classmethod
    def join(cls, *batches):
        return cls(*(torch.cat([getattr(batch, key) for batch in batches])
                     for key in ('state', 'action', 'feedback', 'next_state')))


@dataclass
class UnitInfo:
    position: Coordinate
    parent: str | None = None
    kind: str = 'base'
    energy: float = 50.
    depth: int = 0
    prototype: list[float] | None = None
    radius: float = 0.


class Unit(nn.Module):
    def __init__(self, state_dim, action_dim, feedback_dim, width):
        super().__init__()
        self.encoder = nn.Linear(state_dim + action_dim + feedback_dim, width)
        self.transition = nn.GRUCell(width, width)
        self.decoder = nn.Linear(width, state_dim)
        self.uncertainty = nn.Linear(width, 1)

    def forward(self, state, action, feedback, message):
        features = torch.tanh(self.encoder(torch.cat((state, action, feedback), dim=-1)))
        if features.device.type == 'privateuseone':
            # DirectML has matrix and elementwise kernels but lacks fused GRUCell.
            gru = self.transition
            ir, iz, inn = F.linear(features, gru.weight_ih, gru.bias_ih).chunk(3, dim=-1)
            hr, hz, hn = F.linear(message, gru.weight_hh, gru.bias_hh).chunk(3, dim=-1)
            reset, update = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
            candidate = torch.tanh(inn + reset * hn)
            hidden = candidate + update * (message - candidate)
        else:
            hidden = self.transition(features, message)
        return self.decoder(hidden), hidden, self.uncertainty(hidden).squeeze(-1).clamp(-9., 4.)


class DirectMLAdamW(torch.optim.AdamW):
    """FP32 AdamW using DirectML primitives, with the standard optimizer state layout."""
    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, (b1, b2) = group['lr'], group['betas']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state.update(step=torch.tensor(0.), exp_avg=torch.zeros_like(p),
                                 exp_avg_sq=torch.zeros_like(p))
                state['step'] += 1
                step = state['step'].item()
                mean, square = state['exp_avg'], state['exp_avg_sq']
                mean.mul_(b1).add_(p.grad * (1 - b1))
                square.mul_(b2).add_(p.grad.square() * (1 - b2))
                denominator = (square / (1 - b2 ** step)).sqrt() + group['eps']
                p.mul_(1 - lr * group['weight_decay'])
                p.sub_((lr / (1 - b1 ** step)) * mean / denominator)


class WorldModel(nn.Module):
    def __init__(self, state_dim, action_dim, feedback_dim, *, width=32, base_count=4,
                 capacity=64, device='cpu', local=True):
        super().__init__()
        if not 1 <= base_count <= capacity:
            raise ValueError('Invalid base count or capacity')
        self.config = dict(state_dim=state_dim, action_dim=action_dim, feedback_dim=feedback_dim,
                           width=width, base_count=base_count, capacity=capacity, local=local)
        self.device = device
        self.units = nn.ModuleDict()
        self.info: dict[str, UnitInfo] = {}
        self.edges: dict[tuple[str, str], float] = {}
        self.optimizers = {}
        self.events = []
        self.serial = 0
        for _ in range(base_count):
            self.add()

    def _position(self, parent=None):
        origin = self.info[parent].position if parent is not None else (0, 0, 0)
        used = {info.position for info in self.info.values()}
        frontier = {origin}
        seen = set(frontier)
        while frontier:
            available = sorted(frontier - used, key=lambda p: (sum(a*a for a in p), p))
            if available:
                return available[0]
            frontier = {
                tuple(a+b for a, b in zip(point, direction))
                for point in frontier for direction in BCC_NEIGHBORS
            } - seen
            seen.update(frontier)
        raise RuntimeError('BCC search exhausted')

    def add(self, parent=None, *, kind='base', prototype=None, radius=0., name=None,
            info=None):
        if len(self.units) >= self.config['capacity']:
            raise RuntimeError('Unit capacity reached')
        if name is None:
            name = f'unit_{self.serial}'
            self.serial += 1
        if info is None:
            depth = 1 + self.info[parent].depth if kind == 'serial' else 0
            info = UnitInfo(self._position(parent), parent, kind, depth=depth,
                            prototype=prototype, radius=radius)
        dimensions = [self.config[key] for key in ('state_dim', 'action_dim', 'feedback_dim', 'width')]
        unit = Unit(*dimensions).to(self.device)
        if parent is not None and parent in self.units:
            unit.load_state_dict(self.units[parent].state_dict())
        self.units[name] = unit
        self.info[name] = info
        optimizer = DirectMLAdamW if torch.device(self.device).type == 'privateuseone' else torch.optim.AdamW
        self.optimizers[name] = optimizer(unit.parameters(), lr=.003, foreach=False)
        for other, peer in self.info.items():
            if other == name:
                continue
            direction = tuple(a-b for a, b in zip(info.position, peer.position))
            if direction in BCC_NEIGHBORS and info.kind == peer.kind == 'base':
                self.edges[name, other] = self.edges[other, name] = .25
        if kind == 'serial' and parent is not None:
            self.edges[parent, name] = 1.
        return name

    @property
    def bases(self):
        return [name for name, info in self.info.items() if info.kind == 'base']

    def empty_hidden(self, state):
        return state.new_zeros(len(state), self.config['width'])

    def _message(self, name, previous, current, zero):
        incoming = [(source, weight) for (source, target), weight in self.edges.items()
                    if target == name and weight > 0]
        result = previous.get(name, zero)
        for source, weight in incoming:
            signal = previous.get(source, zero)
            if self.info[name].kind == 'serial' and source == self.info[name].parent:
                signal = current[source]
            result = result + weight * (signal.detach() if self.config['local'] else signal)
        return result / (1. + sum(weight for _, weight in incoming))

    def routing(self, feedback):
        best = feedback.new_full((len(feedback),), float('inf'))
        choice = feedback.new_full((len(feedback),), -1.)
        for index, info in enumerate(self.info.values()):
            if info.prototype is None:
                continue
            distance = (feedback - feedback.new_tensor(info.prototype)).square().sum(dim=-1)
            active = (distance < best) & (distance <= info.radius ** 2)
            best = torch.where(active, distance, best)
            choice = torch.where(active, choice.new_full(choice.shape, float(index)), choice)
        return choice

    def forward(self, state, action, feedback, previous=None):
        previous = {} if previous is None else previous
        zero = self.empty_hidden(state)
        hidden, predictions, variances = {}, {}, {}
        for name in sorted(self.units, key=lambda name: self.info[name].depth):
            message = self._message(name, previous, hidden, zero)
            delta, hidden[name], variances[name] = self.units[name](state, action, feedback, message)
            predictions[name] = state + delta
        predicted = torch.stack([predictions[name] for name in self.bases]).mean(dim=0)
        choice = self.routing(feedback)
        for index, (name, info) in enumerate(self.info.items()):
            if info.prototype is not None:
                predicted = torch.where((choice == index)[:, None], predictions[name], predicted)
        return predicted, hidden, predictions, variances

    def fit(self, data, steps, generator, names=None, batch_size=64):
        names = list(self.units) if names is None else list(names)
        if len(data) == 0:
            raise ValueError('Training requires observations')
        for _ in range(steps):
            index = torch.randint(len(data), (batch_size,), generator=generator)
            batch = data[index.to(data.state.device)].to(self.device)
            for optimizer in self.optimizers.values():
                optimizer.zero_grad(set_to_none=True)
            # A lateral expert has no incoming messages and can learn independently.
            if len(names) == 1 and not any(dst == names[0] for _, dst in self.edges):
                name = names[0]
                unit = self.units[name]
                x, a, f = batch.state, batch.action, batch.feedback
                _, memory, _ = unit(x, a * 0, f, self.empty_hidden(x))
                delta, _, variance = unit(x, a, f, memory)
                predictions, variances = {name: x + delta}, {name: variance}
            else:
                _, previous, _, _ = self(batch.state, batch.action * 0, batch.feedback)
                _, _, predictions, variances = self(batch.state, batch.action, batch.feedback, previous)
            if self.config['local']:
                for name in names:
                    residual = (predictions[name] - batch.next_state).square().mean(dim=-1)
                    calibration = F.smooth_l1_loss(variances[name], residual.detach().clamp_min(1e-4).log())
                    (residual.mean() + .0005 * calibration).backward()
            else:
                F.mse_loss(torch.stack([predictions[name] for name in names]).mean(0),
                           batch.next_state).backward()
            for name in names:
                nn.utils.clip_grad_norm_(self.units[name].parameters(), 1., foreach=False)
                self.optimizers[name].step()

    @torch.no_grad()
    def predict(self, state, action, feedback):
        _, previous, _, _ = self(state, action * 0, feedback)
        return self(state, action, feedback, previous)[0]

    @torch.no_grad()
    def sparse_predict(self, state, action, feedback):
        # Evaluate only the winning expert and its one-hop dependencies.
        choice = self.routing(feedback)
        result = torch.empty_like(state)
        names = list(self.units)
        for index in choice.unique().int().tolist():
            mask = choice == index
            x, a, f = state[mask], action[mask], feedback[mask]
            targets = self.bases if index < 0 else [names[index]]
            zero = self.empty_hidden(x)
            current = {}
            previous = {}
            chain = set(targets)
            for name in reversed(names):
                if name in chain and self.info[name].kind == 'serial':
                    chain.add(self.info[name].parent)
            dependencies = chain | {src for src, dst in self.edges if dst in chain}
            for name in names:
                if name in dependencies:
                    message = self._message(name, {}, previous, zero)
                    previous[name] = self.units[name](x, a * 0, f, message)[1]
            values = []
            for name in names:
                if name in chain:
                    message = self._message(name, previous, current, zero)
                    delta, current[name], _ = self.units[name](x, a, f, message)
                    if name in targets:
                        values.append(delta)
            result[mask] = x + torch.stack(values).mean(0)
        return result

    @torch.no_grad()
    def rollout(self, state, actions, feedback, low=None, high=None, observe=None):
        path = []
        for action in actions.unbind(dim=1):
            if observe is not None:
                feedback = observe(state)
            state = self.predict(state, action, feedback)
            if low is not None:
                state = state.clamp(low, high)
            path.append(state)
        return torch.stack(path, dim=1)

    @torch.no_grad()
    def error(self, data):
        data = data.to(self.device)
        error = self.predict(data.state, data.action, data.feedback) - data.next_state
        return error.square().mean().sqrt().item()

    def clone(self):
        return self.from_snapshot(self.snapshot(), self.device)

    def train_on(self, device, data, steps, generator, **options):
        if torch.device(device) == torch.device(self.device):
            self.fit(data, steps, generator, **options)
            return
        worker = self.from_snapshot(self.snapshot(), device)
        worker.fit(data, steps, generator, **options)
        updated = worker.snapshot()
        self.load_state_dict(updated['weights'])
        for name, state in updated['optimizers'].items():
            self.optimizers[name].load_state_dict(state)

    def snapshot(self):
        def cpu_copy(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().clone()
            if isinstance(value, dict):
                return {key: cpu_copy(item) for key, item in value.items()}
            if isinstance(value, list):
                return [cpu_copy(item) for item in value]
            return copy.deepcopy(value)

        return dict(config=self.config.copy(), serial=self.serial, events=copy.deepcopy(self.events),
                    info={name: asdict(info) for name, info in self.info.items()}, edges=self.edges.copy(),
                    weights=cpu_copy(self.state_dict()),
                    optimizers={name: cpu_copy(opt.state_dict()) for name, opt in self.optimizers.items()})

    @classmethod
    def from_snapshot(cls, snapshot, device='cpu'):
        config = snapshot['config'].copy()
        count = config.pop('base_count')
        with torch.random.fork_rng(devices=[]):
            model = cls(**config, base_count=1, device=device)
            model.units.clear()
            model.info.clear()
            model.optimizers.clear()
            for name, data in snapshot['info'].items():
                model.add(name=name, info=UnitInfo(**data))
        model.config['base_count'] = count
        model.edges = snapshot['edges'].copy()
        model.events = copy.deepcopy(snapshot['events'])
        model.serial = snapshot['serial']
        model.load_state_dict(snapshot['weights'])
        for name, state in snapshot['optimizers'].items():
            model.optimizers[name].load_state_dict(state)
        return model

    def save(self, filename: Path):
        temporary = filename.with_suffix('.tmp')
        torch.save(self.snapshot(), temporary)
        temporary.replace(filename)
