"""Local GRU dynamics in frozen LeWM image space. No simulator state for learning or planning."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from physical_model.model import Batch, WorldModel
from physical_model.device_check import device_for
from .evaluate import OUT


def rng(seed):
    return torch.Generator().manual_seed(seed)


class VisualDynamics(nn.Module):
    def __init__(self, mean, basis, scale, net):
        super().__init__()
        self.register_buffer('mean', mean)
        self.register_buffer('basis', basis)
        self.register_buffer('scale', scale)
        self.net = net

    def project(self, emb):
        return (emb - self.mean) @ self.basis / self.scale

    @staticmethod
    def feedback(state):
        return state[..., :6]

    def rollout(self, z, actions):
        state = self.project(z).expand(len(actions), -1)
        path = self.net.rollout(state, actions, None, observe=self.feedback)
        return (path * self.scale) @ self.basis.T + self.mean

    def cost(self, start, goal, actions):
        final = self.rollout(start, actions)[:, -1]
        return (final - goal).square().sum(-1)

    def batch(self, z, a):
        state = self.project(z)
        x, y = state[:, :-1].flatten(0,1), state[:, 1:].flatten(0,1)
        return Batch(x, a.flatten(0,1), self.feedback(x), y)

    def save(self, path):
        torch.save(dict(mean=self.mean, basis=self.basis, scale=self.scale,
                        net=self.net.snapshot()), path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location='cpu', weights_only=True)
        return cls(data['mean'], data['basis'], data['scale'],
                   WorldModel.from_snapshot(data['net']))


def clusters(features, count, seed):
    centers = features[torch.randperm(len(features), generator=rng(seed))[:count]]
    for _ in range(25):
        ids = torch.cdist(features, centers).argmin(1)
        centers = torch.stack([features[ids == i].mean(0) for i in range(count)])
    return centers, ids


def error(net, batch):
    diff = net.predict(batch.state, batch.action, batch.feedback) - batch.next_state
    return diff.square().mean(1)


def adapt(visual, train, validation, seed, device):
    # Spatial pooling in the first six visual principal components, labels never enter the gate.
    centers, ids = clusters(train.feedback, 8, seed)
    residual = error(visual.net, train)
    priority = sorted(range(8), key=lambda i: -float(residual[ids==i].mean()))
    records = []
    for i in priority:
        local = train[ids == i]
        if len(local) < 128:
            continue
        current = visual.net
        eligible = [n for n in current.bases if current.info[n].energy >= 20]
        if not eligible:
            break
        parent = max(eligible, key=lambda n: current.info[n].energy)
        candidate = current.clone()
        radius = float((local.feedback - centers[i]).norm(dim=1).quantile(.95))
        name = candidate.add(parent, kind='parallel', prototype=centers[i].tolist(), radius=radius)
        candidate.info[parent].energy -= 20
        candidate.info[name].energy = 20 - .1 * 160
        candidate.train_on(device, local, 160, rng(seed + 50 + i), names=[name], batch_size=128)
        selected = candidate.routing(validation.feedback) == list(candidate.units).index(name)
        old, new = error(current, validation), error(candidate, validation)
        if selected.sum() < 16:
            continue
        gain = float(1 - (new[selected].mean()/old[selected].mean()).sqrt())
        approved = gain >= .15 and new.mean() <= old.mean()
        records.append(dict(group=i, train=len(local), validation=int(selected.sum()),
                            training_rmse=float(residual[ids==i].mean().sqrt()),
                            gain=gain, approved=bool(approved)))
        if approved:
            visual.net = candidate
    visual.net.events = records
    return records


def fit(root, task, backend, seed, out):
    torch.manual_seed(seed)
    device, name = device_for(backend)
    features = torch.load(root / f'{task}-features.pt', weights_only=True)
    z, a = features['emb'], features['action']
    assert len(z) == len(features['episode'].unique()) == 700
    mean = z[:500].mean((0,1))
    flat = z[:500].flatten(0,1) - mean
    eig, eigvec = torch.linalg.eigh(flat.T @ flat / len(flat))
    basis = eigvec[:, -32:].flip(1).contiguous()
    scale = eig[-32:].flip(0).sqrt().clamp_min(.01)
    visual = VisualDynamics(mean, basis, scale, WorldModel(32, 10, 6, base_count=4, width=64))
    train = visual.batch(z[:500], a[:500])
    valid = visual.batch(z[500:600], a[500:600])
    test = visual.batch(z[600:], a[600:])
    visual.net.train_on(device, train, 800, rng(seed), batch_size=128)
    fixed = VisualDynamics(mean, basis, scale, visual.net.clone())
    records = adapt(visual, train, valid, seed, device)
    fixed.net.train_on(device, train, 320, rng(seed+500), batch_size=128)
    out.mkdir(parents=True, exist_ok=True)
    metrics = dict(device=name, task=task, seed=seed, episodes=features['episode'].tolist(),
                   rows=features['row'].tolist(), retained_variance=float(eig[-32:].sum()/eig.sum()),
                   candidates=records)
    for key, obj in [('fixed', fixed), ('growth', visual)]:
        obj.save(out / f'{task}-{key}.pt')
        metrics[key] = dict(units=len(obj.net.units), parameters=sum(p.numel() for p in obj.parameters()),
                            held_out_rmse=obj.net.error(test))
        print(task, key, metrics[key], flush=True)
    print('Candidate gains', [round(r['gain'],3) for r in records])
    (out/f'{task}-training.json').write_text(json.dumps(metrics,indent=2), encoding='utf8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('task', choices=['tworoom','pusht'])
    p.add_argument('--backend', choices=['directml','cpu','xpu'], default='directml')
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--out', type=Path, default=OUT)
    args = p.parse_args()
    torch.set_num_threads(1)
    fit(args.root, args.task, args.backend, args.seed, args.out)
