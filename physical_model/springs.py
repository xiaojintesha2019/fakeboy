"""Recover couplings from errors when each cell observes one mechanical degree of freedom."""
import json
import math

import torch

from .model import WorldModel
from .piecewise import RESULTS, gen


def samples(adjacency, count, seed):
    x, v, u = torch.rand((3, count, len(adjacency)), generator=gen(seed)) * 2 - 1
    # Identical masses and springs. One semi-implicit Euler step of duration 50 ms.
    spring = x @ adjacency.T - x * adjacency.sum(1)
    speed = v + .05 * (u - .4*v - .6*x + 1.5*spring)
    return x, v, u, speed


def predict(net, data, edges):
    x, v, u, _ = data
    feedback = x.detach() @ edges.T
    speeds = []
    for i, unit in enumerate(net.units.values()):
        local = torch.stack((x[:, i], v[:, i]), dim=1)
        drive = u[:, i:i+1]
        message = feedback[:, i:i+1]
        delta, _, _ = unit(local, drive, message, net.empty_hidden(local))
        speeds.append(v[:, i] + delta[:, 1])
    return torch.stack(speeds, dim=1)


def fit(net, data, edges, steps, seed):
    random = gen(seed)
    for _ in range(steps):
        idx = torch.randint(len(data[0]), (128,), generator=random)
        batch = tuple(x[idx] for x in data)
        for opt in net.optimizers.values():
            opt.zero_grad(set_to_none=True)
        # The incoming observations are detached. Each column trains a single cell.
        errors = (predict(net, batch, edges) - batch[-1]).square().mean(dim=0)
        errors.sum().backward()
        for opt in net.optimizers.values():
            opt.step()


@torch.no_grad()
def discover(net, data, zero):
    x, _, _, y = data
    residual = y - predict(net, data, zero)
    # Regress each local residual on a peer's scalar message. Hold out the second half
    # for a local intervention comparing mean squared prediction error with/without it.
    n = len(x) // 2
    beta = (residual[:n].T @ x[:n]) / x[:n].square().sum(0)
    advantage = residual[n:].square().mean(0)[:, None] - (
        residual[n:, :, None] - x[n:, None, :] * beta).square().mean(0)
    gain = advantage / residual[n:].square().mean(0).clamp_min(1.e-8)[:, None]
    gain.fill_diagonal_(0.)
    learned = torch.zeros_like(zero)
    names = list(net.info)
    ledger = []
    for target, row in enumerate(gain):
        cell = net.info[names[target]]
        for source in row.argsort(descending=True).tolist():
            distance = math.dist(cell.position, net.info[names[source]].position)
            cost = .5 + .1 * distance
            if row[source] > .04 and cell.energy >= cost:
                learned[target, source] = 1.
                cell.energy -= cost
                ledger.append([source, target, float(row[source]), cost])
    return learned, ledger


def experiment(seed):
    torch.manual_seed(seed)
    base = WorldModel(2, 1, 1, base_count=12)
    graph = torch.zeros(12, 12)
    names = list(base.units)
    for source, target in base.edges:
        graph[names.index(target), names.index(source)] = 1.
    # Permute labels of the physical system before training. Cells do not see this mapping.
    permutation = torch.randperm(12, generator=gen(seed + 1))
    physical = graph[permutation][:, permutation]
    zero = torch.zeros_like(graph)
    train, estimate, test = [samples(physical, n, seed+i) for i, n in enumerate((8192, 4096, 4096), 2)]
    base.edges.clear()
    fit(base, train, zero, 100, seed+10)
    learned, ledger = discover(base, estimate, zero)
    # Random edges with exactly the same number of incoming messages for each receiver.
    random = torch.rand(learned.shape, generator=gen(seed + 6))
    random.fill_diagonal_(-1.)
    shuffled = (random.argsort(1, descending=True).argsort(1) < learned.sum(1)[:, None]).float()
    result = dict(seed=seed, ledger=ledger, actual=int(physical.sum()), recovered=int(learned.sum()),
                  correct=int((physical*learned).sum()), rmse={})
    for key, edges in [('isolated', zero), ('permuted', shuffled), ('geometric', graph),
                       ('learned', learned), ('known', physical)]:
        net = base.clone()
        fit(net, train, edges, 120, seed+20)
        with torch.no_grad():
            def score(edge):
                return (predict(net, test, edge)-test[-1]).square().mean().sqrt().item()
            result['rmse'][key] = score(edges)
            if key == 'learned':
                result['rmse']['cut'] = score(zero)
    print(seed, result['correct'], result['actual'], result['rmse'], flush=True)
    return result


if __name__ == '__main__':
    RESULTS.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    records = [experiment(seed) for seed in (11, 23, 47)]
    (RESULTS / 'springs.json').write_text(json.dumps(records, indent=2), encoding='utf8')
