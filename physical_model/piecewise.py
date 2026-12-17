"""State-observation variant of LpWM Piecewise. Positions use a half-room as 1."""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from .model import Batch, WorldModel
from .growth import Growth, credit, frame


RESULTS = Path(__file__).parent / 'results'


def zone(x, grid):
    ij = ((x + 1) * grid / 2).floor().long().clamp(0, grid - 1)
    return ij[:, 0] + grid * ij[:, 1]


def transition(x, a, grid):
    if not grid:
        return x + .14 * a
    theta = zone(x, grid) * (2 * math.pi / grid ** 2)
    return x + .14 * a + .065 * torch.stack((theta.cos(), theta.sin()), 1)


def sample(count, grid, generator):
    x, a = torch.rand((2, count, 2), generator=generator) * 2 - 1
    return Batch(x, a, x, transition(x, a, grid))


def gen(seed):
    return torch.Generator().manual_seed(seed)


@torch.no_grad()
def control(model, grid, seed, shuffle=False, count=128, budget=24):
    # One intervention per control cycle, identical 5x5 action grid for every policy.
    start, goal = (torch.rand((2, count, 2), generator=gen(seed)) * 2 - 1) * .88
    state = start.clone()
    values = torch.linspace(-1., 1., 5)
    bank = torch.cartesian_prod(values, values)
    actions = bank.repeat(count, 1)
    success = (goal - state).norm(dim=1) <= .045
    distances = (goal - state).norm(dim=1)
    for _ in range(budget):
        x = state.repeat_interleave(len(bank), 0)
        future = model.predict(x, actions, x).reshape(count, len(bank), 2)
        if shuffle:
            future = future.roll(11, dims=1)
        choice = (future - goal[:, None]).square().sum(2).argmin(1)
        state = transition(state, bank[choice], grid).clamp(-1, 1)
        distances = torch.minimum(distances, (goal - state).norm(dim=1))
        success |= distances <= .045
    return success.tolist()


@torch.no_grad()
def assess(model, test, grid, seed):
    mask = model.routing(test.feedback)
    probe = sample(2048, grid, gen(seed+5))
    train_mask = model.routing(probe.feedback)
    labels = zone(probe.state, grid)
    decoded = torch.full_like(mask, -1)
    for key in train_mask.unique():
        decoded[mask == key] = labels[train_mask == key].mode().values.item()
    inputs = test[:512]
    actions = torch.rand((512, 12, 2), generator=gen(seed+7)) * 2 - 1
    x = inputs.state.repeat_interleave(12, 0)
    a = actions.flatten(0, 1)
    predicted = model.predict(x, a, x)
    actual = transition(x, a, grid)
    goal = inputs.state + .25 * torch.randn((512, 2), generator=gen(seed+8))
    def cost(y):
        return (y.reshape(512, 12, 2) - goal[:, None]).norm(dim=2)
    true_cost = cost(actual)
    picked = cost(predicted).argmin(1)
    best = true_cost.min(1)
    regret = true_cost.gather(1, picked[:, None]).squeeze(1) - best.values
    predicted_path = model.rollout(inputs.state, actions[:, :5], inputs.feedback, -1., 1.,
                                   observe=lambda state: state)
    current = inputs.state
    for action in actions[:, :5].unbind(1):
        current = transition(current, action, grid).clamp(-1., 1.)
    successes = control(model, grid, seed+10)
    short = control(model, grid, seed+10, budget=8)
    return dict(units=len(model.units), parameters=sum(p.numel() for p in model.parameters()),
                rmse=model.error(test), five_step_rmse=(predicted_path[:, -1] - current).square().mean().sqrt().item(),
                mode_accuracy=(decoded == zone(test.state, grid)).float().mean().item(),
                top1=(picked == best.indices).float().mean().item(), regret=regret.mean().item(),
                success=sum(successes) / len(successes), trials=successes,
                short=sum(short) / len(short), short_trials=short)


def spatial_control(base, train, count, seed, device):
    # Same number of experts and update budget, but grouped by position alone.
    fixed = base.clone()
    centers = train.state[:count].clone()
    for _ in range(20):
        labels = torch.cdist(train.state, centers).argmin(1)
        for index in range(count):
            subset = train.state[labels == index]
            if len(subset):
                centers[index] = subset.mean(0)
    for index, center in enumerate(centers):
        subset = train[labels == index][:256]
        if not len(subset):
            raise RuntimeError('Empty spatial partition')
        radius = (subset.state - center).norm(dim=1).quantile(.99).item() * 1.15
        name = fixed.add(base.bases[index % len(base.bases)], kind='parallel',
                         prototype=center.tolist(), radius=radius)
        fixed.train_on(device, subset, 128, gen(seed + index), names=[name])
    return fixed


def experiment(grid, seed, base_count, output, device='cpu'):
    torch.manual_seed(seed)
    rng = gen(seed)
    source = sample(4096, 0, rng)
    history = sample(1024, 0, rng)
    train = sample(4096, grid, rng)
    validation = sample(512, grid, rng)
    monitor = sample(256, grid, rng)
    test = sample(4096, grid, rng)
    base = WorldModel(2, 2, 2, base_count=base_count)
    base.train_on(device, source, 220, gen(seed + 1))
    contribution = credit(base, source[:128])
    frozen = base.clone()
    # Same initial state, same observed transitions. Fixed gets at least as many
    # local gradient updates as both shadow proposals combined.
    growth = Growth(base, device)
    growth.propose(history, train, validation, seed+100)
    growth.monitor(monitor[:128])
    growth.monitor(monitor[128:])
    adaptive = growth.model
    fixed = frozen.clone()
    proposal_units = sum(row['added'] for row in base.events[0]['candidates'])
    fixed_steps = max(128, math.ceil(64 * proposal_units / base_count))
    fixed.train_on(device, train, fixed_steps, gen(seed + 2))
    count = len(adaptive.units) - base_count
    spatial = spatial_control(frozen, train, count, seed+100, device) if count else fixed
    metrics = {}
    for label, model in [('frozen', frozen), ('fixed', fixed), ('spatial', spatial), ('growth', adaptive)]:
        metrics[label] = assess(model, test, grid, seed+300)
    # Paired ablations on identical states.
    wrong = test.action.roll(1, 0)
    mismatch = Batch(test.state, wrong, test.feedback, test.next_state)
    sparse = adaptive.sparse_predict(test.state, test.action, test.feedback)
    torch.testing.assert_close(sparse, adaptive.predict(test.state, test.action, test.feedback),
                               atol=2e-6, rtol=2e-5)
    shuffled = control(adaptive, grid, seed+310, shuffle=True)
    metrics['ablation'] = dict(shuffle_rmse=adaptive.error(mismatch),
                               shuffle_success=sum(shuffled)/len(shuffled))
    if seed == 11:
        adaptive.save(output / f'piecewise-{grid}.pt')
        reloaded = WorldModel.from_snapshot(torch.load(output / f'piecewise-{grid}.pt',
                                                        map_location='cpu', weights_only=True))
        assert abs(reloaded.error(test)-metrics['growth']['rmse']) < 1.e-6
    return dict(grid=grid, seed=seed, device=str(device), metrics=metrics, events=adaptive.events,
                before=frame(frozen), fixed_steps=fixed_steps, edge_effect=contribution)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[11, 23, 47])
    parser.add_argument('--grids', nargs='+', type=int, default=[2, 3])
    parser.add_argument('--base-count', type=int, default=12)
    parser.add_argument('--output', type=Path, default=RESULTS)
    parser.add_argument('--backend', choices=['cpu', 'directml', 'xpu'], default='cpu')
    args = parser.parse_args()
    from .device_check import device_for
    device, name = device_for(args.backend)
    print('Training on', name)
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    runs = []
    for grid in args.grids:
        for seed in args.seeds:
            begin = time.perf_counter()
            run = experiment(grid, seed, args.base_count, args.output, device)
            runs.append(run)
            print(grid, seed, 'seconds', round(time.perf_counter()-begin, 2),
                  [(key, row.get('units'), round(row['rmse'], 4), round(row['success'], 3))
                   for key, row in run['metrics'].items() if 'rmse' in row], flush=True)
            (args.output / 'piecewise.json').write_text(json.dumps(runs, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
