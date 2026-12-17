"""Antagonistic single-joint feedback, continual learning and action-chain distillation."""
from __future__ import annotations

import json
import statistics
import time

import torch
from torch import nn

from .model import Batch, WorldModel
from .growth import Growth, credit
from .piecewise import RESULTS, gen


# I, gravity torque coefficient, passive stiffness and damping from local-action/model.js.
# Each action is held for 40 ms. State is angle, angular speed / 4, two activations and two fatigues.
CONDITIONS = {'A': (1., 1.), 'B': (.38, 1.), 'C': (1., .38)}
BANK = torch.cartesian_prod(torch.linspace(0., 1., 7), torch.linspace(0., 1., 7))


def advance(x, action, gains):
    angle, speed = x[:, 0], x[:, 1] * 4
    activation, fatigue = x[:, 2:4], x[:, 4:6]
    work = torch.zeros_like(speed)
    for _ in range(40):
        activation = activation + .025 * (action - activation)
        fatigue = fatigue + .001 * (.65 * activation * (1-fatigue) - .32 * (1-activation) * fatigue)
        length = torch.stack((1 + .14*angle, 1 - .14*angle), 1)
        velocity = torch.stack((speed, -speed), 1)
        tension = 22 * gains * activation * (1-fatigue) * length.clamp(.5, 1.5)
        tension = tension * (1 + .025 * velocity).clamp(.5, 1.4)
        torque = .05 * (tension[:, 1] - tension[:, 0])
        acceleration = (.8 * angle.sin() - .45 * angle - .06 * speed + torque) / .05
        speed = speed + .001 * acceleration
        angle = angle + .001 * speed
        work = work + .001 * .05 * tension.sum(1) * speed.abs()
    return torch.cat((angle[:, None], speed[:, None]/4, activation, fatigue), 1), work


def probe(gains, count, rng):
    # Tension readings during a separate, rested isometric contraction at activation 0.5.
    return (11. * gains + .045 * torch.randn((count, 2), generator=rng)) / 11.


def samples(condition, count, rng):
    gains = torch.tensor(CONDITIONS[condition])
    x = torch.rand((count, 6), generator=rng)
    x[:, :2] = (x[:, :2] - .5) * torch.tensor([.9, 1.5])
    x[:, 4:6] *= .5
    action = torch.rand((count, 2), generator=rng)
    feedback = probe(gains, count, rng)
    return Batch(x, action, feedback, advance(x, action, gains)[0])


@torch.no_grad()
def teacher(model, state, feedback):
    # Compare all action pairs using the learned forward dynamics only.
    x = state.repeat_interleave(len(BANK), 0)
    f = feedback.repeat_interleave(len(BANK), 0)
    y = model.sparse_predict(x, BANK.repeat(len(state), 1), f).reshape(len(state), -1, 6)
    cost = (4 * y[:, :, 1] + 5 * y[:, :, 0]).square() + .045 * BANK.square().sum(1)
    weights = torch.softmax(-cost / .035, dim=1)
    return weights @ BANK


def distill(model, training, seed):
    x = torch.cat([training.state, training.feedback], dim=1)
    actions = torch.cat([teacher(model, batch.state, batch.feedback) for batch in
                         (training[i:i+128] for i in range(0, len(training), 128))])
    actor = nn.Sequential(nn.Linear(8, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                          nn.Linear(64, 2), nn.Sigmoid())
    optimizer = torch.optim.AdamW(actor.parameters(), lr=.006)
    random = gen(seed)
    for _ in range(1800):
        ids = torch.randint(len(x), (128,), generator=random)
        loss = (actor(x[ids]) - actions[ids]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return actor.eval()


@torch.no_grad()
def control(policy, condition, seed, count=96):
    rng = gen(seed)
    gain = torch.tensor(CONDITIONS[condition])
    state = torch.zeros((count, 6))
    state[:, :2] = (torch.rand((count, 2), generator=rng)-.5) * torch.tensor([.48, .50])
    state[:, 2:4] = .25
    feedback = probe(gain, count, rng)
    work = torch.zeros(count)
    fallen = torch.zeros(count, dtype=torch.bool)
    angles, speeds = [], []
    for t in range(50):
        if t == 20:
            state[:, 1] += torch.where(torch.arange(count) % 2 == 0, .18, -.18)
        action = policy(state, feedback)
        next_state, delta = advance(state, action, gain)
        state = torch.where(fallen[:, None], state, next_state)
        work += torch.where(fallen, 0., delta)
        fallen |= state[:, 0].abs() > .524
        angles.append(state[:, 0].abs())
        speeds.append(state[:, 1].abs()*4)
    angle = torch.stack(angles)
    speed = torch.stack(speeds)
    settled = (~fallen & (angle[-10:].amax(0) < .05) & (speed[-10:].amax(0) < .25))
    return dict(success=settled.float().mean().item(), falls=fallen.sum().item(),
                mean_abs_angle=angle.mean().item(), work_j=work.mean().item(),
                final_fatigue=state[:, 4:].mean().item())


@torch.no_grad()
def benchmark(policy, batch):
    elapsed = []
    for i in range(125):
        start = time.perf_counter_ns()
        policy(batch.state[i:i+1], batch.feedback[i:i+1])
        elapsed.append((time.perf_counter_ns() - start) / 1000.)
    return statistics.median(elapsed[25:])


def experiment(seed):
    torch.manual_seed(seed)
    rng = gen(seed)
    source = samples('A', 8192, rng)
    history = samples('A', 1024, rng)
    tests = {key: samples(key, 1024, rng) for key in CONDITIONS}
    model = WorldModel(6, 2, 2, base_count=4)
    model.fit(source, 500, gen(seed+10), batch_size=128)
    credit(model, source[:128])
    frozen, fixed, growth = model.clone(), model.clone(), Growth(model)
    phases = []
    previous = history
    for i, condition in enumerate('BCA'):
        train = samples(condition, 512, rng)
        validation = samples(condition, 128, rng)
        monitor = samples(condition, 256, rng)
        before = growth.model.error(tests[condition])
        growth.propose(previous, train, validation, seed + i, replay=history[:128])
        growth.monitor(monitor[:128])
        growth.monitor(monitor[128:])
        fixed.fit(Batch.join(train, history[:128]), 64, gen(seed+i))
        phases.append(dict(condition=condition, before=before, units=len(growth.model.units),
                           fixed={k: fixed.error(v) for k, v in tests.items()},
                           growth={k: growth.model.error(v) for k, v in tests.items()}))
        previous = samples(condition, 512, rng)
    active = growth.model
    train = Batch.join(*(samples(k, 1536, rng) for k in CONDITIONS))
    actor = distill(active, train, seed)
    policies = {'frozen': lambda x, f: teacher(frozen, x, f),
                'fixed': lambda x, f: teacher(fixed, x, f),
                'growth': lambda x, f: teacher(active, x, f),
                'fast': lambda x, f: actor(torch.cat([x, f], 1))}
    check = Batch.join(*(samples(k, 256, rng) for k in CONDITIONS))
    fast = policies['fast'](check.state, check.feedback).detach()
    target = policies['growth'](check.state, check.feedback)
    error = (fast - target).abs().mean().item()
    latency = {k: benchmark(policies[k], check) for k in ('fast', 'growth')}
    validation = {k: [control(policies[k], cond, seed+9, 96)['success'] for cond in CONDITIONS]
                  for k in ('fast', 'growth')}
    accepted = []
    for index, (fast_rate, slow_rate) in enumerate(zip(validation['fast'], validation['growth'])):
        rows = slice(index * 256, (index + 1) * 256)
        mae = (fast[rows] - target[rows]).abs().mean().item()
        if (mae <= .05 and latency['fast'] <= .8 * latency['growth']
                and slow_rate >= .95 and fast_rate >= .98 * slow_rate):
            accepted.append(check.feedback[rows].mean(0).tolist())
    centers = torch.tensor(accepted).reshape(-1, 2)

    def dispatch(x, f):
        if not len(centers):
            return policies['growth'](x, f)
        mask = torch.cdist(f, centers).amin(1) < .02
        action = torch.empty((len(x), 2))
        if mask.any():
            action[mask] = policies['fast'](x[mask], f[mask])
        if (~mask).any():
            action[~mask] = policies['growth'](x[~mask], f[~mask])
        return action

    policies['dispatch'] = dispatch
    latency['dispatch_A'] = benchmark(dispatch, check)
    held_out = {k: {cond: control(policy, cond, seed+60) for cond in CONDITIONS}
                for k, policy in policies.items()}
    if seed == 53:
        active.save(RESULTS / 'muscle.pt')
        torch.save(dict(weights=actor.state_dict(), accepted=accepted), RESULTS / 'fast.pt')
    return dict(seed=seed, events=active.events, phases=phases, controls=held_out,
                baseline_a=frozen.error(tests['A']), fast_mae=error, latency_us=latency,
                validation=validation, fast_accepted=accepted)


if __name__ == '__main__':
    torch.set_num_threads(1)
    RESULTS.mkdir(exist_ok=True)
    runs = []
    for seed in (53, 67, 89):
        result = experiment(seed)
        runs.append(result)
        print(seed, result['phases'], result['fast_mae'], result['validation'], flush=True)
        (RESULTS / 'muscle.json').write_text(json.dumps(runs, indent=2), encoding='utf8')
