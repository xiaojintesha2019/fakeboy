"""Paired planning in Stable Worldmodel using the published LeWM task sampler."""
import argparse
import json
from pathlib import Path
import time

import h5py
import hdf5plugin  # registers the Blosc filter used by the author's HDF5 recordings
import numpy as np
import torch

from .upstream import environment, encode, lewm, predict_official

OUT = Path(__file__).resolve().parent / 'results'
TASKS = {'tworoom': 'tworoom.h5', 'pusht': 'pusht_expert_train.h5'}


def evaluation_rows(data):
    key = 'episode_idx' if 'episode_idx' in data else 'ep_idx'
    episode = data[key][:].reshape(-1)
    step = data['step_idx'][:].reshape(-1)
    lengths = np.zeros(int(episode.max())+1, dtype=np.int64)
    np.maximum.at(lengths, episode, step + 1)
    valid = np.flatnonzero(step <= lengths[episode] - 26)
    chosen = np.random.default_rng(42).choice(len(valid)-1, size=50, replace=False)
    rows = np.sort(valid[chosen])
    assert np.all(episode[rows] == episode[rows+25]) and np.all(step[rows+25] == step[rows]+25)
    return rows, episode, step


def action_stats(data):
    actions = data['action'][:].astype(np.float64)
    actions = actions[np.isfinite(actions).all(axis=1)]
    return actions.mean(0).astype('f'), actions.std(0).astype('f')


def make_env(task, start, goal, seed):
    env = environment(task)
    env.reset(seed=int(seed))
    env._set_state(start)
    env._set_goal_state(goal)
    return env


def cem(cost_fn, random, rounds):
    # Same update as SWM CEMSolver, variance in the API denotes standard deviation.
    average = torch.zeros(5, 10)
    scale = torch.ones_like(average)
    for _ in range(rounds):
        candidates = torch.randn((300, 5, 10), generator=random) * scale + average
        candidates[0] = average
        cost = cost_fn(candidates)
        if not torch.isfinite(cost).all():
            raise FloatingPointError('Non-finite candidate score')
        elite = candidates[cost.topk(30, largest=False).indices]
        average, scale = elite.mean(0), elite.std(0)
    return average.reshape(25, 2).numpy()


@torch.no_grad()
def evaluate(root, task, method, rounds, output, limit=50, variant=None, sampler=evaluation_rows):
    if method.startswith('moments-'):
        from .moments import describe
        def observe(images):
            return describe(task, images)
    else:
        model = lewm(root, task)
        def observe(images):
            return encode(model, images)
    if variant is not None:
        variant.eval()
    with h5py.File(root / TASKS[task], 'r') as data:
        rows, episode, steps = sampler(data)
        mu, std = action_stats(data)
        column = 'proprio' if task == 'tworoom' else 'state'
        records = []
        output.parent.mkdir(exist_ok=True, parents=True)
        if output.exists():
            previous = json.loads(output.read_text())
            if previous['method'] != method or previous['task'] != task or previous['rounds'] != rounds:
                raise ValueError('Choose a new output file for a different protocol')
            records = previous['trials']
            assert [r['row'] for r in records] == rows[:len(records)].tolist()
        summary = dict(method=method, task=task, rounds=rounds, samples=300, elite=30,
                       action_mean=mu.tolist(), action_std=std.tolist(), trials=records)
        for i, row in enumerate(rows[:limit]):
            if i < len(records):
                continue
            start_time = time.perf_counter()
            start = data[column][row]
            goal = data[column][row+25]
            seed = int(data['seed'][row]) if 'seed' in data else 42+i
            env = make_env(task, start, goal, seed)
            frame = data['pixels'][row]
            target = data['pixels'][row+25]
            z, g = observe(np.stack([frame, target])).unbind(0)
            actions, trace = [], []
            planner = getattr(variant, 'plan', None)
            decisions = []
            if planner is not None:
                variant.reset_episode()
            success = False
            for cycle in range(2):
                # A separate stream per task pair and cycle enables exact paired restarts.
                random = torch.Generator().manual_seed(42 + 2*i + cycle)
                if method == 'random':
                    plan = torch.randn((25,2), generator=random).numpy()
                elif planner is not None:
                    plan, decision = planner(z, g, random, rounds)
                    decisions.append(decision)
                else:
                    def cost(candidates):
                        if variant is None:
                            final = predict_official(model, z[None], candidates[None])[0, :, -1]
                            return (final - g).square().sum(-1)
                        return variant.cost(z, g, candidates)
                    plan = cem(cost, random, rounds)
                for action in plan * std + mu:
                    obs, _, term, _, _ = env.step(action)
                    current = env.agent_position.numpy() if task == 'tworoom' else obs['state']
                    trace.append(current.tolist())
                    actions.append(action.tolist())
                    if term:
                        success = True
                        break
                if success:
                    break
                if cycle == 0:
                    z = observe(np.asarray(env.render())[None])[0]
            env.close()
            if hasattr(variant, 'finish_episode'):
                variant.finish_episode(bool(success),len(actions))
            records.append(dict(row=int(row), episode=int(episode[row]), step=int(steps[row]),
                                seed=seed, success=bool(success), n=len(actions),
                                start=start.tolist(), goal=goal.tolist(), path=trace, actions=actions,
                                seconds=time.perf_counter()-start_time))
            if decisions:
                records[-1]['decisions'] = decisions
            summary['successes'] = sum(r['success'] for r in records)
            temp = output.with_suffix('.tmp')
            temp.write_text(json.dumps(summary), encoding='utf8')
            for retry in range(8):
                try:
                    temp.replace(output)
                    break
                except PermissionError:
                    if retry == 7:
                        raise
                    time.sleep(.05 * (retry+1))
            if i % 5 == 0 or i+1 == limit:
                print(task, method, i+1, summary['successes'], round(records[-1]['seconds'], 2), flush=True)
        return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('task', choices=list(TASKS))
    parser.add_argument('--method', default='lewm', choices=['lewm','random','fixed','growth',
                                                            'moments-fixed','moments-growth','moments-base'])
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--limit', type=int, default=50)
    parser.add_argument('--rounds', type=int)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    rounds = args.rounds or (10 if args.task == 'tworoom' else 30)
    variant = None
    if args.method not in ('random','lewm'):
        from .learn import VisualDynamics
        key = 'moments-growth' if args.method == 'moments-base' else args.method
        variant = VisualDynamics.load(args.out / f'{args.task}-{key}.pt')
        if args.method == 'moments-base':
            for cell in variant.net.info.values():
                cell.prototype = None
    evaluate(args.root, args.task, args.method, rounds,
             args.out / f'{args.task}-{args.method}-{rounds}.json', args.limit, variant)
