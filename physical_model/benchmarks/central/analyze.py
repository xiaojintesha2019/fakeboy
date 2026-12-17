"""Compare information flow, specialist credit and held-out errors without fitting."""
import argparse
import json
from pathlib import Path
import torch

from .experiment import original, samples, load_variant, SEEDS, MODES, HERE
from .specialists import outcome


def residual_corr(errors):
    correlation = torch.corrcoef(errors.flatten(1))
    return float(correlation[torch.triu_indices(len(errors),len(errors),offset=1).unbind()].mean())


def metrics(pred, truth):
    diff = (pred-truth)*256
    def angle(z):
        return torch.atan2(z[:,5],z[:,4])
    da = angle(pred)-angle(truth)
    return dict(agent_rmse=float(diff[:,:2].square().mean().sqrt()),
                center_rmse=float(diff[:,2:4].square().mean().sqrt()),
                angle_deg=float(torch.atan2(da.sin(),da.cos()).abs().rad2deg().mean()),
                rmse=float((diff/102.4).square().mean().sqrt()))


@torch.no_grad()
def inspect(data, seed):
    x, a, y = samples(data,slice(600,None))
    fixed = original(seed)
    z = data['emb'][600:]
    actions = data['action'][600:,:5]
    result = {}
    comparison = dict(fixed=fixed, **{m:load_variant(seed,m) for m in MODES})
    for mode, model in comparison.items():
        pred = model.rollout(x, a[:, None])[:,0]
        long = model.rollout(z[:,0], actions)[:, -1]
        result[mode] = dict(step5=metrics(pred,y),step25=metrics(long,z[:,5]))
    legacy = comparison['reweight']
    ctx, messages = legacy.messages(x, a)
    errors = messages.transpose(0,1).flatten(2) - y
    independent = fixed.net
    edges = independent.edges.copy()
    independent.edges.clear()
    cut = fixed.rollout(x,a[:,None])[:,0]
    independent.edges = edges
    result['old_units'] = dict(correlation=residual_corr(errors),
        group_correlation=[residual_corr(e) for e in errors.split(2,dim=2)],
        hindsight_selection_rmse=float(errors.square().mean(-1).min(0).values.mean().sqrt()/.4),
        edges=len(edges), cut=metrics(cut,y),
        average_max_activation=legacy.central(ctx).amax(2).mean(0).tolist())
    model = comparison['scheduled']
    state, weights = model.step(x,a)
    axes, _, features, gaps = model.messages(x, a)
    target = outcome(x, y, axes)
    proposals = model.propose(features)
    group = gaps.amin(1).argmin(1)+1
    group[target.norm(dim=1)<.17] = 0
    decision = weights.squeeze(1)
    result['specialists'] = dict(static=model.constant.flatten().tolist(),
        max_weight=float(decision.amax(1).mean()), examples=group.bincount().tolist(),
        mean_by_regime=[decision[group==k].mean(0).tolist() for k in range(3)],
        units_rmse_by_regime=[(proposals[group==k]-target[group==k,None]).square().mean((0,2)).sqrt().tolist()
                              for k in range(3)])
    if seed==11:
        display = dict(episode=data['episode'][600:].tolist(), state=z.tolist(),
                       predicted=state.tolist(), inputs=features.tolist(),
                       weights=decision.tolist(), proposals=proposals.tolist(),
                       frozen=model.constant.flatten().tolist(),
                       measured=target.tolist(), rule=comparison['rule'].step(x,a)[1][:,0].tolist())
        template = Path(__file__).with_name('display.html.in')
        if template.exists():
            import re
            compact = re.sub(r'-?\d+\.\d+(?:e[+-]?\d+)?',
                             lambda m: str(round(float(m.group()),6)), json.dumps(display,separators=(',',':')))
            template.with_name('index.html').write_text(template.read_text('utf8').replace(
                '/*RESULTS*/',compact),encoding='utf8')
    return result


def run(root):
    torch.set_num_threads(1)
    cache = torch.load(root/'pusht-moments.pt',weights_only=True)
    results = {seed:inspect(cache,seed) for seed in SEEDS}
    (HERE/'analysis.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    print(json.dumps(results[11],indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
