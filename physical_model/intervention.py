"""Independent held-out actions for the committed networks, including routing ablations."""
import json

import torch

from .growth import Growth
from .model import WorldModel
from .piecewise import RESULTS, sample, gen


def evaluate(grid):
    source = RESULTS / 'gpu' / f'piecewise-{grid}.pt'
    model = WorldModel.from_snapshot(torch.load(source, weights_only=True, map_location='cpu'))
    test = sample(4096, grid, gen(7122))
    before = model.error(test)
    names = list(model.units)
    votes = model.routing(test.feedback)
    impact = {}
    for index, name in enumerate(names):
        chosen = votes == index
        if not chosen.any():
            continue
        old_radius = model.info[name].radius
        model.info[name].radius = 0.
        impact[name] = dict(count=int(chosen.sum()), rmse=model.error(test))
        model.info[name].radius = old_radius
    flat = model.clone()
    flat.edges.clear()
    independent = flat.error(test)
    growth = Growth(model)
    merged = growth.consolidate(sample(2048, grid, gen(7110)), sample(1024, grid, gen(7111)), 511)
    event = growth.model.events[-1]
    if merged:
        growth.monitor(sample(512, grid, gen(7112)))
        growth.monitor(sample(512, grid, gen(7113)))
    final = growth.model
    print(grid, len(names), len(final.units), before, final.error(test), independent)
    return dict(grid=grid, before=before, after=final.error(test), no_edges=independent,
                impacts=impact, units=len(final.units), event=event,
                committed=merged and final.events[-1]['event'] == 'merge')


if __name__ == '__main__':
    torch.set_num_threads(1)
    (RESULTS / 'interventions.json').write_text(json.dumps([evaluate(2), evaluate(3)], indent=2),
                                                encoding='utf8')
