"""Follow-up TwoRoom test. Fit a visual coordinate system from paired feature and action differences."""
import argparse
import json
from pathlib import Path

import torch

from .evaluate import OUT, evaluate
from .learn import VisualDynamics, adapt, rng
from physical_model.model import WorldModel


def representation(z, action):
    # Inputs from 500 clips only. The same projection is used for current and goal images.
    delta = z[:500].diff(dim=1).flatten(0,1).double()
    control = action[:500].reshape(-1,5,2).sum(1).double()
    w = torch.linalg.solve(delta.T @ delta + torch.eye(192), delta.T @ control)
    return ((z - z[:500].mean((0,1))) @ w.float()), w.float()


class ActionCoordinates(VisualDynamics):
    def cost(self, start, goal, actions):
        # Base class would project back via W.T. Here W is nonorthogonal, so stay in two dimensions.
        s = self.project(start).expand(len(actions), -1)
        states = self.net.rollout(s, actions, None, observe=self.feedback)
        return (states[:, -1] - self.project(goal)).square().sum(-1)


def run(root, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    data = torch.load(root/'tworoom-features.pt', weights_only=True)
    z, a = data['emb'], data['action']
    positions, w = representation(z,a)
    scale = positions[:500].std((0,1))
    model = ActionCoordinates(z[:500].mean((0,1)), w, scale,
                              WorldModel(2,10,2,base_count=4,width=64))
    train = model.batch(z[:500], a[:500])
    val = model.batch(z[500:600], a[500:600])
    model.net.fit(train, 800, rng(seed), batch_size=128)
    candidates = adapt(model,train,val,seed,'cpu')
    out = OUT if seed == 11 else OUT/f'seed{seed}'
    out.mkdir(exist_ok=True, parents=True)
    model.save(out/'tworoom-feedback.pt')
    (out/'tworoom-feedback.json').write_text(json.dumps(candidates,indent=2),encoding='utf8')
    evaluate(root,'tworoom','feedback',10,out/'tworoom-feedback-10.json',variant=model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    for seed in [11,23,47]:
        run(args.root,seed)
