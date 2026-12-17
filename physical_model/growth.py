"""Structural plasticity. All clustering uses training residuals, never environment labels."""
from dataclasses import asdict
import math

import torch

from .model import Batch, WorldModel


def frame(model):
    return dict(units={k: asdict(info) for k, info in model.info.items()},
                edges=[[a, b, w] for (a, b), w in model.edges.items()])


def group_residuals(errors, floor, minimum=64):
    """Farthest-first seeding followed by Lloyd updates, with a noise floor."""
    centers = [errors.median(0).values]
    for _ in range(15):
        distances = torch.cdist(errors, torch.stack(centers))
        nearest = distances.min(1).values
        if nearest.quantile(.98) < floor:
            break
        centers.append(errors[nearest.argmax()])
    centers = torch.stack(centers)
    for _ in range(16):
        labels = torch.cdist(errors, centers).argmin(1)
        clusters = [errors[labels == i] for i in range(len(centers))]
        updated = torch.stack([group.mean(0) for group in clusters if len(group)])
        if updated.shape == centers.shape and torch.allclose(updated, centers, atol=1.e-6):
            break
        centers = updated
    groups = []
    for i in range(len(centers)):
        mask = torch.cdist(errors, centers).argmin(1) == i
        if mask.sum() >= minimum:
            groups.append(mask)
    return sorted(groups, key=lambda mask: -int(mask.sum()))


@torch.no_grad()
def credit(model, samples):
    """Estimate marginal contributions using a one-edge intervention."""
    x, a, f = samples.state, samples.action, samples.feedback
    _, prev, _, _ = model(x, a * 0, f)
    y, _, preds, _ = model(x, a, f, prev)
    baseline = (y - samples.next_state).square().mean().item()
    rewards = {}
    for name, prediction in preds.items():
        loss = (prediction - samples.next_state).square().mean().item()
        rewards[name] = 1 / (.0001 + loss)
    total = sum(rewards.values())
    for name, info in model.info.items():
        incoming = sum(dst == name for _, dst in model.edges)
        info.energy = max(0., min(100., info.energy - .16 - .005 * incoming
                                  + 2 * rewards[name] / total))
    effects = []
    for edge, w in list(model.edges.items()):
        model.edges[edge] = 0.
        effect = (model.error(samples) ** 2 - baseline) / max(baseline, 1e-8)
        model.edges[edge] = min(1., max(.01, .98 * w + .02 * max(0., effect)))
        effects.append(effect)
    return sum(effects) / max(len(effects), 1)


class Growth:
    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        self.backup = None
        self.bad_windows = 0

    def monitor(self, samples):
        if self.backup is None:
            return
        new, old = self.model.error(samples), self.backup.error(samples)
        self.bad_windows = self.bad_windows + 1 if new > 1.03 * old else 0
        if self.bad_windows >= 2 or not math.isfinite(new):
            events = self.model.events.copy()
            self.model = self.backup
            self.backup = None
            self.model.events = events + [dict(event='rollback', snapshot=frame(self.model))]
            self.bad_windows = 0

    def consolidate(self, training, validation, seed):
        """Merge overlapping lateral experts after fitting their joint behavior."""
        model = self.model
        names = [n for n, info in model.info.items() if info.kind == 'parallel'
                 and not any(peer.parent == n for peer in model.info.values())]
        pairs = []
        for i, left in enumerate(names):
            for right in names[i+1:]:
                a, b = model.info[left], model.info[right]
                distance = math.dist(a.prototype, b.prototype)
                if distance < .45 * min(a.radius, b.radius):
                    pairs.append((distance, left, right))
        if not pairs:
            return False
        _, left, right = min(pairs)
        ids = [list(model.units).index(n) for n in (left, right)]

        def union(samples):
            routes = model.routing(samples.feedback)
            return samples[(routes == ids[0]) | (routes == ids[1])]

        data = union(training)
        check = union(validation)
        if len(data) < 128 or len(check) < 64:
            return False
        candidate = model.clone()
        del candidate.units[right], candidate.optimizers[right], candidate.info[right]
        candidate.edges = {pair: w for pair, w in candidate.edges.items() if right not in pair}
        survivor = candidate.info[left]
        center = data.feedback.mean(0)
        survivor.prototype = center.tolist()
        survivor.radius = float((data.feedback - center).norm(dim=1).max()) * 1.05
        survivor.energy = min(100., survivor.energy + model.info[right].energy)
        targets = model.predict(data.state, data.action, data.feedback)
        distilled = Batch(data.state, data.action, data.feedback, targets)
        candidate.train_on(self.device, distilled, 48, torch.Generator().manual_seed(seed), names=[left])
        survivor.energy = max(0., survivor.energy - 4.8)
        before, after = model.error(validation), candidate.error(validation)
        accepted = after <= 1.03 * before and candidate.error(check) <= 1.03 * model.error(check)
        event = dict(event='merge' if accepted else 'reject_merge', pair=[left, right],
                     before=before, after=after, snapshot=frame(candidate if accepted else model))
        if accepted:
            self.model, self.backup = candidate, model
            self.bad_windows = 0
        self.model.events.append(event)
        return accepted

    def propose(self, history, train, validation, seed, *, steps=64, replay=None):
        model = self.model
        if min(len(history), len(train)) < 384 or len(validation) < 128:
            raise ValueError('Insufficient history, adaptation or validation data')
        if not all(torch.isfinite(x).all() for b in (history, train, validation)
                   for x in (b.action, b.state, b.next_state, b.feedback)):
            raise ValueError('Invalid observation')
        reference = torch.tensor([model.error(b) for b in windows(history)])
        median = reference.median()
        threshold = float(median + 3 * 1.4826 * (reference - median).abs().median())
        threshold = max(threshold, float(median) * 1.25, .001)
        recent = [model.error(batch) for batch in windows(train[:384])]
        event = dict(event='observe', threshold=threshold, recent=recent, candidates=[],
                     snapshot=frame(model))
        model.events.append(event)
        if not all(e > threshold for e in recent):
            return
        x, a, f = train.state, train.action, train.feedback
        residuals = train.next_state - model.predict(x, a, f)
        # A persistent shift of the measured context can change an entire response
        # curve. Splitting by residual magnitude would fragment a single new context.
        spread = f.std(0).norm() + history.feedback.std(0).norm()
        drift = (f.mean(0) - history.feedback.mean(0)).norm()
        if drift > 4 * spread:
            modes = [torch.ones(len(train), dtype=torch.bool)]
            event['group_by'] = 'feedback_shift'
        else:
            modes = group_residuals(residuals, max(.012, threshold * 3))
            event['group_by'] = 'prediction_errors'
        if not modes:
            event['event'] = 'no_support'
            return
        ref_error = model.error(validation)
        replay_error = model.error(replay) if replay is not None else 0.
        event.update(event='reject', groups=len(modes), before=ref_error)
        best_score, best = 0., None
        for kind in ('parallel', 'serial'):
            candidate = model.clone()
            added = []
            for mask in modes:
                if len(candidate.info) >= candidate.config['capacity']:
                    break
                data = train[mask][:256]
                eligible = [n for n in candidate.bases if candidate.info[n].energy >= 20.]
                if not eligible:
                    break
                parent = max(eligible, key=lambda n: candidate.info[n].energy)
                center = data.feedback.mean(0)
                distance = torch.linalg.vector_norm(data.feedback - center, dim=1)
                radius = max(.02, float(distance.quantile(.99)) * 1.15)
                name = candidate.add(parent, kind=kind, prototype=center.tolist(), radius=radius)
                candidate.info[parent].energy -= 20.
                candidate.info[name].energy = 20. - .1 * steps
                gen = torch.Generator().manual_seed(seed + len(added))
                candidate.train_on(self.device, data, steps, gen, names=[name])
                added.append(name)
            if not added:
                continue
            new_error = candidate.error(validation)
            old_error = candidate.error(replay) if replay is not None else 0.
            gain = 1 - new_error / max(ref_error, 1.e-8)
            forgetting = max(0., old_error - replay_error) / max(replay_error, 1.e-8)
            score = gain - .1 * len(added) / len(model.units) - .5 * forgetting
            if kind == 'serial':
                score -= .01
            event['candidates'].append(dict(kind=kind, error=new_error, gain=gain,
                                            forgetting=forgetting, score=score, added=len(added)))
            if gain >= .15 and forgetting <= .03 and score > best_score:
                best_score, best = score, candidate
                event['selected'] = kind
        if best is not None:
            event.update(event='commit', snapshot=frame(best))
            best.events = model.events.copy()
            self.model, self.backup = best, model
            self.bad_windows = 0


def windows(data):
    for start in range(0, len(data) - 127, 128):
        yield data[start:start + 128]
