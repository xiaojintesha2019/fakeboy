"""Fit or resume paired scheduled and unscheduled Push-T rollouts."""
import argparse
import hashlib
from pathlib import Path

import torch

from physical_model.device_check import device_for
from ..evaluate import evaluate, OUT
from ..learn import VisualDynamics
from .routing import Reweighted

HERE = Path(__file__).resolve().parent / 'results'
SEEDS = (11, 23, 47)
MODES = ('reweight', 'scheduled', 'static', 'pooled', 'rule', 'context')


def original(seed):
    source = OUT if seed == 11 else OUT / f'seed{seed}'
    return VisualDynamics.load(source / 'pusht-moments-fixed.pt').eval()


def samples(data, subset):
    z, a = data['emb'][subset], data['action'][subset]
    return z[:, :-1].flatten(0, 1), a.flatten(0, 1), z[:, 1:].flatten(0, 1)


def path_for(seed, mode):
    return HERE / str(seed) / f'{mode}.json'


def load_variant(seed, mode, root=None, backend=None):
    """Different scheduling modes always use the exact same specialist parameters."""
    torch.manual_seed(seed)
    legacy = mode == 'reweight'
    key = mode if mode in ('reweight','context') else 'specialists'
    if legacy:
        model = Reweighted(original(seed))
    else:
        from .specialists import SpecialistSystem
        model = SpecialistSystem(mode)
    checkpoint = path_for(seed, key).with_suffix('.pt')
    if not checkpoint.exists():
        if root is None or backend is None:
            raise FileNotFoundError(checkpoint)
        checkpoint.parent.mkdir(exist_ok=True, parents=True)
        data = torch.load(root / 'pusht-moments.pt', weights_only=True)
        device, name = device_for(backend)
        print('training', key, seed, name, flush=True)
        if mode == 'context':
            # Identical initial router and optimizer schedule. Keep specialist weights frozen.
            init = model.central
            model = load_variant(seed, 'scheduled', root, backend)
            model.mode = mode
            model.central = init
            model.fit_context_only(*samples(data, slice(500)), seed, device)
            metrics = dict(source=model.fingerprint)
        else:
            metrics = model.learn(*samples(data, slice(500)), seed, device)
            if not legacy:
                model.calibrate(*samples(data, slice(500,600)))
        tmp = checkpoint.with_suffix('.tmp')
        torch.save(dict(seed=seed, backend=backend, device=name, metrics=metrics,
                        weights=model.state_dict()), tmp)
        tmp.replace(checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    assert saved['seed'] == seed
    if mode == 'context':
        source = path_for(seed, 'specialists').with_suffix('.pt')
        assert saved['metrics']['source'] == hashlib.sha256(source.read_bytes()).hexdigest()
    model.load_state_dict(saved['weights'])
    model.fingerprint = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return model.eval()


def run(root, seeds, modes, backend, limit):
    torch.set_num_threads(1)
    for seed in seeds:
        for mode in modes:
            target = path_for(seed, mode)
            model = load_variant(seed, mode, root, backend)
            marker = target.with_suffix('.sha256')
            if target.exists() and marker.read_text().strip() != model.fingerprint:
                raise ValueError('Existing trials used another checkpoint')
            marker.write_text(model.fingerprint)
            evaluate(root, 'pusht', 'moments-'+mode, 30, target, limit=limit, variant=model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=SEEDS)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    parser.add_argument('--backend', default='directml', choices=['directml','cpu'])
    parser.add_argument('--limit', type=int, default=50)
    args = parser.parse_args()
    run(args.root, args.seeds, args.modes, args.backend, args.limit)
