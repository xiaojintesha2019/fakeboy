"""Run matched training from one CPU snapshot on the system's selected graphics adapter."""
import argparse
import json
import time
import warnings

import torch

from .model import WorldModel
from .piecewise import RESULTS, gen, sample


def device_for(backend):
    if backend == 'directml':
        import torch_directml
        return torch_directml.device(), torch_directml.device_name(0).strip(chr(0))
    if backend == 'xpu':
        return torch.device('xpu'), torch.xpu.get_device_name(0)
    return torch.device('cpu'), 'CPU'


def benchmark(backend, steps):
    device, name = device_for(backend)
    torch.manual_seed(11)
    torch.set_num_threads(1)
    initial = WorldModel(2, 2, 2, base_count=4)
    train, test = sample(4096, 2, gen(123)), sample(2048, 2, gen(124))
    result = dict(torch=str(torch.__version__), name=name, backend=backend,
                  steps=steps, initial=initial.error(test))
    models = []
    for target in (torch.device('cpu'), device):
        model = WorldModel.from_snapshot(initial.snapshot(), device=target)
        random = gen(42)
        errors = []
        start = time.perf_counter()
        for k in range(0, steps, 50):
            model.fit(train, min(50, steps - k), random)
            errors.append(model.error(test))
            if not torch.isfinite(torch.tensor(errors[-1])):
                raise ValueError('Divergence')
            print(target, k + min(50, steps - k), errors[-1], flush=True)
        result[str(target)] = dict(rmse=errors, seconds=time.perf_counter()-start,
                                   tensor_device=str(next(model.parameters()).device))
        models.append(model)
    cpu, accelerator = models
    path = RESULTS / f'{backend}.pt'
    accelerator.save(path)
    restored = WorldModel.from_snapshot(torch.load(path, map_location='cpu', weights_only=True))
    result['restored_cpu_rmse'] = restored.error(test)
    result['matched_cpu_rmse'] = cpu.error(test)
    result['device_restore_difference'] = abs(restored.error(test)-accelerator.error(test))
    assert result['device_restore_difference'] < .0001
    assert restored.error(test) < result['initial']
    extra = accelerator.add(accelerator.bases[0], kind='parallel', prototype=[0., 0.], radius=2.)
    accelerator.fit(train, 3, gen(200), names=[extra])
    grown = WorldModel.from_snapshot(accelerator.snapshot())
    result['after_add_rmse'] = grown.error(test)
    assert abs(grown.error(test)-accelerator.error(test)) < .0001
    restored.fit(train, 1, gen(202))
    result['resumed_cpu_rmse'] = restored.error(test)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['directml', 'xpu'], default='directml')
    parser.add_argument('--steps', type=int, default=500)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        data = benchmark(args.backend, args.steps)
    data['warnings'] = [str(w.message) for w in caught]
    print(data)
    (RESULTS / f'{args.backend}.json').write_text(json.dumps(data, indent=2), encoding='utf8')
