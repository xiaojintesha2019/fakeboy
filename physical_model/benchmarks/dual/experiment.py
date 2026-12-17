"""Train an inverse advisor locally and run the paired Push-T panels."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from physical_model.device_check import device_for
from ..evaluate import evaluate, evaluation_rows
from ..central.holdout import holdout_rows
from ..central.experiment import load_variant, SEEDS
from .controller import DualController, Advisor

OUT = Path(__file__).resolve().parent/'results'
PANELS = {'main':50, 'holdout':100, 'fresh':100}


def rows_for(panel,root,data):
    if panel=='main':
        return evaluation_rows(data)
    holdout, episodes, steps = holdout_rows(root,data)
    if panel=='holdout':
        return holdout, episodes, steps
    if panel!='fresh':
        raise ValueError(panel)
    main = evaluation_rows(data)[0]
    cache = torch.load(root/'pusht-moments.pt',weights_only=True)
    forbidden = np.concatenate([cache['episode'].numpy(),episodes[main],episodes[holdout]])
    pool = np.flatnonzero((episodes[:-25]==episodes[25:]) & ~np.isin(episodes[:-25],forbidden))
    draws = np.random.default_rng(807).choice(pool,500,replace=False)
    _, first = np.unique(episodes[draws],return_index=True)
    rows = np.sort(draws[np.sort(first)[:100]])
    assert len(rows)==100 and not set(episodes[rows]) & set(forbidden)
    assert np.all(steps[rows+25]==steps[rows]+25)
    return rows,episodes,steps


def load_advisor(root, seed, backend):
    torch.manual_seed(seed)
    net = Advisor()
    path = OUT/str(seed)/'advisor.pt'
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        data = torch.load(root/'pusht-moments.pt',weights_only=True)
        device, name = device_for(backend)
        print('training',seed,name,flush=True)
        clips = data['emb']
        net.fit(clips[:500], seed+71, device)
        with torch.no_grad():
            z = clips[600:]
            goal = z[:,5]
            truth = (z[:,1:5,:2]-z[:,None,0,:2])*256
            line = net.time[:,:4]*(goal[:,:2]-z[:,0,:2])[:,None]*256
            pred = net(z[:,0],goal)[:,:4]
            def rmse(est):
                return float((truth-est).square().mean().sqrt())
            stats = dict(straight=rmse(line), learned=rmse(pred))
            print(stats,flush=True)
        temp = path.with_suffix('.tmp')
        torch.save(dict(weights=net.state_dict(),device=name,seed=seed,metrics=stats,
                        train_ids=data['episode'][:500]),temp)
        temp.replace(path)
    ckpt = torch.load(path,weights_only=True)
    assert ckpt['seed']==seed
    net.load_state_dict(ckpt['weights'])
    net.fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    return net.eval()


def target(seed,panel,mode):
    return OUT/str(seed)/f'{panel}-{mode}.json'


def run(root, backend, seeds, panels, modes):
    torch.set_num_threads(1)
    for seed in seeds:
        primary = load_variant(seed,'scheduled')
        advisor = load_advisor(root,seed,backend)
        for panel in panels:
            for mode in modes:
                controller = DualController(primary,advisor,mode)
                path = target(seed,panel,mode)
                stamp = path.with_suffix('.sha256')
                stamp_value = '\n'.join((primary.fingerprint,advisor.fingerprint,
                    hashlib.sha256(Path(__file__).with_name('controller.py').read_bytes()).hexdigest()))
                if path.exists() and stamp.read_text()!=stamp_value:
                    raise ValueError('Checkpoint or controller changed. Use a new results directory.')
                stamp.write_text(stamp_value)
                result = evaluate(root,'pusht','moments-'+mode,30,path,limit=PANELS[panel],
                                  variant=controller,sampler=lambda f: rows_for(panel,root,f))
                print(seed,panel,mode,result['successes'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--backend',choices=['cpu','directml'],default='directml')
    p.add_argument('--seeds',type=int,choices=SEEDS,nargs='+',default=SEEDS)
    p.add_argument('--panels',choices=PANELS,nargs='+',default=list(PANELS))
    p.add_argument('--modes',choices=DualController.MODES,nargs='+',default=['dual','off'])
    args = p.parse_args()
    run(args.root,args.backend,args.seeds,args.panels,args.modes)
