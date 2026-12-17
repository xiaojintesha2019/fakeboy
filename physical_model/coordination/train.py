"""Local training, with pose-group isolation inherited from the integrity audit."""
import argparse
import hashlib
import json
from pathlib import Path
import h5py
import torch
import numpy as np
from ..device_check import device_for
from ..benchmarks.evaluate import TASKS
from ..benchmarks.dual.controller import Advisor
from ..benchmarks.central.experiment import SEEDS
from .growth import grow

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
AUDIT = HERE.parents[1]/'review/audit/results'


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def splits(root):
    design = json.loads((AUDIT/'grouped/design.json').read_text())
    panel = json.loads((AUDIT/'panel.json').read_text())
    path = root/'pusht-moments.pt'
    assert digest(path)==panel['files'][path.name]
    data = torch.load(path,weights_only=True)
    ix = design['splits']['train']['index']+design['splits']['valid']['index']
    ids = data['episode'][ix].numpy()
    families = np.asarray(design['groups'])[ids]
    assert len(set(ids))==360 and not set(families[:300])&set(families[300:])
    assert not set(families)&{t['group'] for t in design['tasks']}
    starts = data['row'][ix].tolist()
    with h5py.File(root/TASKS['pusht']) as f:
        actions = np.stack([f['action'][r:r+50] for r in starts])
        for e,r in zip(ids,starts):
            assert e==f['episode_idx'][r]==f['episode_idx'][r+50]
    raw = actions[:300].reshape(-1,2).astype('d')
    scale = np.array([raw.mean(0),raw.std(0)],dtype='f')
    a = torch.from_numpy(((actions-scale[0])/scale[1]).reshape(-1,10,10))
    assert torch.isfinite(a).all()
    def part(sl):
        return dict(emb=data['emb'][ix][sl],action=a[sl])
    return part(slice(300)),part(slice(300,None)),scale,ids


def run(root,seed,backend,output):
    torch.set_num_threads(1)
    folder = output/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'weights.pt').exists():
        raise FileExistsError('Choose another --out for retraining')
    device,name = device_for(backend)
    train,valid,scale,ids = splits(root)
    models,log = grow(train,valid,seed,device)
    torch.manual_seed(seed)
    advisor = Advisor()
    advisor.fit(train['emb'],seed+71,device)
    models.update(seed=seed,stats=torch.from_numpy(scale),ids=torch.tensor(ids),advisor=advisor.state_dict())
    torch.save(models,folder/'weights.pt')
    log.update(seed=seed,device=name,stats=scale.tolist(),checksum=digest(folder/'weights.pt'),
               source={f:digest(HERE/f) for f in ('network.py','growth.py','train.py')})
    (folder/'growth.json').write_text(json.dumps(log,indent=2,allow_nan=False))
    print(seed,name,log['topology'],log['linked'],log['updates'],log['selected'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--backend',choices=['directml','cpu'],default='directml')
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    args = p.parse_args()
    for seed in args.seeds:
        run(args.root,seed,args.backend,args.out)
