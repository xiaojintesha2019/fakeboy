"""Blind role tests: compare every expert on each inferred region, including cross-routing."""
import argparse
import json
from pathlib import Path
import torch
from ..central.experiment import samples, SEEDS
from .evolve import OUT,load,propose


@torch.no_grad()
def diagnose(data,seed):
    base = load(seed,'root')
    x,y = base.examples(*samples(data,slice(500)))
    gen = torch.Generator().manual_seed(381)
    resampled = []
    for _ in range(100):
        idx = torch.randint(500,(500,),generator=gen)
        take = (idx[:,None]*10+torch.arange(10)).flatten()
        choices = propose(base,x[take],y[take])
        if choices:
            p = choices[0]
            resampled.append([p['axis'],p['threshold']])
    tree = load(seed,'evolved')
    matched = load(seed,'matched')
    x,y = tree.examples(*samples(data,slice(600,None)))
    w = tree.routing(x)
    names = list(tree.leaves)
    duty = torch.cat([w[k] for k in names],1)
    region = duty.argmax(1)
    predictions = {k:tree.leaves[k](x) for k in names}
    predictions.update(root=base.predict(x),evolved=tree.predict(x),matched=matched.predict(x))
    out = []
    for i,key in enumerate(names):
        mask = region==i
        if not mask.any():
            continue
        loss = {name:float((v[mask]-y[mask]).square().mean(1).sqrt().mean())
                for name,v in predictions.items()}
        out.append(dict(key=key,n=int(mask.sum()),mean_displacement=float(y[mask,:2].norm(dim=1).mean()*20),
                        mean_turn=float(y[mask,2].abs().mean()*45/torch.pi),
                        mean_weight=float(duty[mask,i].mean()),error=loss))
    print(seed,out,flush=True)
    record = dict(regions=out,resampled=resampled,
                  parameters={m:sum(p.numel() for p in net.parameters())
                              for m,net in [('root',base),('evolved',tree)]})
    (OUT/str(seed)/'roles.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    if seed==11:
        raw = dict(features=x.tolist(),observed=y.tolist(),
                   predictions={k:v.tolist() for k,v in predictions.items()},weights=duty.tolist())
        (OUT/'points.json').write_text(json.dumps(raw,allow_nan=False))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    cache = torch.load(args.root/'pusht-moments.pt',weights_only=True)
    for seed in SEEDS:
        diagnose(cache,seed)
