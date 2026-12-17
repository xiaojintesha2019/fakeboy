"""Windowed online evolution with independent simulator copies and atomic commits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from physical_model.device_check import device_for
from ..central.experiment import SEEDS, samples
from ..dual.experiment import OUT as DUAL,load_advisor
from ..dual.controller import DualController
from ..differentiation.evolve import load
from ..differentiation.tree import Tree
from ..differentiation.experiment import sample as last_panel
from ..trust.panel import sample as earlier_panel
from ..evaluate import action_stats,make_env,TASKS
from ..moments import describe
from .policy import propose_pool,decide,summarize,replenish,calibrate,response,CAPACITY

OUT = Path(__file__).resolve().parent/'results'
WINDOW = 12
GAINS = (1.,)*3+(.60,)*5+(1.,)*4
ROUNDS = 20


def sample(root,file):
    recent,ep,step = last_panel(root,file)
    older = earlier_panel(root,file)[0]
    forbidden = set(ep[recent])|set(ep[older])
    for group in json.loads((DUAL/'audit.json').read_text()).values():
        forbidden.update(group['episodes'])
    forbidden.update(torch.load(root/'pusht-moments.pt',weights_only=True)['episode'].tolist())
    pool = np.flatnonzero((ep[:-25]==ep[25:]) & ~np.isin(ep[:-25],list(forbidden)))
    draws = np.random.default_rng(37713).choice(pool,800,replace=False)
    _,first = np.unique(ep[draws],return_index=True)
    rows = draws[np.sort(first)[:WINDOW*len(GAINS)]]
    assert len(rows)==WINDOW*len(GAINS) and not set(ep[rows]) & forbidden
    assert np.all(step[rows+25]==step[rows]+25)
    return rows,ep


def identity(model):
    h = hashlib.sha256(repr((model.gates,model.sites,list(model.leaves),model.uniform)).encode())
    for value in model.state_dict().values():
        h.update(value.cpu().numpy().tobytes())
    return h.hexdigest()


def commit(folder,i,record,models):
    final = folder/f'{i:02d}.pt'
    tmp = final.with_suffix('.tmp')
    torch.save(dict(record=record,snapshots={k:m.snapshot() for k,m in models.items()}),tmp)
    tmp.replace(final)


def load_window(folder,i):
    data = torch.load(folder/f'{i:02d}.pt',weights_only=True)
    r = data['record']
    models = {k:Tree.restore(v) for k,v in data['snapshots'].items()}
    if r['index']!=i or any(identity(m)!=k.split(':')[0] for k,m in models.items()):
        raise ValueError('Invalid snapshot')
    return r,models


def tasks(file,rows,ep,i):
    items = []
    for j in range(i*WINDOW,(i+1)*WINDOW):
        row = rows[j]
        frames = describe('pusht',[file['pixels'][row],file['pixels'][row+25]])
        items.append((j,int(row),int(ep[row]),file['state'][row],file['state'][row+25],frames))
    return items


@torch.no_grad()
def execute(model,advisor,items,gain,mu,std,estimate=None):
    controller = DualController(model,advisor)
    trials = []
    for j,row,episode,start,goal,frames in items:
        env = make_env('pusht',start,goal,42+j)
        controller.reset_episode()
        x,g = frames.unbind(0)
        commands,states,blocks,scales = [],[],[],[]
        try:
            for cycle in range(2):
                random = torch.Generator().manual_seed(42+2*j+cycle)
                plan,_ = controller.plan(x,g,random,ROUNDS)
                scales.append(estimate or 1.)
                before = len(blocks)
                for k,a in enumerate(plan):
                    # Scale only the actuator side. The controller never receives this factor.
                    obs,_,done,_,_ = env.step((a*std+mu)*np.float32(gain/scales[-1]))
                    commands.append(a.tolist())
                    states.append(obs['state'].tolist())
                    if (k+1)%5==0:
                        y = describe('pusht',[np.asarray(env.render())])[0]
                        blocks.append(dict(x=x.tolist(),a=plan[k-4:k+1].flatten().tolist(),y=y.tolist()))
                        x = y
                    if done:
                        break
                if estimate is not None:
                    estimate = response(model,blocks[before:],estimate)
                if done:
                    break
        finally:
            env.close()
        trials.append(dict(row=row,episode=episode,n=len(commands),success=bool(done),
                           commands=commands,states=states,blocks=blocks,scales=scales,estimate=estimate))
    return trials


def run(root,seed,backend,limit,output=OUT,fast=False):
    torch.set_num_threads(1)
    folder = (output/'fast' if fast else output)/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    fixed = load(seed,'root')
    active,previous = fixed,None
    advisor = load_advisor(root,seed,backend)
    device,name = device_for(backend)
    data = torch.load(root/'pusht-moments.pt',weights_only=True)
    archive = fixed.examples(*samples(data,slice(500)))
    history,control = [],[]
    energy = CAPACITY
    estimate = reference = 1. if fast else None
    with h5py.File(root/TASKS['pusht']) as file, ThreadPoolExecutor(max_workers=1) as worker:
        rows,ep = sample(root,file)
        mu,std = action_stats(file)
        for i,gain in enumerate(GAINS[:limit]):
            if (folder/f'{i:02d}.pt').exists():
                r,models = load_window(folder,i)
                if (r['names']['active']!=identity(active) or r['energy']['before']!=energy
                    or r.get('estimate')!=estimate
                    or r['seed']!=seed or r['gain']!=gain or r['advisor']!=advisor.fingerprint
                    or r['device']!=name):
                    raise ValueError('Incompatible stream prefix')
            else:
                pending = None
                if history:
                    pending = worker.submit(propose_pool,active,archive,history[-2*WINDOW:],
                                            energy,seed+500*i,device,fast)
                items = tasks(file,rows,ep,i)
                key = identity(active)
                models = {key:active}
                names = {'active':key}
                trials = {key:execute(active,advisor,items,gain,mu,std,estimate)}
                live = trials[key]
                meta = dict(before=energy,costs={},trigger=False)
                candidates = {}
                if pending is not None:
                    candidates,meta = pending.result()
                if previous is not None:
                    candidates['previous'] = previous
                controls = ({'calibrated':fixed} if fast else
                            {'fixed':fixed,'calibrated':calibrate(fixed,control[-WINDOW:])})
                for label,model in {**candidates,**controls}.items():
                    k = identity(model)
                    start_estimate = reference if label=='calibrated' else estimate
                    if start_estimate!=estimate:
                        k += ':reference'
                    names[label] = k
                    if k not in models:
                        models[k] = model
                        trials[k] = execute(model,advisor,items,gain,mu,std,start_estimate)
                stats = {label:summarize(models[k],trials[k],live) for label,k in names.items()}
                winner = decide({k:stats[k] for k in ['active',*candidates]})
                meta['after'] = replenish(meta,live)
                r = dict(index=i,seed=seed,device=name,gain=gain,advisor=advisor.fingerprint,
                         history_end=i*WINDOW,energy=meta,names=names,trials=trials,stats=stats,estimate=estimate,
                         winner=winner,next=names[winner])
                commit(folder,i,r,models)
            history.extend(r['trials'][r['names']['active']])
            control.extend(r['trials'][r['names']['calibrated']])
            if fast:
                estimate = history[-1]['estimate']
                reference = control[-1]['estimate']
            previous = active if r['winner'] not in ('active','previous') else None
            active = models[r['next']]
            energy = r['energy']['after']
            print(seed,i,gain,r['winner'],len(active.leaves),{k:v['hits'] for k,v in r['stats'].items()},flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--seed',choices=SEEDS,type=int,required=True)
    p.add_argument('--backend',choices=('directml','cpu'),default='directml')
    p.add_argument('--limit',type=int,default=len(GAINS))
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--fast',action='store_true')
    args = p.parse_args()
    run(args.root,args.seed,args.backend,args.limit,args.output,args.fast)
