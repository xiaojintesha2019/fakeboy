"""Train audit models from scratch. Only images reach the control path."""
import copy
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

from .panel import OUT, sha, save, TASKS, make_env
from physical_model.benchmarks.evaluate import cem
from physical_model.benchmarks.upstream import lewm, encode, predict_official
from physical_model.benchmarks.moments import describe
from physical_model.benchmarks.central.experiment import samples, SEEDS
from physical_model.benchmarks.central.specialists import SpecialistSystem
from physical_model.benchmarks.dual.controller import DualController, Advisor
from physical_model.benchmarks.differentiation import evolve as ev

BLOCKS = dict(tree=['evolved','matched'],manual=['dual','off','pooled','direct','line','swap','wrong'],
              leak=['full'],external=['lewm'],null=['zero'])
LONG = {'dual','evolved','matched','direct','line','zero'}
SMALL = {'swap':50,'wrong':50,'lewm':20}


def train(root, f, panel, seed, block):
    if block=='external':
        return {'lewm':lewm(root,'pusht')}
    if block=='null':
        return {'zero':None}
    src = torch.load(root/'pusht-moments.pt',weights_only=True)
    n = 600 if block=='tree' else 500
    rows = src['row'][:n].numpy()
    mu,std = np.array(panel['full_stats' if block=='leak' else 'train_stats'],dtype='f')
    raw = np.stack([f['action'][r:r+50] for r in rows])
    data = dict(action=torch.from_numpy(((raw-mu)/std).reshape(n,10,10)),emb=src['emb'][:n])
    torch.manual_seed(seed)
    advisor = Advisor()
    advisor.fit(data['emb'][:500],seed+71,'cpu')
    torch.manual_seed(seed)
    inputs = samples(data,slice(500))
    if block=='tree':
        base = ev.Tree()
        base.fit_motor(*inputs)
        x,y = base.examples(*inputs)
        ev.local_fit(base.leaves['r'],(x,y),ev.robust,ev.BASE,seed,'cpu')
        evolved,_,log = ev.evolve(base,inputs,data,seed,'cpu')
        matched = copy.deepcopy(base)
        for i in range(log['used']):
            ev.local_fit(matched.leaves['r'],(x,y),ev.robust,ev.LOCAL,seed+10000+i,'cpu')
        log.update(tree=ev.record(evolved),updates=ev.BASE+ev.LOCAL*log['used'])
        save(OUT/f'tree-{seed}.json',log)
        return {k:DualController(m,advisor).eval() for k,m in [('evolved',evolved),('matched',matched)]}
    model = SpecialistSystem()
    model.learn(*inputs,seed,'cpu')
    pooled = copy.deepcopy(model)
    pooled.mode = 'pooled'
    return {k:DualController(pooled if k=='pooled' else model, advisor,
                             'off' if k=='off' else 'dual').eval() for k in BLOCKS[block]}


@torch.no_grad()
def trial(f, tasks, i, name, model, stats):
    r,lag = tasks[i]['row'],tasks[i]['lag']
    target = tasks[(i+1)%50]['row']+25 if name=='wrong' else r+lag
    env = make_env('pusht', f['state'][r], f['state'][r+lag],42+i)
    missing = []
    def observe(img):
        if name=='lewm':
            return encode(model,img)
        return describe('pusht',img[...,::-1] if name=='swap' else img,missing)
    if name!='zero':
        z,g = observe(np.stack([f['pixels'][r],f['pixels'][target]])).unbind(0)
        if name!='lewm':
            model.reset_episode()
    mu,std = stats
    actions = []
    for cycle in range(2):
        rng = torch.Generator().manual_seed(42+2*i+cycle)
        if name=='zero':
            plan = np.zeros((25,2),dtype='f')
        elif name=='lewm':
            def cost(a):
                pred = predict_official(model,z[None],a[None])[0,:,-1]
                return (pred-g).square().sum(-1)
            plan = cem(cost,rng,30)*std+mu
        elif name in ('line','direct'):
            a = model.advisor.propose(z,g,model.inverse,model.primary.motor.bias,
                                      torch.zeros_like(z),linear=name=='line')
            plan = a.reshape(25,2).numpy()*std+mu
        else:
            plan = model.plan(z,g,rng,30)[0]*std+mu
        assert np.isfinite(plan).all()
        for a in plan:
            _,_,done,_,_ = env.step(a)
            actions.append(a.tolist())
            if done:
                break
        if done:
            break
        if cycle==0 and name!='zero':
            z = observe(np.asarray(env.render())[None])[0]
    env.close()
    return dict(i=i,row=r,success=bool(done),actions=actions,missing=missing)


def run(root, block, seed):
    assert block in BLOCKS and (seed==0 if block in ('external','null') else seed in SEEDS)
    torch.set_num_threads(5 if block=='external' else 1)
    panel = json.loads((OUT/'panel.json').read_text())
    for k,v in panel['source'].items():
        assert sha(Path(k))==v,k
    for k,v in panel['files'].items():
        assert sha(root/k)==v
    stats = np.array(panel['full_stats' if block in ('external','leak') else 'train_stats'],dtype='f')
    with h5py.File(root/TASKS['pusht']) as f:
        models = train(root,f,panel,seed,block)
        for name, model in models.items():
            path = OUT/f'{name}-{seed}.jsonl'
            tasks = panel['tasks']
            n = SMALL.get(name,260 if name in LONG else 200)
            prev = path.read_text().splitlines() if path.exists() else []
            assert [json.loads(s)['row'] for s in prev]==[t['row'] for t in tasks[:len(prev)]]
            with path.open('a', encoding='utf8') as out:
                for i in range(len(prev),n):
                    record = trial(f,tasks,i,name,model,stats)
                    print(json.dumps(record,allow_nan=False),file=out,flush=True)
                    if (i+1)%25==0 or name=='lewm':
                        print(seed,name,i+1,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
