"""Use actual task feedback to admit a coalition, then lock it before the test."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import h5py
from ..adaptive.trials import panels as old_panels, execute
from ..coordination.experiment import load
from ..coordination.train import SEEDS, TASKS, digest
from .growth import HERE, BASE, OUT, restore
from .scheduler import FunctionalLoop, RECIPES

CONDITIONS = {'short':(25,1.),'long':(50,1.),'weak':(25,.6)}


def draw(f):
    from ..coordination.train import AUDIT
    previous = old_panels(f)
    historical = json.loads((AUDIT/'panel.json').read_text())
    grouped = json.loads((AUDIT/'grouped/design.json').read_text())
    exclude = set(sum(historical['groups'].values(),[]))
    for tasks in [previous['test'],previous['stream'],grouped['tasks'],
                  json.loads((BASE/'11/protocol.json').read_text())['tasks']]:
        exclude.update(t['episode'] for t in tasks)
    families = np.asarray(grouped['groups'])
    starts = np.flatnonzero(f['step_idx'][:].ravel()==0)
    sizes = np.diff(np.r_[starts,len(f['state'])])
    rng = np.random.default_rng(718093)
    panels = {}
    for split,source,n in [('accept','stream',30),('test','test',60)]:
        tasks = []
        for old in previous[source][:n]:
            g = old['group']
            pool = [e for e in np.flatnonzero((families==g)&(sizes>=51)) if e not in exclude]
            e = int(rng.choice(pool))
            exclude.add(e)
            row = int(starts[e]+rng.integers(sizes[e]-50))
            assert f['episode_idx'][row]==f['episode_idx'][row+50]==e
            tasks.append(dict(episode=e,row=row,group=g))
        panels[split]=tasks
    assert not {t['group'] for t in panels['accept']}&{t['group'] for t in panels['test']}
    return panels


def choose(results):
    summary = {}
    for name in RECIPES:
        a,b = (results[k][name] for k in ('short','long'))
        summary[name] = dict(short=sum(t['success'] for t in a),long=sum(t['success'] for t in b),
                             steps=sum(len(t['actions']) for t in a+b))
    pool = [k for k,v in summary.items() if v['short']>=summary['base']['short']-1]
    best = max(pool,key=lambda k:(summary[k]['short']+summary[k]['long'],-len(RECIPES[k]),-summary[k]['steps']))
    return dict(chosen=best,scores=summary)


def write(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)


def run(root,seed,out):
    torch.set_num_threads(1)
    folder = out/str(seed)
    bundle = load(BASE/str(seed),seed)
    units = restore(folder,seed)
    with h5py.File(root/TASKS['pusht']) as f:
        tasks = draw(f)
        stamp = dict(seed=seed,tasks=tasks,bank=digest(folder/'bank.pt'),
                     code={s:digest(HERE/s) for s in ('experiment.py','protocol.md','scheduler.py','growth.py')})
        marker = folder/'manifest.json'
        if marker.exists():
            assert json.loads(marker.read_text())==stamp
        else:
            write(marker,stamp)
        for split,items in tasks.items():
            recorded = {}
            for case,(lag,gain) in CONDITIONS.items():
                if split=='accept' and case=='weak':
                    continue
                examples = [(f['state'][r],f['state'][r+lag],f['pixels'][[r,r+lag]]) for r in (t['row'] for t in items)]
                recorded[case]={}
                for name in [*RECIPES]+(['open'] if split=='test' else []):
                    target = folder/f'{split}-{case}-{name}.json'
                    if target.exists():
                        trials = json.loads(target.read_text())
                        assert len(trials)==len(items)
                    else:
                        loop = FunctionalLoop(bundle,units,'full' if name=='open' else name,feedback=name!='open')
                        trials = []
                        for i,item in enumerate(examples):
                            trial = execute(loop,item,i,gain,'fixed')
                            trial['goal']=loop.events[0]
                            trials.append(trial)
                        write(target,trials)
                    recorded[case][name]=trials
                print(seed,split,case,'done',flush=True)
            if split=='accept':
                decision=choose(recorded)
                path=folder/'decision.json'
                if path.exists():
                    assert json.loads(path.read_text())==decision
                else:
                    write(path,decision)
                print(seed,decision,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    run(args.root,args.seed,args.out)
