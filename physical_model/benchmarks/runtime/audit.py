"""Replay the observed stream, independent controls and all prospectively tested proposals."""
import argparse
from pathlib import Path
import json
import h5py
import numpy as np
import torch

from ..evaluate import TASKS,action_stats,make_env
from ..moments import describe
from .stream import OUT,GAINS,WINDOW,sample,tasks,identity,load,load_window,load_advisor
from .policy import decide,summarize,replenish,CAPACITY,response,calibrate


def replay(model,trials,items,mu,std,gain,estimate):
    for trial,task in zip(trials,items,strict=True):
        j,row,ep,start,goal,frames = task
        assert (trial['episode'],trial['row'])==(ep,row)
        actions = np.array(trial['commands'],dtype='f')
        assert len(actions)==trial['n']==len(trial['states'])<=50
        env = make_env('pusht',start,goal,42+j)
        x = frames[0]
        states = []
        blocks = []
        try:
            for k,a in enumerate(actions):
                if k%25==0:
                    cycle = []
                    scale = estimate or 1.
                    assert trial.get('scales',[1.,1.])[k//25]==scale
                obs,_,done,_,_ = env.step((a*std+mu)*np.float32(gain/scale))
                states.append(obs['state'])
                if (k+1)%5==0:
                    y = describe('pusht',[np.asarray(env.render())])[0]
                    cycle.append(dict(x=x.tolist(),y=y.tolist(),a=actions[k-4:k+1].flatten().tolist()))
                    blocks.append(cycle[-1])
                    x = y
                if estimate is not None and (done or (k+1)%25==0):
                    estimate = response(model,cycle,estimate)
                if done:
                    break
        finally:
            env.close()
        assert blocks==trial['blocks']
        assert bool(done)==trial['success'] and (done or len(states)==50)
        assert estimate==trial.get('estimate')
        np.testing.assert_allclose(states,trial['states'],rtol=1e-6,atol=1e-5)
    return estimate


def run(root,seed,output=OUT):
    torch.set_num_threads(1)
    fixed = load(seed,'root')
    advisor = load_advisor(root,seed,'directml')
    reports = {}
    with h5py.File(root/TASKS['pusht']) as f:
        rows,ep = sample(root,f)
        mu,std = action_stats(f)
        for fast in (False,True):
            folder = (output/'fast' if fast else output)/str(seed)
            energy,active,previous = CAPACITY,identity(fixed),None
            live_history,controls = [],[]
            estimate = ref = 1. if fast else None
            log = []
            for i,gain in enumerate(GAINS):
                items = tasks(f,rows,ep,i)
                r,models = load_window(folder,i)
                names = r['names']
                assert r['seed']==seed and r['gain']==gain and r['advisor']==advisor.fingerprint
                assert r['history_end']==len(live_history)==i*WINDOW
                assert r['energy']['before']==energy and r.get('estimate')==estimate
                assert names['active']==active and names.get('previous')==previous
                assert r['energy'].get('examples',0)==sum(len(t['blocks']) for t in live_history[-2*WINDOW:])
                assert set(names.values())==set(models)==set(r['trials'])
                if not fast:
                    assert names['fixed']==identity(fixed)
                    assert names['calibrated']==identity(calibrate(fixed,controls[-WINDOW:]))
                else:
                    assert names['calibrated'].split(':')[0]==identity(fixed)
                live = r['trials'][active]
                estimates = {}
                for k,m in models.items():
                    estimates[k] = replay(m,r['trials'][k],items,mu,std,gain,
                        ref if k==names['calibrated'] else estimate)
                estimate,ref = estimates[active],estimates[names['calibrated']]
                scores = {k:summarize(models[v],r['trials'][v],live) for k,v in names.items()}
                assert scores==r['stats']
                winner = decide({k:v for k,v in scores.items() if k not in ('fixed','calibrated')})
                assert winner==r['winner'] and names[winner]==r['next']
                energy = replenish(r['energy'],live)
                assert energy==r['energy']['after'] and energy>=0
                previous = active if winner not in ('active','previous') else None
                active = names[winner]
                live_history.extend(live)
                controls.extend(r['trials'][names['calibrated']])
                log.append(dict(index=i,gain=gain,winner=winner,energy=r['energy'],stats=scores,
                    start=r.get('estimate'),end=estimate,leaves=len(models[active].leaves),
                    checked=len(models)*WINDOW,actual=[t['success'] for t in live]))
            reports['fast' if fast else 'slow'] = log
            print(seed,fast,sum(t['success'] for t in live_history),sum(t['success'] for t in controls),flush=True)
    (output/str(seed)/'audit.json').write_text(json.dumps(reports,indent=2,allow_nan=False))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--seed',type=int,required=True)
    args = p.parse_args()
    run(args.root,args.seed)
