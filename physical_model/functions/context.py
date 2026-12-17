"""Exploratory policy tree. Learn task-dependent portfolios from prior execution feedback."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import h5py
from ..adaptive.audit import paired
from ..coordination.experiment import describe
from .growth import OUT,SEEDS
from ..coordination.train import TASKS
from .scheduler import RECIPES,FunctionalLoop
from .experiment import CONDITIONS,draw,write

NAMES = list(RECIPES)
FEATURES = ['reach','push','turn','separation','approach','conflict']


def context(state,goal):
    # Measured geometry only. The label of the test condition is deliberately absent.
    p,b,r = ((goal-state)*256).view(3,2)
    relative = (state[2:4]-state[:2])*256
    def cos(x,y):
        return float(x@y/(x.norm()*y.norm()).clamp_min(1e-6))
    return [float(p.norm()),float(b.norm()),float(r.norm()),float(relative.norm()),
            cos(relative,p),cos(p,b)]


def reward(t):
    return float(t['success'])-.001*len(t['actions'])-.01*t['samples']/6000


def grow(x,returns,depth=0):
    # Each row contains matched outcomes for all proposals on one development task.
    total=returns.sum(0)
    winner=int(total.argmax())
    node=dict(count=len(x),recipe=NAMES[winner],margin=round(float(total[winner]-total[0]),4))
    if depth==2 or len(x)<24:
        return node
    best=.80
    boundary=None
    for axis,v in enumerate(x.T):
        for cut in np.quantile(v,[.25,.5,.75]):
            left=v<cut
            if min(int(left.sum()),int((~left).sum()))<10:
                continue
            benefit=returns[left].sum(0).max()+returns[~left].sum(0).max()-total.max()
            if benefit>best:
                best=benefit
                boundary=(axis,float(cut),left)
    if boundary is not None:
        axis,cut,left=boundary
        node.update(feature=FEATURES[axis],cut=cut,benefit=float(best),
                    low=grow(x[left],returns[left],depth+1),high=grow(x[~left],returns[~left],depth+1))
    return node


def route(tree,feature):
    while 'feature' in tree:
        tree=tree['low' if feature[FEATURES.index(tree['feature'])]<tree['cut'] else 'high']
    return tree['recipe']


def controller(bundle,bank,tree,state,goal):
    return FunctionalLoop(bundle,bank,route(tree,context(state,goal)))


def fit(folder,features):
    # Only accept-* files can supply supervision here.
    records=[]
    for case in ('short','long'):
        scores=[]
        for name in NAMES:
            trials=json.loads((folder/f'accept-{case}-{name}.json').read_text())
            scores.append([reward(t)-.001*len(RECIPES[name]) for t in trials])
        records.extend(np.asarray(scores).T)
    return grow(np.asarray(features),np.asarray(records))


def run(root,out):
    def inputs(f,items,lag):
        pairs=[]
        for t in items:
            r=t['row']
            pairs.append(context(*describe('pusht',f['pixels'][[r,r+lag]])))
        return pairs
    with h5py.File(root/TASKS['pusht']) as f:
        tasks=draw(f)
        calibration=inputs(f,tasks['accept'],25)+inputs(f,tasks['accept'],50)
        trees={seed:fit(out/str(seed),calibration) for seed in SEEDS}
        write(out/'routes.json',trees)
        test={lag:inputs(f,tasks['test'],lag) for lag in (25,50)}
    result={}
    groups=np.array([t['group'] for t in tasks['test']])
    for case,(lag,_) in CONDITIONS.items():
        actual,baseline,choices=[],[],[]
        for seed in SEEDS:
            # Select using the goal image first. No simulator rollouts are added.
            actions=[route(trees[seed],feature) for feature in test[lag]]
            logs={name:json.loads((out/str(seed)/f'test-{case}-{name}.json').read_text()) for name in NAMES}
            choices.append(actions)
            actual.append([int(logs[m][i]['success']) for i,m in enumerate(actions)])
            baseline.append([int(r['success']) for r in logs['base']])
        a,b=np.array(actual),np.array(baseline)
        result[case]=dict(hits=a.sum(1).tolist(),selected=choices,paired=paired(a,b,groups))
        print(case,result[case]['hits'],result[case]['paired'])
    write(out/'context.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    run(args.root,args.out)
