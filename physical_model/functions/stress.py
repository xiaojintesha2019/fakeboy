"""Separate directional drift experiment on unused episodes; no changes to main protocol."""
import argparse
from unittest.mock import patch
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from ..coordination.train import SEEDS, TASKS, AUDIT, digest
from ..coordination.experiment import make_env
from ..adaptive.trials import execute,item
from ..adaptive.audit import paired
from .experiment import draw,write,load,BASE,OUT
from .response import ResponseLoop
from .scheduler import FunctionalLoop

CONDITIONS={'normal':np.eye(2),'weak':np.eye(2)*.6,'axis':np.diag([.45,1.]),
            'turn':.8*np.array([[3**.5/2,-.5],[.5,3**.5/2]])}
MODES={'base':(),'axis':('axis',),'adaptive':('axis','turn')}


def sample(f):
    earlier=draw(f)
    blocked={t['episode'] for tasks in earlier.values() for t in tasks}
    from ..adaptive.trials import panels
    from ..coordination.train import OUT as previous
    groups=json.loads((AUDIT/'grouped/design.json').read_text())
    excluded=json.loads((AUDIT/'panel.json').read_text())['groups']
    blocked.update(sum(excluded.values(),[]))
    tasks=groups['tasks']+json.loads((previous/'11/protocol.json').read_text())['tasks']
    blocked.update(t['episode'] for t in tasks)
    for tasks in panels(f).values():
        blocked.update(t['episode'] for t in tasks)
    starts=np.flatnonzero(f['step_idx'][:].ravel()==0)
    lengths=np.diff(np.r_[starts,len(f['state'])])
    rng=np.random.default_rng(100908)
    fam=np.array(groups['groups'])
    result=[]
    for g in sorted({t['group'] for t in earlier['test']}):
        pool=[e for e in np.flatnonzero((fam==g)&(lengths>=26)) if e not in blocked]
        e=int(rng.choice(pool))
        r=int(starts[e]+rng.integers(lengths[e]-25))
        assert f['episode_idx'][r]==f['episode_idx'][r+25]==e
        result.append(dict(group=g,row=r,episode=e))
    assert len(result)==30
    return result


class Actuator:
    """Transform commands only at the simulator boundary, never in the controller."""
    def __init__(self,env,matrix):
        self.env=env
        self.matrix=matrix

    def step(self,a):
        return self.env.step((self.matrix@a).clip(-1,1))

    def close(self):
        self.env.close()

    def render(self):
        return self.env.render()


@torch.no_grad()
def run(root,out,seed):
    folder=out/str(seed)
    torch.set_num_threads(1)
    bundle=load(BASE/str(seed),seed)
    with h5py.File(root/TASKS['pusht']) as f:
        tasks=sample(f)
        items=[item(f,t) for t in tasks]
    stamp=dict(tasks=tasks,code=digest(Path(__file__)),controller=digest(Path(__file__).with_name('response.py')))
    if (folder/'stress.json').exists():
        assert json.loads((folder/'stress.json').read_text())==stamp
    else:
        write(folder/'stress.json',stamp)
    for case,matrix in CONDITIONS.items():
        def factory(*args):
            return Actuator(make_env(*args),matrix.astype('f'))
        for mode,ports in MODES.items():
            path=folder/f'drift-{case}-{mode}.json'
            if path.exists():
                continue
            loop=ResponseLoop(bundle,ports) if ports else FunctionalLoop(bundle,{},'base')
            # Each seed runs in a separate process. Only the simulator receives the map.
            with patch('physical_model.adaptive.trials.make_env',factory):
                records=[execute(loop,t,i,1.,'fixed') for i,t in enumerate(items)]
            write(path,records)
        print(seed,case,'complete',flush=True)


def summary(root,out):
    result={}
    with h5py.File(root/TASKS['pusht']) as f:
        tasks=sample(f)
        for case,matrix in CONDITIONS.items():
            stats,arrays={},{}
            for mode in MODES:
                scores=[]
                counts={'axis':0,'turn':0}
                for seed in SEEDS:
                    folder=out/str(seed)
                    marker=json.loads((folder/'stress.json').read_text())
                    assert marker['tasks']==tasks and marker['code']==digest(Path(__file__))
                    assert marker['controller']==digest(Path(__file__).with_name('response.py'))
                    records=json.loads((folder/f'drift-{case}-{mode}.json').read_text())
                    assert len(records)==len(tasks)
                    for i,(t,r) in enumerate(zip(tasks,records)):
                        row=t['row']
                        env=Actuator(make_env('pusht',f['state'][row],f['state'][row+25],42+i),matrix.astype('f'))
                        a=np.array(r['actions'],dtype='f')
                        assert r['index']==i and abs(a).max()<=1 and 0<len(a)<=50
                        for j,cmd in enumerate(a):
                            _,_,done,_,_=env.step(cmd)
                            assert not done or j==len(a)-1
                        assert bool(done)==r['success'] and (done or len(a)==50)
                        env.close()
                        for role in counts:
                            counts[role]+=int(any(b.get('used')==role for b in r['trace']))
                    scores.append([int(t['success']) for t in records])
                a=arrays[mode]=np.array(scores)
                stats[mode]=dict(hits=a.sum(1).tolist(),pct=round(float(a.mean()*100),2),used=counts)
            result[case]=dict(stats=stats,paired=paired(arrays['adaptive'],arrays['base'],np.arange(30)))
            print(case,result[case])
    write(out/'stress-audit.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    if args.seed:
        run(args.root,args.out,args.seed)
    else:
        summary(args.root,args.out)
