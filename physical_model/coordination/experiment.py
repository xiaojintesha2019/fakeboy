"""Paired evaluation on one new episode per held-out pose family."""
import argparse
import json
from pathlib import Path
import h5py
import torch
import numpy as np
from ..benchmarks.evaluate import make_env, TASKS
from ..benchmarks.moments import describe
from ..benchmarks.dual.controller import Advisor
from .network import Assembly
from .control import DriveLoop
from .train import OUT, AUDIT, HERE, SEEDS, digest

MODES = ('complete','single','tree','no_credit','no_motor')
GAINS = (1.,.6)
ROUNDS = 20


def sample(file):
    past = json.loads((AUDIT/'panel.json').read_text())
    reserved = json.loads((AUDIT/'grouped/design.json').read_text())
    exclude = set(sum(past['groups'].values(),[]))|{t['episode'] for t in reserved['tasks']}
    starts = np.flatnonzero(file['step_idx'][:].ravel()==0)
    lengths = np.diff(np.r_[starts,len(file['state'])])
    assert np.array_equal(file['episode_idx'][:].ravel()[starts],np.arange(len(starts)))
    _,fam = np.unique(file['state'][:][starts,:5],axis=0,return_inverse=True)
    fam = fam.ravel()
    assert fam.tolist()==reserved['groups']
    rng = np.random.default_rng(699041)
    panel = []
    for task in reserved['tasks']:
        g = task['group']
        choices = [int(e) for e in np.flatnonzero((fam==g)&(lengths>=26)) if e not in exclude]
        e = int(rng.choice(choices))
        r = int(starts[e]+rng.integers(lengths[e]-25))
        assert file['episode_idx'][r]==file['episode_idx'][r+25]==e
        panel.append(dict(group=g,episode=e,row=r))
    assert len(set(t['group'] for t in panel))==len(panel)==60
    return panel


def load(folder,seed):
    report = json.loads((folder/'growth.json').read_text())
    assert report['checksum']==digest(folder/'weights.pt')
    assert all(digest(HERE/k)==v for k,v in report['source'].items())
    model = torch.load(folder/'weights.pt',weights_only=True)
    assert model['seed']==seed
    return model


def control(bundle,mode):
    assert mode in MODES
    advisor = Advisor()
    advisor.load_state_dict(bundle['advisor'])
    net = Assembly.restore(bundle['single'] if mode=='single' else bundle['versions'][-1])
    if mode=='tree':
        net.linked = False
    return DriveLoop(net,advisor,bundle['stats'],calibrate=mode!='no_motor',credit=mode!='no_credit')


@torch.no_grad()
def execute(loop,item,i,gain):
    initial,goal,images = item
    env = make_env('pusht',initial.copy(),goal.copy(),42+i)
    loop.reset()
    missing = []
    x,g = describe('pusht',images,missing)
    valid = not missing
    actions,trace = [],[]
    try:
        for cycle in range(2):
            random = torch.Generator().manual_seed(42+2*i+cycle)
            blocks = loop.plan(x,g,random,ROUNDS)
            for block in blocks:
                sent = loop.issue(x,block,valid).numpy()
                completed = 0
                for a in sent:
                    _,_,done,_,_ = env.step(a*np.float32(gain))
                    actions.append(a.tolist())
                    completed += 1
                    if done:
                        break
                if completed==5:
                    missing = []
                    x = describe('pusht',[np.asarray(env.render())],missing)[0]
                    valid = not missing
                    trace.append(loop.complete(x,valid))
                if done:
                    break
            if done:
                break
    finally:
        env.close()
    return dict(i=i,success=bool(done),actions=actions,trace=trace)


def run(root,out,seed):
    torch.set_num_threads(1)
    folder = out/str(seed)
    bundle = load(folder,seed)
    with h5py.File(root/TASKS['pusht']) as f:
        tasks = sample(f)
        family = json.loads((AUDIT/'grouped/design.json').read_text())['groups']
        assert not set(np.asarray(family)[bundle['ids'].numpy()]) & {t['group'] for t in tasks}
        items = [(f['state'][r],f['state'][r+25],f['pixels'][[r,r+25]]) for r in [t['row'] for t in tasks]]
    protocol = dict(seed=seed,rounds=ROUNDS,tasks=tasks,modes=list(MODES),gains=list(GAINS),
                    weights=digest(folder/'weights.pt'),
                    code={p:digest(HERE/p) for p in ['network.py','control.py','experiment.py']})
    stamp = folder/'protocol.json'
    if stamp.exists():
        assert json.loads(stamp.read_text())==protocol
    else:
        stamp.write_text(json.dumps(protocol,indent=2))
    for mode in MODES:
        loop = control(bundle,mode)
        for gain in GAINS:
            path = folder/f'{mode}-{gain}.jsonl'
            old = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
            assert [r['i'] for r in old]==list(range(len(old))) and len(old)<=len(tasks)
            with path.open('a') as stream:
                for i in range(len(old),len(tasks)):
                    result = execute(loop,items[i],i,gain)
                    print(json.dumps(result,allow_nan=False),file=stream,flush=True)
            print(seed,mode,gain,'done',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('--out',type=Path,default=OUT)
    args = p.parse_args()
    run(args.root,args.out,args.seed)
