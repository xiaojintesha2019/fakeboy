"""Re-run raw commands in SWM and bootstrap the paired differences by family."""
import argparse
import json
from pathlib import Path
import numpy as np
import h5py
from .experiment import sample, load, MODES, GAINS, ROUNDS, make_env
from .train import HERE, OUT, SEEDS, TASKS, digest, splits


def compare(x,y):
    diff = (x-y).mean(0)*100
    values = np.random.default_rng(5121).choice(diff,(20000,len(diff))).mean(1)
    return dict(pp=round(float(diff.mean()),3),ci=np.quantile(values,[.025,.975]).round(3).tolist(),
                win=int((diff>0).sum()),loss=int((diff<0).sum()))


def replay(f,tasks,path,gain,mode):
    trials = [json.loads(l) for l in path.read_text().splitlines()]
    assert len(trials)==len(tasks)
    for i,(t,r) in enumerate(zip(tasks,trials)):
        actions = np.array(r['actions'],dtype='f')
        assert r['i']==i and 1<=len(actions)<=50 and abs(actions).max()<=1
        assert len(r['trace'])==len(actions)//5
        env = make_env('pusht',f['state'][t['row']],f['state'][t['row']+25],42+i)
        try:
            for j,a in enumerate(actions):
                _,_,done,_,_ = env.step(a*np.float32(gain))
                assert not done or j+1==len(actions)
            assert bool(done)==r['success'] and (done or len(actions)==50)
        finally:
            env.close()
        level = 1.
        for block in r['trace']:
            assert level==block['before']
            level = block['gain']
            assert .4499<=level<=1.6501
            if mode=='no_motor':
                assert level==1.
            if not block['valid']:
                continue
            for key in ['weights','after']:
                w = np.array(block[key])
                assert np.all(w>=0) and w.shape[0]==2 and np.allclose(w.sum(1),1.)
            if mode=='no_credit':
                assert not np.any(block['credit'])
    return trials


def audit(root,out):
    _,_,stats,ids = splits(root)
    with h5py.File(root/TASKS['pusht']) as f:
        tasks = sample(f)
        result = dict(tasks=len(tasks),rounds=ROUNDS,replayed=0,conditions={})
        for gain in GAINS:
            data = {}
            methods = {}
            for mode in MODES:
                records = []
                for seed in SEEDS:
                    folder = out/str(seed)
                    ck = load(folder,seed)
                    assert np.array_equal(ck['ids'].numpy(),ids)
                    assert np.array_equal(ck['stats'].numpy(),stats)
                    p = json.loads((folder/'protocol.json').read_text())
                    assert p['tasks']==tasks and p['rounds']==ROUNDS and p['weights']==digest(folder/'weights.pt')
                    assert all(digest(HERE/name)==h for name,h in p['code'].items())
                    trials = replay(f,tasks,folder/f'{mode}-{gain}.jsonl',gain,mode)
                    result['replayed']+=len(trials)
                    records.append(trials)
                data[mode] = np.array([[int(t['success']) for t in run] for run in records])
                terminal = [t['trace'][-1]['gain'] if t['trace'] else 1. for run in records for t in run]
                methods[mode] = dict(success=data[mode].sum(1).tolist(),pct=round(float(data[mode].mean()*100),3),
                    changed=sum(v!=1 for v in terminal),median_gain=float(np.median(terminal)),
                    replanned=sum(len(t['actions'])>25 for run in records for t in run))
            pairs = {key:compare(data['complete'],v) for key,v in data.items() if key!='complete'}
            result['conditions'][str(gain)] = dict(methods=methods,complete_minus=pairs)
    (out/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    args = p.parse_args()
    audit(args.root,args.out)
