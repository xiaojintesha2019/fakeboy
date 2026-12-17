"""Check the goal scheduler and replay all physical actions, including the admission panel."""
import argparse
import csv
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from ..adaptive.audit import paired
from ..coordination.experiment import make_env,describe
from .growth import HERE, OUT, SEEDS, digest, restore
from ..coordination.train import TASKS
from .scheduler import subgoal,RECIPES
from .experiment import draw,choose,CONDITIONS


def replay(f,t,r,i,case,units):
    lag,gain=CONDITIONS[case]
    start=t['row']
    commands=np.asarray(r['actions'],dtype='f')
    assert r['index']==i and 0<len(commands)<=50 and np.abs(commands).max()<=1
    assert len(commands)==50 or r['success']
    assert len(r['trace'])==len(commands)//5 and r['cycles']==1+int(len(commands)>25)
    samples=r['cycles']*4800+sum(b.get('revision',{}).get('samples',0) for b in r['trace'])
    assert samples==r['samples']<=6000*r['cycles']
    x,g=describe('pusht',f['pixels'][[start,start+lag]])
    waypoint,prob,enabled=subgoal(units,x,g)
    log=r['goal']
    assert enabled==log['staged'] and abs(prob-log['probability'])<1e-5
    torch.testing.assert_close(waypoint,torch.tensor(log['aim']))
    torch.testing.assert_close(g,torch.tensor(log['final']))
    env=make_env('pusht',f['state'][start],f['state'][start+lag],42+i)
    try:
        prev=None
        for j,a in enumerate(commands):
            _,_,done,_,_=env.step(a*np.float32(gain))
            assert not done or j+1==len(commands)
            if (j+1)%5==0:
                b=r['trace'][j//5]
                y=describe('pusht',[np.asarray(env.render())])[0]
                if b['valid']:
                    torch.testing.assert_close(y,torch.tensor(b['y']))
                    torch.testing.assert_close(x,torch.tensor(b['x']))
                    if 'carry' in b:
                        assert prev and prev['valid'] and 'carry' in units
                        assert .0499<=b['carry']['after']<=.9501
                x,prev=y,b
        assert bool(done)==r['success']
    finally:
        env.close()


def metrics(record):
    runs=sum(record,[])
    blocks=[b for r in runs for b in r['trace']]
    return dict(hits=[sum(t['success'] for t in ts) for ts in record],
        pct=round(sum(t['success'] for t in runs)*100/len(runs),3),
        first=sum(t['success'] and t['cycles']==1 for t in runs),
        staged=sum(t['goal']['staged'] for t in runs),
        release=sum(b.get('revision',{}).get('release',False) for b in blocks),
        compensated=sum('carry' in b for b in blocks),
        samples=sum(t['samples'] for t in runs))


def audit(root,out):
    torch.set_num_threads(1)
    cases={k:{m:[] for m in [*RECIPES,'open','selected']} for k in CONDITIONS}
    report=dict(checked=0,steps=0,selection={},conditions={})
    rows,hashes=[],{}
    with h5py.File(root/TASKS['pusht']) as f:
        tasks=draw(f)
        # Decode each query only once across methods and seeds.
        frames={r:f['pixels'][r] for split in tasks.values() for t in split for r in
                [t['row'],t['row']+25,t['row']+50]}
        class Cache:
            def __getitem__(self,indices):
                return np.stack([frames[r] for r in indices])
        view={'pixels':Cache(),'state':f['state']}
        for seed in SEEDS:
            folder=out/str(seed)
            bank=restore(folder,seed)
            stamp=json.loads((folder/'manifest.json').read_text())
            assert stamp['tasks']==tasks and stamp['bank']==digest(folder/'bank.pt')
            assert all(digest(HERE/k)==v for k,v in stamp['code'].items())
            decision=json.loads((folder/'decision.json').read_text())
            report['selection'][seed]=decision
            for split,items in tasks.items():
                records={}
                for case in CONDITIONS:
                    if split=='accept' and case=='weak':
                        continue
                    records[case]={}
                    for m in [*RECIPES]+(['open'] if split=='test' else []):
                        path=folder/f'{split}-{case}-{m}.json'
                        hashes[path.relative_to(out).as_posix()]=digest(path)
                        ts=json.loads(path.read_text())
                        assert len(ts)==len(items)
                        units={k:bank[k] for k in RECIPES['full' if m=='open' else m] if k in bank}
                        for i,(t,r) in enumerate(zip(items,ts)):
                            replay(view,t,r,i,case,units)
                            report['checked']+=1
                            report['steps']+=len(r['actions'])
                            rows.append([split,case,seed,m,i,t['episode'],t['group'],int(r['success']),
                                         int(r['goal']['staged']),round(r['goal']['probability'],5),
                                         len(r['actions']),r['samples']])
                        records[case][m]=ts
                        if split=='test':
                            cases[case][m].append(ts)
                    if split=='test':
                        cases[case]['selected'].append(records[case][decision['chosen']])
                if split=='accept':
                    assert choose(records)==decision
            print(seed,'verified',flush=True)
    families=np.array([t['group'] for t in tasks['test']])
    for case,methods in cases.items():
        a={m:np.array([[int(t['success']) for t in run] for run in runs]) for m,runs in methods.items()}
        stats={m:metrics(runs) for m,runs in methods.items()}
        diffs={x+'-'+y:paired(a[x],a[y],families) for x,y in [('selected','base'),('full','base'),
              ('stage','line'),('stage','base'),('line','base'),('memory','base'),('full','stage'),('full','open')]}
        report['conditions'][case]=dict(stats=stats,paired=diffs)
        print(case,{k:v['hits'] for k,v in stats.items()},diffs['selected-base'])
    (out/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/'checksums.json').write_text(json.dumps(hashes,indent=2))
    with (out/'trials.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('split condition seed model task episode group success staged probability steps candidates'.split())
        writer.writerows(rows)
    print(report['checked'],report['steps'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    audit(args.root,args.out)
