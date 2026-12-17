"""Verify split provenance, version chain, feedback, compute and every SWM replay."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
import h5py
from ..coordination.train import SEEDS, TASKS, digest
from ..coordination.experiment import load, make_env
from ..benchmarks.moments import describe
from .trials import HERE, OUT, PREVIOUS, WINDOW, SCHEDULE, GAINS, MODES, panels, make_loop
from .selection import identity, metrics, choose


def paired(a,b,families):
    diff = (a-b).mean(0)
    grouped = np.array([diff[families==g].mean() for g in np.unique(families)])*100
    boot = np.random.default_rng(8128).choice(grouped,(20000,len(grouped))).mean(1)
    return dict(pp=round(float(grouped.mean()),3),bounds=np.quantile(boot,[.025,.975]).round(3).tolist(),
                by_seed=((a-b).mean(1)*100).round(3).tolist())


def replay(file,task,r,gain,mode,index):
    start = task['row']
    commands = np.asarray(r['actions'],dtype='f')
    assert r['index']==index and len(commands)<=50 and abs(commands).max()<=1
    assert len(commands)==50 or r['success']
    assert len(commands)//5==len(r['trace'])
    assert r['cycles']==1+int(len(commands)>25)
    n = (6000 if mode in ('prior','drive') else 4800)*r['cycles']
    env = make_env('pusht',file['state'][start],file['state'][start+25],42+index)
    gain_before = 1.
    try:
        for j,a in enumerate(commands):
            _,_,done,_,_ = env.step(a*np.float32(gain))
            assert not done or j+1==len(commands)
            if (j+1)%5:
                continue
            block = r['trace'][j//5]
            assert block['before']==gain_before
            gain_before = block['gain']
            rev = block.get('revision',{})
            if rev:
                assert (j+1)%25!=0 and not done and rev['samples'] in (0,300)
                n += rev['samples']
                if rev['changed']:
                    assert rev['selected']<rev['baseline'] and rev['remaining']==4-(j//5)%5
            if block['valid']:
                y = describe('pusht',[np.asarray(env.render())])[0]
                assert torch.equal(y,torch.tensor(block['y']))
                for k in ('weights','after'):
                    w = np.asarray(block[k])
                    assert np.allclose(w.sum(1),1) and w.min()>=0
        assert bool(done)==r['success'] and n==r['samples'] and n<=6000*r['cycles']
    finally:
        env.close()


def audit(root,out):
    torch.set_num_threads(1)
    tally = dict(main=0,shadow=0,holdout=0,main_steps=0,shadow_steps=0,holdout_steps=0)
    decisions,rows = [],[]
    test = {str(g):{m:[] for m in MODES} for g in GAINS}
    hashes = {}
    with h5py.File(root/TASKS['pusht']) as f:
        tasks = panels(f)
        families = np.array([t['group'] for t in tasks['test']])
        assert len(np.unique(families))==30 and not set(families)&{t['group'] for t in tasks['stream']}
        for seed in SEEDS:
            folder = out/str(seed)
            bundle = load(PREVIOUS/str(seed),seed)
            stamp = json.loads((folder/'protocol.json').read_text())
            assert stamp['panel']==tasks and stamp['previous']==digest(PREVIOUS/str(seed)/'weights.pt')
            assert all(digest(HERE/k)==v for k,v in stamp['source'].items())
            active = identity(bundle['versions'][-1])
            old = None
            counts = []
            for w,g in enumerate(SCHEDULE):
                p = torch.load(folder/f'window-{w}.pt',weights_only=True)
                assert p['window']==w and p['training_end']==w*WINDOW
                versions = p['versions']
                assert identity(versions['active'])==active
                assert identity(versions['fixed'])==identity(bundle['versions'][-1])
                assert (identity(versions['previous']) if 'previous' in versions else None)==old
                assert p['info']['blocks']==sum(counts[-2:])
                live = p['runs']['active']
                counts.append(sum(b['valid'] for t in live for b in t['trace']))
                for k,records in p['runs'].items():
                    assert len(records)==WINDOW
                    role = 'main' if k=='active' else 'shadow'
                    for i,r in enumerate(records,w*WINDOW):
                        replay(f,tasks['stream'][i],r,g,'online',i)
                        tally[role]+=1
                        tally[role+'_steps']+=len(r['actions'])
                for k,v in versions.items():
                    source = p['sources'][k]
                    assert identity(versions[source])==identity(v)
                    assert metrics(v,p['runs'][source],live)==p['metrics'][k]
                decision = choose({k:v for k,v in p['metrics'].items() if k!='fixed'})
                assert decision==p['decision']
                old = active if decision not in ('active','previous') else None
                active = identity(versions[decision])
                decisions.append(dict(seed=seed,window=w,decision=decision,gain=g,stats=p['metrics'],
                                      train=p['info'],next=active))
            for gain in GAINS:
                for mode in MODES:
                    data = json.loads((folder/f'{mode}-{gain}.json').read_text())
                    assert data['final']==active and data['mode']==mode and data['gain']==gain
                    assert len(data['trials'])==len(tasks['test'])
                    test[str(gain)][mode].append(data['trials'])
                    for i,r in enumerate(data['trials']):
                        t = tasks['test'][i]
                        replay(f,t,r,gain,mode,i)
                        tally['holdout']+=1
                        tally['holdout_steps']+=len(r['actions'])
                        rows.append([seed,mode,gain,i,t['episode'],t['group'],int(r['success']),len(r['actions']),
                                     r['samples'],sum(b.get('revision',{}).get('changed',False) for b in r['trace'])])
            for path in folder.iterdir():
                if path.suffix in ('.pt','.json'):
                    hashes[path.relative_to(out).as_posix()]=digest(path)
    report = dict(tally=tally,decisions=decisions,conditions={})
    for gain,methods in test.items():
        a = {m:np.array([[int(t['success']) for t in run] for run in runs]) for m,runs in methods.items()}
        stats = {}
        for m,v in a.items():
            trials = sum(methods[m],[])
            blocks = [b for t in trials for b in t['trace']]
            revisions = [b['revision'] for b in blocks if 'revision' in b]
            stats[m] = dict(hits=v.sum(1).tolist(),pct=round(float(v.mean()*100),3),
                first=sum(t['success'] and t['cycles']==1 for t in trials),
                samples=sum(t['samples'] for t in trials),search=sum(bool(b['samples']) for b in revisions),
                changes=sum(b['changed'] for b in revisions),
                first_block=sum(bool(t['trace']) and t['trace'][0].get('revision',{}).get('changed',False)
                                for t in trials))
        pairs = {x+'-'+y:paired(a[x],a[y],families) for x,y in [
            ('fixed','prior'),('online','fixed'),('online','prior'),('fixed','single'),
            ('drive','prior'),('reflex','drive'),('fixed','reflex')]}
        report['conditions'][gain]=dict(stats=stats,pairs=pairs)
    (out/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/'checksums.json').write_text(json.dumps(hashes,indent=2))
    with (out/'trials.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow('seed mode gain task episode group success steps samples changes'.split())
        writer.writerows(rows)
    print(tally)
    for gain,entry in report['conditions'].items():
        print(gain,{k:v['hits'] for k,v in entry['stats'].items()})
        print(entry['pairs'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    args = p.parse_args()
    audit(args.root,args.out)
