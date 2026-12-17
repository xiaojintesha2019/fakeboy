"""Replay every archived control, count paired outcomes, export the audit tables."""
import csv
import json
from pathlib import Path
import sys
import h5py
import numpy as np

from .panel import OUT, save, make_env, sha, TASKS
from .run import SEEDS, LONG, SMALL, BLOCKS


def paired(left,right):
    x,y = left.mean(0),right.mean(0)
    d = (x-y)*100
    boot = np.random.default_rng(35001).choice(d,(20000,len(d))).mean(1)
    return dict(pp=round(float(d.mean()),3),ci=np.round(np.quantile(boot,[.025,.975]),3).tolist(),
                win=int((d>0).sum()),loss=int((d<0).sum()),tie=int((d==0).sum()),
                by_seed=np.round((left-right).mean(1)*100,3).tolist())


def replay(f, t, i, rec):
    r = t['row']
    assert rec['i']==i and rec['row']==r and f['episode_idx'][r]==t['episode']
    env = make_env('pusht',f['state'][r],f['state'][r+t['lag']],42+i)
    a = np.asarray(rec['actions'],dtype='f')
    assert np.isfinite(a).all() and a.shape==(len(a),2) and 1<=len(a)<=50
    assert len(a)==50 or rec['success']
    for j,action in enumerate(a):
        _,_,done,trunc,_ = env.step(action)
        assert not trunc and (not done or j==len(a)-1)
    assert bool(done)==rec['success']
    outside = bool(np.any((a>env.action_space.high)|(a<env.action_space.low)))
    env.close()
    return [int(done),int(done and len(a)<=25),len(a),int(outside),int(bool(rec['missing']))]


def compute(root):
    panel = json.loads((OUT/'panel.json').read_text())
    tasks = panel['tasks']
    for file,digest in panel['source'].items():
        assert sha(Path(file))==digest
    vals,rows,hashes = {},[],{}
    with h5py.File(root/TASKS['pusht']) as f:
        for block,names in BLOCKS.items():
            for name in names:
                records = []
                n = SMALL.get(name,260 if name in LONG else 200)
                for seed in ([0] if name in ('lewm','zero') else SEEDS):
                    path = OUT/f'{name}-{seed}.jsonl'
                    hashes[path.name] = sha(path)
                    trials = [json.loads(s) for s in path.read_text().splitlines()]
                    assert len(trials)==n,(path,len(trials),n)
                    checks = []
                    for i,rec in enumerate(trials):
                        t = tasks[i]
                        v = replay(f,t,i,rec)
                        rows.append([name,seed,i,t['episode'],t['row'],t['lag'],int(t['hard']),*v])
                        checks.append(v)
                    records.append(checks)
                vals[name] = np.array(records)
                print(name,vals[name][:,:200,0].sum(1))
    with (OUT/'trials.csv').open('w',newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['method','seed','i','episode','row','lag','hard','success','first25','steps','outside','missing'])
        writer.writerows(rows)
    report = dict(verified=len(rows),steps=sum(r[9] for r in rows),manifest=sha(OUT/'panel.json'))
    for key,sl,comparisons in [
        ('main',slice(200),'evolved-matched dual-off dual-direct dual-pooled full-dual dual-line evolved-dual'),
        ('long',slice(200,260),'evolved-matched dual-direct dual-line evolved-dual'),
        ('negative',slice(50),'dual-swap dual-wrong'),('external',slice(20),'dual-lewm evolved-lewm matched-lewm')]:
        hard = np.array([t['hard'] for t in tasks[sl]])
        counts = {}
        for name,v in vals.items():
            a = v[:,sl,:]
            if a.shape[1]!=len(hard):
                continue
            counts[name] = dict(total=a[:,:,0].sum(1).tolist(),pct=round(float(a[:,:,0].mean()*100),3),
                hard=a[:,hard,0].sum(1).tolist(),hard_pct=round(float(a[:,hard,0].mean()*100),3),
                first25=a[:,:,1].sum(1).tolist(),outside=int(a[:,:,3].sum()),
                successes_outside=int((a[:,:,3]*a[:,:,0]).sum()),missing=int(a[:,:,4].sum()))
        pairs = {}
        for pair in comparisons.split():
            x,y = pair.split('-')
            pairs[pair] = paired(vals[x][:,sl,0],vals[y][:,sl,0])
        report[key] = dict(n=len(hard),hard=int(hard.sum()),counts=counts,pairs=pairs)
    save(OUT/'score.json',report)
    for path in [*OUT.glob('*.json'),OUT/'trials.csv',*OUT.parent.glob('*.py')]:
        if path.name!='digests.json':
            hashes[path.relative_to(OUT.parent).as_posix() if path.suffix=='.py' else path.name] = sha(path)
    save(OUT/'digests.json',hashes)
    print(len(rows), report['main']['pairs'])


if __name__=='__main__':
    compute(Path(sys.argv[1]))
