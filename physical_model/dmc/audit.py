"""Keep post-screening replications separate and resample whole models."""
import csv
import json
import numpy as np
from .run import ROOT,TASKS,SEEDS,MODES
from .confirm import NEW

OUT = ROOT/'results'


def point(series,step,n):
    assert len(series)==n
    values = [[v for x,v in rows if x==step] for rows in series.values()]
    assert all(len(v)==1 for v in values)
    return float(np.mean(values))


def summarize(task,seeds):
    rows = [json.loads((OUT/f'{task}-{seed}.json').read_text()) for seed in seeds]
    for seed,r in zip(seeds,rows):
        assert r['task']==task and r['seed']==seed
        assert r['cases']==[seed*1000+i for i in range(100,103)]
        if not r['growth'][0]['retained']:
            assert r['returns']['linear']==r['returns']['recursive']
    scores = {m:np.asarray([r['returns'][m] for r in rows]) for m in MODES}
    assert all(a.shape==(len(seeds),3) and np.all((a>=0)&(a<=1000)) for a in scores.values())
    result = {m:float(a.mean()) for m,a in scores.items()}
    result['units'] = [sum(l['retained'] for l in r['growth']) for r in rows]
    result['positive'] = sum(sum(r['rewards_seen']) for r in rows)
    result['eligible'] = [r['growth'][0]['eligible'] for r in rows]
    for m in MODES[1:]:
        for k in ('state','reward'):
            result[m+'_'+k] = float(np.mean([r['errors'][m][k] for r in rows]))
    for m in MODES[:-1]:
        d = (scores['recursive']-scores[m]).mean(1)
        result['vs_'+m] = dict(mean=float(d.mean()),wins=int((d>0).sum()),by_seed=d.tolist(),
            ci=np.quantile(np.random.default_rng(412).choice(d,(20000,len(d))).mean(1),[.025,.975]).tolist())
    return result


if __name__=='__main__':
    ref = json.loads((OUT/'references.json').read_text())
    report = {'screen':{},'replication':{}}
    with (OUT/'scores.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['task',*MODES,'dream_10k','dream_490k','td_100k','td_4m'])
        for t in TASKS:
            row = summarize(t,SEEDS)
            row['dream_10k'] = point(ref['dream'][t],10000,5)
            row['dream_490k'] = point(ref['dream'][t],490000,5)
            row['td_100k'] = point(ref['td'][t]['series'],100000,3)
            row['td_4m'] = point(ref['td'][t]['series'],4000000,3)
            report['screen'][t] = row
            scores = [round(row[m],2) for m in (*MODES,'dream_10k','dream_490k','td_100k','td_4m')]
            w.writerow([t,*scores])
            print(t,scores,row['units'],row['positive'],row['eligible'])
    for t in TASKS[:2]:
        row = summarize(t,NEW)
        report['replication'][t] = row
        print(t,[round(row[m],2) for m in MODES],row['vs_quadratic'],row['vs_random']['ci'])
    (OUT/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
