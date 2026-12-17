"""Post hoc checks for dependence within start groups and out-of-range actions."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
from .panel import OUT, TASKS, make_env, save


def cluster(delta,g):
    ids,inverse = np.unique(g,return_inverse=True)
    sums = np.bincount(inverse,weights=delta)
    counts = np.bincount(inverse)
    take = np.random.default_rng(35001).integers(len(ids),size=(20000,len(ids)))
    stat = sums[take].sum(1)/counts[take].sum(1)
    return np.round(np.quantile(stat,[.025,.975])*100,3).tolist()


def check(root):
    plan = json.loads((OUT/'panel.json').read_text())
    fam = json.loads((OUT/'grouped/design.json').read_text())['groups']
    groups = np.array([fam[t['episode']] for t in plan['tasks']])
    stats,raw = {},{}
    with h5py.File(root/TASKS['pusht']) as f:
        for p in sorted(OUT.glob('*.jsonl')):
            name = p.stem.split('-')[0]
            trials = [json.loads(s) for s in p.read_text().splitlines()]
            raw.setdefault(name,[]).append([int(t['success']) for t in trials])
            for t in trials:
                a = np.asarray(t['actions'],dtype='f')
                if abs(a).max()<=1:
                    continue
                i = t['i']
                r = t['row']
                lag = plan['tasks'][i]['lag']
                env = make_env('pusht',f['state'][r],f['state'][r+lag],42+i)
                for step in a.clip(-1,1):
                    _,_,done,_,_ = env.step(step)
                    if done:
                        break
                env.close()
                row = stats.setdefault(name+str(lag),[0,0,0])
                row[0]+=1
                row[1]+=int(t['success'])
                row[2]+=int(done)
    pairs = {}
    for k in ['evolved-matched','dual-off','dual-direct','dual-pooled','full-dual']:
        left,right = k.split('-')
        diff = (np.array(raw[left])[:,:200]-np.array(raw[right])[:,:200]).mean(0)
        pairs[k] = cluster(diff,groups[:200])
    out = dict(cluster95=pairs,affected_original_clipped=stats)
    save(OUT/'sensitivity.json',out)
    print(out)


if __name__=='__main__':
    check(Path(sys.argv[1]))
