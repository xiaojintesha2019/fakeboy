"""Validate saved simulation traces and compute paired seed-level intervals."""
from .chain_eval import OUT,SEEDS,MODES,json,np
from .bridge_eval import NEW,METHODS


def summarize(seeds,modes,plan_prefix,trial_prefix,main):
    series = {m:[] for m in modes}
    for seed in seeds:
        s = json.loads((OUT/f'{plan_prefix}-{seed}.json').read_text())['successor']
        rows = json.loads((OUT/f'{trial_prefix}-{seed}.json').read_text())
        assert len(rows)==5*len(modes)
        for m in modes:
            part = [r for r in rows if r['mode']==m]
            assert [r['case'] for r in part]==[seed*1000+i for i in range(800,805)]
            for r in part:
                x = np.array(r['x'])
                assert x.shape==(100,6) and np.max(abs(x[:,-1]))<=1
                assert abs(sum(r['r'])*10-r['reward'])<1e-8
                mask = np.linalg.norm((x[:,:5]-s['center'])/s['metric'],axis=1)<=s['radius']
                first = int(mask.argmax()) if mask.any() else None
                assert r['first']==first and r['calls']<=mask.sum()
                assert r['duration']==(int(mask[first:].cumprod().sum()) if first is not None else 0)
                assert r['last']==bool((x[-20:,1]>.95).all())
            series[m].extend(part)
    results = {}
    for m,rows in series.items():
        reached = [r for r in rows if r['first'] is not None]
        diff = np.array([a['reward']-b['reward'] for a,b in zip(series[main],rows)]).reshape(-1,5).mean(1)
        bs = np.random.default_rng(712).choice(diff,(20000,len(diff))).mean(1)
        results[m] = dict(mean=float(np.mean([r['reward'] for r in rows])),entered=len(reached),
                          first_step=float(np.mean([r['first']*10 for r in reached])) if reached else None,
                          stay_steps=float(np.mean([r['duration']*10 for r in reached])) if reached else None,
                          end_upright=sum(r['last'] for r in rows),calls=sum(r['calls'] for r in rows),
                          main_minus_method=float(diff.mean()),ci=np.quantile(bs,[.025,.975]).tolist())
    return results


def audit():
    return dict(screen=summarize(SEEDS,MODES,'plan','trials','chain'),
                validation=summarize(NEW,METHODS,'bridge','bridge-trials','bridge_only'))


if __name__=='__main__':
    report = audit()
    (OUT/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)
