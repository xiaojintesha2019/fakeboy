"""Paired comparisons at the training seed level."""
from .skill_eval import OUT,MODES,SEEDS,TASKS,json,np


def audit():
    rows = [r for s in SEEDS for r in json.loads((OUT/f'trials-{s}.json').read_text())]
    assert len(rows)==len(SEEDS)*2*len(MODES)*3
    report = {}
    for task in TASKS[:2]:
        data = {}
        report[task] = summary = {}
        for m in MODES:
            subset = [r for r in rows if r['task']==task and r['mode']==m]
            assert [(r['seed'],r['case']) for r in subset]==[(s,s*1000+j) for s in SEEDS for j in range(300,303)]
            data[m] = np.array([r['reward'] for r in subset]).reshape(len(SEEDS),3)
            assert np.all((data[m]>=0)&(data[m]<=1000))
            summary[m] = dict(mean=float(data[m].mean()),by_seed=data[m].mean(1).tolist(),
                              calls=sum(r['calls'] for r in subset),rejections=sum(r['rejected'] for r in subset))
        for m in MODES:
            d = (data['multi']-data[m]).mean(1)
            boot = np.random.default_rng(479).choice(d,(20000,len(d))).mean(1)
            summary[m]['multi_minus_mode'] = dict(delta=float(d.mean()),wins=int((d>0).sum()),
                                                  ci=np.quantile(boot,[.025,.975]).tolist())
        history = [v for s in SEEDS for v in json.loads((OUT/f'{task}-{s}.json').read_text())['rewards']]
        summary['history'] = dict(mean=float(np.mean(history)),best=max(history))
    return report


if __name__=='__main__':
    result = audit()
    (OUT/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for task,summary in result.items():
        for m,s in summary.items():
            print(task,m,{k:v for k,v in s.items() if k!='by_seed'})
