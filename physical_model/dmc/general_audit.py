"""Recalculate scores from episode results, keeping transfer and fitting separate."""
import csv
from .general_bench import SEEDS,OUT,ROOT,np,json,TASKS,SOURCE


def read(name):
    return json.loads((OUT/(name+'.json')).read_text())


def audit():
    report = dict(dmc={},popgym={},maze={})
    for i,t in enumerate(TASKS):
        rows = [read(f'{t}-{s}') for s in SEEDS]
        for s,r in zip(SEEDS,rows):
            assert r['cases']==list(range(s*1000+101,s*1000+104))
            assert r['source']==(TASKS[SOURCE[i]] if i in SOURCE else None)
            np.testing.assert_allclose(np.sum(r['weights'],0),1)
        scores = {m:float(np.mean([r['scores'][m] for r in rows])) for m in rows[0]['scores']}
        scores['by_seed_delta'] = [float(np.mean(r['scores']['mix'])-np.mean(r['scores']['recursive'])) for r in rows]
        scores['state_mse'] = {m:float(np.mean([r['errors'][m]['state'] for r in rows])) for m in rows[0]['errors']}
        report['dmc'][t] = scores
    for t,d in read('partial')['scores'].items():
        assert all(len(v)==30 for v in d.values())
        report['popgym'][t] = {m:np.mean(v,0).tolist() for m,v in d.items()}
    for size in ('medium','large'):
        rows = read(size)['trials']
        assert len(rows)==25 and all(r['straight']['initial']==r['graph']['initial'] for r in rows)
        report['maze'][size] = {m:[sum(r[m]['success'] for r in rows if r['task']==t)
                                    for t in range(1,6)] for m in ('straight','graph')}
    rows = read('reach')['trials']
    assert len(rows)==50
    report['reach'] = {k:sum(r[k] is not None for r in rows) for k in ('random','adapt')}
    report['frozen_skill'] = {t:{m:float(np.mean(v)) for m,v in d.items()} for t,d in read('frozen').items()}
    return report


if __name__=='__main__':
    report = audit()
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    refs = {r['task']:r for r in csv.DictReader((ROOT/'results/scores.csv').open())}
    keys = ['random','recursive','quadratic','mix','frozen']
    with (OUT/'scores.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['task',*keys,'dream_490k','td_4m'])
        for t,r in report['dmc'].items():
            w.writerow([t,*[round(r[k],3) if k in r else '' for k in keys],
                        refs[t]['dream_490k'],refs[t]['td_4m']])
    print(report['maze'])
