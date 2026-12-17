"""Replay consolidation, reconstruct promotion history, audit paired results."""
from collections import Counter
from .experience import choose,consolidate
from .experience_eval import OUT,TEST,SHIFTS,HISTORY,MODES,json,np,save


def read(name):
    return json.loads((OUT/f'{name}.json').read_text())


def audit():
    assert set(HISTORY).isdisjoint(TEST)
    bank = read('bank')
    rows,versions = [],[]
    for seed in HISTORY:
        chunk = read(f'dev-{seed}')
        assert len(chunk)==24 and all(r['seed']==seed for r in chunk)
        rows.extend(chunk)
        versions.append(consolidate(rows,bank['prototype']))
    assert versions[-1]==bank
    save(OUT/'versions.json',versions)
    data = {m:[] for m in MODES}
    ends = Counter()
    choices = Counter()
    for s in TEST:
        records = read(f'test-{s}')
        assert len(records)==len(SHIFTS)*2*len(MODES)
        for m in MODES:
            subset = [r for r in records if r['mode']==m]
            assert [(r['seed'],r['case'],r['strength']) for r in subset]==[
                (s,s*1000+900+j,g) for j in range(2) for g in SHIFTS]
            data[m].append([r['reward'] for r in subset])
            ends[m]+=sum(r['end'] for r in subset)
        for i in range(0,len(records),len(MODES)):
            group = records[i:i+len(MODES)]
            assert len({r['estimate'] for r in group})==1
            selected = choose(bank,group[0]['estimate'])
            assert group[-1]['selected']==selected
            choices[selected]+=1
    a = {m:np.array(v).reshape(len(TEST),2,len(SHIFTS)) for m,v in data.items()}
    stats = {}
    for m,v in a.items():
        diff = (a['memory']-v).mean((1,2))
        boot = np.random.default_rng(198).choice(diff,(20000,len(TEST))).mean(1)
        stats[m] = dict(mean=float(v.mean()),end=ends[m],by_gain=v.mean((0,1)).tolist(),
                        delta=float(diff.mean()),ci=np.quantile(boot,[.025,.975]).tolist())
    return dict(choices=dict(choices),stats=stats,shifts=list(SHIFTS),dev=len(rows),test=sum(a[m].size for m in a))


if __name__=='__main__':
    print(save(OUT/'audit.json',audit()))
