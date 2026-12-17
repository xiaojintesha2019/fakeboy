from .knowledge_eval import MODES,OUT,TEST,HISTORY,Network,learn,json,np,save,CONTRACT


def audit():
    rows = json.loads((OUT/'episodes.json').read_text())
    spec = json.loads((OUT/'network.json').read_text())
    assert learn(rows,CONTRACT)==spec
    assert set(spec['sources'])==set(HISTORY) and set(TEST).isdisjoint(HISTORY)
    assert len(set(r['case'] for r in rows))==80
    totals = []
    for seed in TEST:
        data = json.loads((OUT/f'trials-{seed}.json').read_text())
        assert [(r['case'],r['condition'],r['mode']) for r in data]==[
            (seed*1000+970+i,j,m) for i in range(2) for j in range(4) for m in MODES]
        for i,r in enumerate(data):
            assert r['probe']==data[i-i%len(MODES)]['probe']
            assert r['veto']==(4 if r['mode']=='protected' else 0)
        totals.extend(data)
    a = np.array([r['reward'] for r in totals]).reshape(len(TEST),2,4,len(MODES))
    stats = {}
    for j,m in enumerate(MODES):
        diff = (a[...,MODES.index('generated')]-a[...,j]).mean((1,2))
        boot = np.random.default_rng(831).choice(diff,(20000,len(TEST))).mean(1)
        stats[m] = dict(mean=float(a[...,j].mean()),by_case=a[...,j].mean((0,1)).tolist(),
                        delta=float(diff.mean()),bounds=np.quantile(boot,[.025,.975]).tolist(),
                        end=sum(r['end'] for r in totals if r['mode']==m))
    return dict(train=len(rows),test=len(totals),terms=Network(spec).names,coeff=spec['coeff'],
                stats=stats,veto=sum(r['veto'] for r in totals))


if __name__=='__main__':
    print(save(OUT/'audit.json',audit()))
