from .chain_eval import OUT,trial,episode,TASKS,extract,build,Model,save,np
from .bridge import Capture,bridge
from .chain import Approach

NEW = (211,223,227,229,233,239,241,251)
METHODS = ('previous','direct','bridge_only','full')


def evaluate(seed):
    balance,swing = [[episode(task,seed*1000+i) for i in range(n)]
                     for task,n in zip(TASKS[:2],(8,10))]
    skill = extract(balance,TASKS[0])
    model = Model(swing[:8],swing[8:])
    plan = save(OUT/f'bridge-{seed}.json',bridge(build(swing[:8],skill,seed,balance)))
    rows = []
    for offset in range(800,805):
        cases = []
        for mode in METHODS:
            r = trial(plan,model,'approach_only' if mode=='bridge_only' else mode,
                      seed*1000+offset,Capture if mode in ('bridge_only','full') else Approach)
            r['mode'] = mode
            cases.append(r)
        assert cases[-1]['first']==cases[-2]['first']
        assert all(t['x'][0][:5]==cases[0]['x'][0][:5] for t in cases)
        rows.extend(cases)
    save(OUT/f'bridge-trials-{seed}.json',rows)
    print(seed,[round(np.mean([r['reward'] for r in rows if r['mode']==m])) for m in METHODS],flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    for seed in NEW:
        evaluate(seed)
