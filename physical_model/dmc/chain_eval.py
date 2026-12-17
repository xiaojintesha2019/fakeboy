"""Matched approach, feedback and hand-off interventions on unseen resets."""
import json
import numpy as np
from .run import ROOT,TASKS,COUNT,HORIZON,REPEAT,episode,Model
from .skill_eval import SEEDS,save,OUT as OLD
from .skill import SkillPolicy,extract
from .chain import build,Approach

OUT = ROOT/'results'/'chains'
MODES = ('previous','open','approach_only','chain')


def trial(plan,model,mode,case,controller=Approach):
    s = plan['successor']
    policy = (SkillPolicy(model,s,'multi',(HORIZON,COUNT)) if mode=='previous'
              else controller(plan,mode))
    x,y = episode(TASKS[1],case,policy)
    inside = np.linalg.norm((x[:,:5]-s['center'])/s['metric'],axis=1)<=s['radius']
    first = int(np.argmax(inside)) if inside.any() else None
    duration = 0
    if first is not None:
        for v in inside[first:]:
            if not v:
                break
            duration += 1
    calls = policy.calls if mode=='previous' else policy.events.count('hold')
    return dict(mode=mode,case=case,first=first,duration=duration,calls=calls,
                reward=float(y[:,-1].sum()*REPEAT),upright=int((x[:,1]>.95).sum()),
                last=bool((x[-20:,1]>.95).all()),x=x.tolist(),r=y[:,-1].tolist())


def evaluate(seed):
    balance,swing = [[episode(task,seed*1000+i) for i in range(n)]
                     for task,n in zip(TASKS[:2],(8,10))]
    skill = json.loads((OLD/f'cartpole-balance-{seed}.json').read_text())['local']
    assert extract(balance,TASKS[0])==skill
    model = Model(swing[:8],swing[8:])
    assert model.log==json.loads((ROOT/'results'/f'cartpole-swingup-{seed}.json').read_text())['growth']
    plan = save(OUT/f'plan-{seed}.json',build(swing[:8],skill,seed,balance))
    rows = []
    for offset in range(800,805):
        cases = [trial(plan,model,m,1000*seed+offset) for m in MODES]
        assert all(t['x'][0][:5]==cases[0]['x'][0][:5] for t in cases)
        assert cases[-2]['first']==cases[-1]['first']
        rows.extend(cases)
    save(OUT/f'trials-{seed}.json',rows)
    print(seed,[round(np.mean([r['reward'] for r in rows if r['mode']==m])) for m in MODES],
          plan['terminal_error'],flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    for seed in SEEDS:
        evaluate(seed)
