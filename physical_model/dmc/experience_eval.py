"""A scheduled actuator change is applied outside the actor, after swing-up."""
import json
from .bridge_eval import OUT as SRC, NEW as HISTORY, episode, TASKS, extract, build, bridge, save
from .experience import Controller, AT, OPTIONS, prototype, consolidate, np

OUT = SRC.parent/'experience'
TEST = (307,311,313,317,331,337,347,349)
DEV = (.4,.65,1.,2.)
SHIFTS = (.45,.72,1.,1.85)
MODES = ('local','handoff','common','analytic','memory')


def trial(plan,bank,seed,case,mode,strength):
    actor = Controller(plan,bank,mode)
    def plant(state,dim,rng,mem):
        a,m = actor(state,dim,rng,mem)
        if actor.i>AT:
            a = np.clip(a*strength,-1,1)
        return a,m
    x,y = episode(TASKS[1],case,plant)
    # Each head receives its own post-decision signal.
    immediate = float(x[AT+2,1])
    stage = float(y[AT+1:AT+11,-1].mean())
    long = float(np.mean(x[AT+1:,1]>.95))
    return dict(seed=seed,case=case,mode=mode,selected=actor.selected,estimate=actor.response,
                immediate=immediate,stage=stage,long=long,credit=(immediate+stage+long)/3,
                reward=float(y[:,-1].sum()*10),end=bool((x[-20:,1]>.95).all()),calls=actor.calls)


def train():
    plans = {s:json.loads((SRC/f'bridge-{s}.json').read_text()) for s in HISTORY}
    common = prototype(list(plans.values()))
    rows = []
    for seed,plan in plans.items():
        path = OUT/f'dev-{seed}.json'
        data = [trial(plan,dict(prototype=common),seed,seed*1000+900+i,m,g)
                for i,g in enumerate(DEV) for m in OPTIONS]
        rows.extend(save(path,data))
        print('dev',seed,flush=True)
    return save(OUT/'bank.json',consolidate(rows,common))


def test(seed,bank):
    bal,swing = [[episode(t,seed*1000+i) for i in range(8)] for t in TASKS[:2]]
    plan = save(OUT/f'plan-{seed}.json',bridge(build(swing,extract(bal,TASKS[0]),seed,bal)))
    rows = [trial(plan,bank,seed,seed*1000+900+j,m,g)|dict(strength=g)
            for j in range(2) for g in SHIFTS for m in MODES]
    save(OUT/f'test-{seed}.json',rows)
    print(seed,[round(np.mean([r['reward'] for r in rows if r['mode']==m])) for m in MODES],flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    bank = train()
    print([(r['band'],r['choice']) for r in bank['rules']],flush=True)
    for seed in TEST:
        test(seed,bank)
