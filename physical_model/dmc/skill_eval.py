"""Reconstruct archived DMC training streams, freeze skills, then score new resets."""
import json
import numpy as np
from .run import TASKS,Model,episode,ROOT,REPEAT,HORIZON,COUNT
from .skill import extract,SkillPolicy

OUT = ROOT/'results'/'skills'
SEEDS = (11,23,47,61,73,89,97,103)
MODES = ('base','global','reflex','value','multi','transfer')


def save(path,obj):
    if path.exists():
        assert json.loads(path.read_text())==obj
    else:
        path.write_text(json.dumps(obj,indent=2,allow_nan=False))
    return json.loads(path.read_text())


def prepare(task,seed):
    ids = [seed*1000+i for i in range(10)]
    episodes = [episode(task,i) for i in ids]
    train = episodes[:8]
    previous = json.loads((ROOT/'results'/f'{task}-{seed}.json').read_text())
    assert previous['rewards_seen']==[int(np.count_nonzero(y[:,-1])) for x,y in train]
    model = Model(train,episodes[8:])
    assert model.log==previous['growth']
    bank = dict(ids=ids[:8],rewards=[float(y[:,-1].sum()*REPEAT) for _,y in train],
                local=extract(train,task),whole=extract(train,task,False))
    return model,save(OUT/f'{task}-{seed}.json',bank)


def evaluate(seed):
    models = {t:prepare(t,seed) for t in TASKS[:2]}
    results = []
    for task,other in (TASKS[:2],TASKS[1::-1]):
        model,bank = models[task]
        for mode in MODES:
            skill = dict(base=None,transfer=models[other][1]['local'],
                         **{'global':bank['whole']}).get(mode,bank['local'])
            for offset in range(300,303):
                case = seed*1000+offset
                policy = SkillPolicy(model,skill,mode if mode in ('value','reflex') else 'multi',
                                     (HORIZON,COUNT))
                _,y = episode(task,case,policy)
                results.append(dict(task=task,seed=seed,case=case,mode=mode,
                    reward=float(y[:,-1].sum()*REPEAT),calls=policy.calls,rejected=policy.rejected))
        print(task,seed,[round(np.mean([r['reward'] for r in results if r['task']==task and r['mode']==m])) for m in MODES],flush=True)
    return save(OUT/f'trials-{seed}.json',results)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    for seed in SEEDS:
        evaluate(seed)
