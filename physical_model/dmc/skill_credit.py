"""Learn skill arbitration from short, intermediate and extended feedback windows."""
import numpy as np
from .skill import SkillPolicy
from .skill_eval import prepare,save,OUT,SEEDS,TASKS,episode,COUNT,HORIZON,REPEAT,json

NAMES = ('reflex','stage','value')


class Feedback(SkillPolicy):
    def __init__(self,model,skill,weights):
        super().__init__(model,skill,draw_shape=(HORIZON,COUNT))
        self.mix = np.array(weights)
        self.active = []

    def __call__(self,*args):
        before = self.calls
        action,mem = super().__call__(*args)
        self.active.append(self.calls>before)
        return action,mem


def credit(x,y,active,skill):
    """Only credit windows started by this controller. Never cross a reset."""
    idx = np.flatnonzero(active)
    if not len(idx):
        return None
    d = y.shape[1]-1
    z = (x[:,:d]+y[:,:d]-skill['center'])/skill['scale']
    stability = 1/(1+np.mean(z*z,axis=1))
    progress = y[:,-1]
    retention = np.asarray(active,dtype=float)
    values = []
    for signal,width in [(stability,1),(progress,6),(.5*progress+.5*retention,40)]:
        # Equal weight for each call, partial windows at episode end.
        prefix = np.r_[0.,np.cumsum(signal)]
        end = np.minimum(idx+width,len(y))
        values.append(float(np.mean((prefix[end]-prefix[idx])/(end-idx))))
    return values


def train(model,skill,task,seed):
    evidence = []
    for i,name in enumerate(NAMES):
        policy = Feedback(model,skill,np.eye(3)[i])
        x,y = episode(task,seed,policy)
        evidence.append(dict(head=name,calls=policy.calls,signals=credit(x,y,policy.active,skill)))
    prior = np.array([.05,.15,.8])
    if all(r['signals'] is not None for r in evidence):
        signals = np.array([r['signals'] for r in evidence])
        relative = signals-signals.mean(0)
        prior *= np.exp(5*relative.mean(1))
    return dict(evidence=evidence,weights=(prior/prior.sum()).tolist(),reset=seed)


def run(task,seed):
    model,bank = prepare(task,seed)
    path = OUT/f'credit-{task}-{seed}.json'
    learned = save(path,train(model,bank['local'],task,1000*seed+500))
    records = []
    for j in range(3):
        case = 1000*seed+600+j
        row = dict(case=case)
        for name,w in [('fixed',[.05,.15,.8]),('adapted',learned['weights'])]:
            policy = Feedback(model,bank['local'],w)
            _,y = episode(task,case,policy)
            row[name] = float(y[:,-1].sum()*REPEAT)
        records.append(row)
    return save(OUT/f'check-{task}-{seed}.json',records)


if __name__=='__main__':
    for task in TASKS[:2]:
        results = [run(task,s) for s in SEEDS]
        a,b = [np.array([[r[k] for r in rows] for rows in results]) for k in ('fixed','adapted')]
        diff = (b-a).mean(1)
        print(task,a.mean(),b.mean(),diff,np.quantile(np.random.default_rng(479).choice(
            diff,(20000,len(diff))).mean(1),[.025,.975]),flush=True)
