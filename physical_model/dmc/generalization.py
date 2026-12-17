"""Nested random-data budgets, unchanged validation, independent test resets."""
import json
import numpy as np
from .run import ROOT, REPEAT, TASKS, Model, episode, split

SEEDS = (157,163,173)
MODE = 'recursive'


def diagnose(seed):
    base = seed*1000
    tasks = TASKS[:2]
    def sample(task,indices,policy=None):
        return [episode(task,base+i,policy) for i in indices]
    tests = {t:sample(t,range(100,105)) for t in tasks}
    result = []
    for task,other in [tasks,tasks[::-1]]:
        train = sample(task,range(32))
        valid = sample(task,range(50,52))
        # Constant target scaling across both budgets and transfer directions
        # for a given target task. Never used in training or control.
        scale = split(train[:8])[1].std(0).clip(.01)
        for n in (8,32):
            model = Model(train[:n],valid)
            def error(data):
                e = []
                for x,y in data:
                    h = None
                    for a,b in zip(x,y):
                        p,h = model.predict(MODE,a,h)
                        e.append(((p-b)/scale)**2)
                return float(np.mean(np.array(e)[:,:-1]))
            def returns(t,idx):
                return [float(y[:,-1].sum()*REPEAT) for x,y in sample(t,idx,model.policy(MODE))]
            row = dict(seed=seed,task=task,n=n,fit=error(train[:n]),test=error(tests[task]),
                       seen=returns(task,range(5)),fresh=returns(task,range(100,105)),
                       transfer_target=other,transfer=returns(other,range(100,105)))
            print(task,seed,n,round(row['fit'],3),round(row['test'],3),np.mean(row['fresh']))
            result.append(row)
    return result


if __name__=='__main__':
    rows = [row for seed in SEEDS for row in diagnose(seed)]
    (ROOT/'results/generalization.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
