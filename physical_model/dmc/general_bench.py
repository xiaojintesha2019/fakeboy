"""Compare the original recursive predictor with a validated residual ensemble."""
import json
import numpy as np
from .run import ROOT,TASKS,Model,episode
from .skill_eval import save

OUT = ROOT/'results'/'general'
SEEDS = (521,523,541)
EXPERTS = ('linear','recursive','quadratic')
SOURCE = {0:1,1:0,3:4,4:3,5:6,6:5,7:6}


class Adaptive(Model):
    def __init__(self,train,valid):
        super().__init__(train,valid)
        # Calibrate each predicted coordinate on development rollouts only.
        errors = []
        for mode in EXPERTS:
            err = []
            for x,y in valid:
                h = None
                for a,b in zip(x,y):
                    p,h = super().predict(mode,a,h)
                    err.append(((p-b)/self.sy)**2)
            errors.append(np.mean(err,0))
        self.risk = np.array(errors)
        self.weights = (self.risk+.02)**-2
        self.weights /= self.weights.sum(0)
        self.constant = bool(all(np.all(y[:,-1]==0) for _,y in train))

    def predict(self,mode,raw,memory):
        if mode!='mix':
            return super().predict(mode,raw,memory)
        out = []
        for m in EXPERTS:
            pred,after = super().predict(m,raw,memory)
            if m=='recursive':
                h = after
            out.append(pred)
        return (np.stack(out)*self.weights.reshape((3,)+(1,)*(pred.ndim-1)+(-1,))).sum(0),h

    def policy(self,mode):
        if mode=='mix' and self.constant:
            return lambda state,dim,rng,memory:(rng.uniform(-1,1,dim),None)
        return super().policy(mode)


def evaluate(seed):
    base = seed*1000
    models = {}
    for i,t in enumerate(TASKS):
        data = [episode(t,base+j) for j in range(10)]
        models[i] = Adaptive(data[:8],data[8:])
    for i,t in enumerate(TASKS):
        cases = list(range(base+101,base+104))
        test = [episode(t,c) for c in cases]
        model = models[i]
        modes = {'random':None,'recursive':model,'quadratic':model,'mix':model}
        if i in SOURCE:
            modes['frozen'] = models[SOURCE[i]]
        scores,errors = {},{}
        for m,predictor in modes.items():
            mode = 'mix' if m=='frozen' else m
            runs = test if predictor is None else [episode(t,c,predictor.policy(mode)) for c in cases]
            scores[m] = [float(y[:,-1].sum()*10) for _,y in runs]
            if predictor is not None:
                for (x,_),(ref,_) in zip(runs,test):
                    np.testing.assert_array_equal(x[0,:len(model.my)-1],ref[0,:len(model.my)-1])
                if m!='frozen':
                    errors[m] = model.errors(test,mode)
        save(OUT/f'{t}-{seed}.json',dict(seed=seed,task=t,cases=cases,scores=scores,errors=errors,
            weights=model.weights.tolist(),source=TASKS[SOURCE[i]] if i in SOURCE else None))
        print(t,seed,[round(np.mean(v)) for v in scores.values()],flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        evaluate(seed)
