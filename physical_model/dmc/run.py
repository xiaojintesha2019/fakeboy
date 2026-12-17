"""Low-data transfer of recursive growth to official state-based DMC tasks."""
import argparse
import json
from pathlib import Path
import numpy as np
from dm_control import suite
from ..hierarchy.learn import grow, fit
from ..hierarchy.runtime import layer_output

ROOT = Path(__file__).parent
TASKS = ('cartpole-balance','cartpole-swingup','pendulum-swingup',
         'reacher-easy','reacher-hard','walker-stand','walker-walk','walker-run')
MODES = ('random','linear','quadratic','recursive')
SEEDS = (11,23,47)
REPEAT = 10
HORIZON = 5
COUNT = 64


def obs(t):
    return np.concatenate([np.ravel(v) for v in t.observation.values()])


def episode(task, seed, policy=None):
    domain, name = task.split('-')
    env = suite.load(domain, name, task_kwargs={'random':seed})
    rng = np.random.default_rng(seed+1000000)
    dim = env.action_spec().shape[0]
    t = env.reset()
    x, y = [], []
    memory = None
    while not t.last():
        state = obs(t)
        if policy is None:
            action = rng.uniform(-1,1,dim)
        else:
            action, memory = policy(state, dim, rng, memory)
        reward = 0.
        for _ in range(REPEAT):
            t = env.step(action)
            reward += t.reward
        x.append(np.r_[state,action])
        y.append(np.r_[obs(t)-state,reward/REPEAT])
    assert len(x)*REPEAT == 1000
    return np.stack(x), np.stack(y)


def poly(x):
    i,j = np.triu_indices(x.shape[-1])
    return np.concatenate((x,x[...,i]*x[...,j]),axis=-1)


def split(data):
    x,y = (np.concatenate(v) for v in zip(*data))
    first = np.zeros(len(x),bool)
    first[::1000//REPEAT] = True
    return x,y,first


class Model:
    def __init__(self,train,valid):
        a,b,_ = split(train)
        self.mx,self.sx = a.mean(0),a.std(0).clip(.01)
        self.my,self.sy = b.mean(0),b.std(0).clip(.01)
        def norm(dataset):
            x,y,first = split(dataset)
            return (x-self.mx)/self.sx,(y-self.my)/self.sy,first,None
        tr = norm(train)
        base = {'units':[{'id':str(i)} for i in range(a.shape[1])]}
        spec,self.log = grow(base,tr,norm(valid))
        self.linear = np.array(spec['readout'])
        self.quad = fit(poly(tr[0]),tr[1])
        self.layers = [{k:np.array(v) for k,v in layer.items()
                        if k in ('pairs','encoder','offset','linear','output')}
                       for layer in spec['layers']]

    def predict(self,mode,raw,memory):
        x = (raw-self.mx)/self.sx
        w = self.linear
        if mode == 'quadratic':
            x,w = poly(x),self.quad
        pred = x@w[1:]+w[0]
        updated = []
        if mode == 'recursive':
            for i,layer in enumerate(self.layers):
                h = np.zeros_like(x) if memory is None else memory[i]
                z = layer_output(x,h,layer)
                pred += z@layer['output']
                updated.append(.55*h+.45*x)
                x = np.concatenate((x,z),axis=-1)
        return pred*self.sy+self.my,updated

    def policy(self,mode):
        def choose(state,dim,rng,memory):
            actions = rng.uniform(-1,1,(HORIZON,COUNT,dim))
            actions[:,0] = 0.
            s = np.broadcast_to(state,(COUNT,len(state)))
            score = np.zeros(COUNT)
            for j,act in enumerate(actions):
                y,memory = self.predict(mode,np.column_stack((s,act)),memory)
                if j == 0:
                    after = memory
                score += .95**j*y[:,-1].clip(0,1)
                s = s+y[:,:-1]
                s = self.mx[:-dim]+(s-self.mx[:-dim]).clip(-4*self.sx[:-dim],4*self.sx[:-dim])
            best = int(score.argmax())
            return actions[0,best],[v[best] for v in after]
        return choose

    def errors(self,data,mode):
        errors = []
        for x,y in data:
            memory = None
            for a,b in zip(x,y):
                p,memory = self.predict(mode,a,memory)
                errors.append(((p-b)/self.sy)**2)
        e = np.stack(errors)
        return dict(state=float(e[:,:-1].mean()),reward=float(e[:,-1].mean()))


def evaluate(task,seed):
    base = seed*1000
    train = [episode(task,base+i) for i in range(8)]
    valid = [episode(task,base+i) for i in range(8,10)]
    model = Model(train,valid)
    cases = list(range(base+100,base+103))
    test = [episode(task,i) for i in cases]
    returns,errors = {},{}
    for mode in MODES:
        data = test if mode=='random' else [episode(task,i,model.policy(mode)) for i in cases]
        for (x,_),(ref,_) in zip(data,test):
            np.testing.assert_array_equal(x[0,:len(model.my)-1],ref[0,:len(model.my)-1])
        returns[mode] = [float(y[:,-1].sum()*REPEAT) for x,y in data]
        if mode!='random':
            errors[mode] = model.errors(test,mode)
    return dict(task=task,seed=seed,cases=cases,growth=model.log,returns=returns,errors=errors,
                rewards_seen=[int(np.count_nonzero(y[:,-1])) for _,y in train])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for task in args.tasks:
        for seed in SEEDS:
            path = args.out/f'{task}-{seed}.json'
            if path.exists() and not args.verify:
                raise FileExistsError(path)
            result = evaluate(task,seed)
            if args.verify:
                assert json.loads(path.read_text())==result
            else:
                path.write_text(json.dumps(result,indent=2,allow_nan=False))
            print(task,seed,[round(np.mean(v),2) for v in result['returns'].values()],flush=True)
