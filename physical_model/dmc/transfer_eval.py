"""Hold DMC skill parameters fixed across Gymnasium environments."""
import json
import gymnasium as gym
import numpy as np
from .mapping import identify
from .run import ROOT
from .skill_eval import save

OUT = ROOT/'results'/'transfer'
GAIN = np.array(json.loads((ROOT/'results/experience/bank.json').read_text())['prototype']['gain'])
# Length is measured in units of the default pole half-length.
TASKS = dict(standard=(1,1,1,False),short=(.5,1,1,False),long=(2.,1,1,False),
             heavy=(1.,5,1,False),reverse=(1,1,-1,False),shuffle=(1,1,1,True),
             combined=(1.5,3,-1,True),mujoco=(1,1,1,False),mujoco_hidden=(1,1,-1,True))
MODES = ('frozen','mapped','local','select')


class Plant:
    def __init__(self,name,seed):
        length,mass,self.sign,shuffle = TASKS[name]
        self.discrete = not name.startswith('mujoco')
        self.env = gym.make('CartPole-v1' if self.discrete else 'InvertedPendulum-v5')
        self.cap = self.env.spec.max_episode_steps
        self.order = np.arange(4)
        if shuffle:
            rng = np.random.default_rng(seed)
            while np.all(self.order==np.arange(4)):
                self.order = rng.permutation(4)
        if self.discrete:
            e = self.env.unwrapped
            e.length *= length
            e.masspole *= mass
            e.total_mass = e.masspole+e.masscart
            e.polemass_length = e.masspole*e.length

    def read(self,x):
        if self.discrete:
            x = x[[0,2,1,3]]
        return x[self.order]

    def reset(self,seed):
        return self.read(self.env.reset(seed=seed)[0])

    def step(self,u):
        action = int(self.sign*u>=0) if self.discrete else np.array([self.sign*np.clip(u,-1,1)])
        x,_,d,t,_ = self.env.step(action)
        return self.read(x),d or t


def probe(plant,seed):
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(4):
        x = plant.reset(seed+i)
        for _ in range(12):
            u = float(rng.choice([-1.,1.])) if plant.discrete else rng.uniform(-.15,.15)
            y,done = plant.step(u)
            samples.append((x,u,y))
            x = y
            if done:
                break
    return identify(samples,GAIN),len(samples)


def evaluate(name,seed):
    plant = Plant(name,seed)
    try:
        skill,n = probe(plant,seed)
        choice = 'mapped' if skill['radius']<1 else 'local'
        ks = dict(frozen=GAIN,mapped=skill['mapped'],local=skill['local'])
        scores = {}
        for m,k in ks.items():
            steps = []
            for j in range(6):
                state = plant.reset(seed+100+j)
                for i in range(plant.cap):
                    state,done = plant.step(k@state)
                    if done:
                        break
                steps.append(i+1)
            scores[m] = steps
        scores['select'] = scores[choice]
        return dict(task=name,seed=seed,truth=np.argsort(plant.order).tolist(),sign=plant.sign,
                    cap=plant.cap,probe=n,skill=skill,choice=choice,steps=scores)
    finally:
        plant.env.close()


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    for name in TASKS:
        rows = [evaluate(name,820000+1000*i) for i in range(5)]
        save(OUT/f'{name}.json',rows)
        print(name,[round(float(np.mean([r['steps'][m] for r in rows])),1) for m in MODES],
              sum(r['skill']['order']==r['truth'] and r['sign']==r['skill']['direction'] for r in rows),
              [r['choice'] for r in rows],flush=True)
