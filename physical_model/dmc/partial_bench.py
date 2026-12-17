"""Transfer a DMC common skill using only observed position and action history."""
import gymnasium as gym
import popgym
import numpy as np
import json
from .general_bench import OUT,ROOT,save

GAIN = np.array(json.loads((ROOT/'results/experience/bank.json').read_text())['prototype']['gain'])


def dynamics():
    # Two consecutive displacements yield velocity change without simulator state.
    env = gym.make('popgym-PositionOnlyCartPoleEasy-v0')
    rng = np.random.default_rng(660)
    a,b = [],[]
    for i in range(64):
        x,_ = env.reset(seed=660000+i)
        last = None
        while True:
            u = int(rng.integers(2))
            y,_,d,tr,_ = env.step(u)
            v = (y-x)/.02
            if last is not None:
                a.append(last)
                b.append(v)
            last = np.r_[x,v,2*u-1]
            x = y
            if d or tr:
                break
    env.close()
    f = np.zeros((4,5))
    f[:2,:2] = np.eye(2)
    f[:2,2:4] = .02*np.eye(2)
    f[2:] = np.linalg.lstsq(a,b,rcond=None)[0].T
    return f,len(a)+64


def trial(env,seed,mode,f):
    x,_ = env.reset(seed=seed)
    prev = x
    z = np.zeros(4)
    p = np.eye(4)*.001
    total = 0.
    count = 0
    while True:
        if mode=='observer':
            k = p[:,:2]@np.linalg.inv(p[:2,:2]+np.eye(2)*.01)
            z += k@(x-z[:2])
            p -= k@p[:2]
        else:
            z[:2] = x
            z[2:] = (x-prev)/.02 if mode=='difference' else 0.
        action = int(GAIN@z>=0)
        prev = x
        x,r,d,tr,_ = env.step(action)
        count += 1
        total += r
        if d or tr:
            return [count,total]
        if mode=='observer':
            z = f[:,:4]@z+f[:,4]*(2*action-1)
            p = f[:,:4]@p@f[:,:4].T+np.eye(4)*1e-6


if __name__=='__main__':
    f,n = dynamics()
    rows = {}
    for noise in ('','Noisy'):
        for level in ('Easy','Medium','Hard'):
            task = f'popgym-{noise}PositionOnlyCartPole{level}-v0'
            env = gym.make(task)
            rows[task] = {m:[trial(env,661000+i,m,f) for i in range(30)]
                          for m in ('none','difference','observer')}
            print(task,[np.mean(v,axis=0).round(3).tolist() for v in rows[task].values()])
            env.close()
    save(OUT/'partial.json',dict(gain=GAIN.tolist(),train_steps=n,dynamics=f.tolist(),scores=rows))
