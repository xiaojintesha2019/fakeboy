"""Reward-gradient adaptation on hidden goals. No access to simulator targets."""
import numpy as np
import metaworld
from .general_bench import OUT,save


def trial(env,task,seed,adapt):
    env.set_task(task)
    x,_ = env.reset(seed=seed)
    assert not x[-3:].any()
    rng = np.random.default_rng(seed)
    evidence = []
    start = x.tolist()
    first = None
    for i in range(160):
        if i%8==0:
            u = rng.uniform(-1.,1.,3)
        if adapt and i>=24:
            xy = np.asarray(evidence[-50:])
            delta = xy[:,:3]-x[:3]
            a = np.column_stack((np.ones(len(xy)),delta,(delta**2).sum(1)))
            coefs = np.linalg.solve(a.T@a+np.diag([1e-7,1e-6,1e-6,1e-6,1e-5]),a.T@xy[:,3])
            u = coefs[1:4]/max(.01,np.linalg.norm(coefs[1:4]))
        x,r,d,tr,info = env.step(np.r_[u,0.])
        evidence.append(np.r_[x[:3],r])
        if info['success']:
            first=i+1
            break
        if d or tr:
            break
    return start,first


if __name__=='__main__':
    bench = metaworld.ML1('reach-v3',seed=790)
    env = bench.test_classes['reach-v3']()
    rows=[]
    for i,t in enumerate(bench.test_tasks):
        a,b = [trial(env,t,792000+i,m) for m in (False,True)]
        np.testing.assert_allclose(a[0],b[0],atol=1e-6)
        rows.append(dict(task=i,random=a[1],adapt=b[1]))
    env.close()
    save(OUT/'reach.json',dict(trials=rows))
    print(len(rows),[sum(r[k] is not None for r in rows) for k in ('random','adapt')])
