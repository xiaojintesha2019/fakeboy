"""Test the saved swing-up trajectory under a change present from the first step."""
from .transfer_eval import OUT,ROOT,np,json,save,GAIN
from .frozen_bench import Capture,difference,coords,AT,PROBE,estimate,episode
from .run import TASKS


def evaluate(strength,case,adapt):
    plan = json.loads((ROOT/'results/experience/plan-307.json').read_text())
    goal = json.loads((ROOT/'results/experience/bank.json').read_text())['prototype']['goal']
    actor = Capture(plan,'approach_only')
    probes = []
    last = None
    ratio = 1.
    i = 0
    def control(state,dim,rng,mem):
        nonlocal i,last,ratio
        z = coords(state)
        if adapt and i in (1,2):
            probes.append(estimate(last,z,np.array(plan['weights']))*PROBE)
        if adapt and i<2:
            last = z
            u = PROBE if i==0 else -PROBE
        else:
            if adapt and i==2:
                ratio = (probes[0]-probes[1])/(2*PROBE)
                if abs(ratio)<.1:
                    raise ValueError('Insufficient actuator response')
            if len(actor.events)<AT:
                u = actor(state,dim,rng,None)[0][0]
            else:
                u = GAIN@difference(z,goal)
            u = np.clip(u/ratio,-1,1)
        i+=1
        return np.array([np.clip(u*strength,-1,1)]),None
    x,y = episode(TASKS[1],case,control)
    return dict(case=case,gain=strength,adapt=adapt,estimate=ratio,
                reward=float(y[:,-1].sum()*10),stable=bool((x[-20:,1]>.95).all()))


if __name__=='__main__':
    rows = []
    for g in (1.,-1.,.7,1.3):
        for adapt in (False,True):
            data = [evaluate(g,830000+i,adapt) for i in range(10)]
            print(g,adapt,np.mean([r['reward'] for r in data]),sum(r['stable'] for r in data))
            rows.extend(data)
    save(OUT/'swing.json',rows)
