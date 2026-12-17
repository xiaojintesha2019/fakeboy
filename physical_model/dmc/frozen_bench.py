"""Use one previously stored plan and frozen inverse skill on new DMC starts."""
from .general_bench import SEEDS,TASKS,episode,save,json,OUT,ROOT,np
from .knowledge_eval import Network,COMMON,estimate,coords,difference,AT,PROBE,Capture


def play(task,case,calibrate):
    plan = json.loads((ROOT/'results/experience/plan-307.json').read_text())
    network = Network(json.loads((ROOT/'results/knowledge/network.json').read_text()))
    swing = Capture(plan,'approach_only')
    common = COMMON['prototype']
    effect = []
    before = None
    count = 0
    def policy(state,dim,rng,mem):
        nonlocal count,before
        i = count
        count += 1
        if task==TASKS[1] and i<AT:
            return swing(state,dim,rng,mem)
        z = coords(state)
        request = common['gain']@difference(z,common['goal'])
        action = np.clip(request,-1,1)
        if calibrate:
            if i in (AT+1,AT+2):
                effect.append(estimate(before,z,np.array(plan['weights']))*PROBE)
            before = z
            if i in (AT,AT+1):
                action = PROBE if i==AT else -PROBE
            elif i>AT+1:
                action = network.command(state,request,sum(effect)/2,(effect[0]-effect[1])/(2*PROBE))
                if action is None:
                    raise ValueError('Calibration rejected')
        return np.array([action]),None
    return float(episode(task,case,policy)[1][:,-1].sum()*10)


if __name__=='__main__':
    scores = {}
    for t in TASKS[:2]:
        scores[t] = {m:[play(t,s*1000+i,m=='calibrated') for s in SEEDS for i in range(101,104)]
                     for m in ('common','calibrated')}
        print(t,[np.mean(v) for v in scores[t].values()])
    save(OUT/'frozen.json',scores)
