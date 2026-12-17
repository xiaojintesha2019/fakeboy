"""Probe-based skill induction. Only the plant receives the disturbance parameters."""
from .experience_eval import OUT as PREV,SRC,TEST,HISTORY,save,np,json,episode,TASKS
from .experience import AT,PROBE,estimate,choose,FACTORS
from .bridge import Capture
from .chain import coords,difference
from .knowledge import Guard,Network,learn,LIMIT

OUT = PREV.parent/'knowledge'
CONTRACT = json.loads((PREV.parent/'constraints/bank.json').read_text())
COMMON = json.loads((PREV/'bank.json').read_text())
CASES = [(1.,0.),(.7,.085),(1.35,-.09),(1.75,.12)]
MODES = ('memory','gain','analytic','generated','protected')


def run(plan,case,gain,bias,mode,spec=None,command=None):
    base = Capture(plan,'approach_only')
    net = Network(spec) if spec else None
    guard = net.guard if net else Guard(CONTRACT,TASKS[1])
    weights = np.array(plan['weights'])
    effects = []
    previous = None
    calls = 0
    def actor(state,dim,rng,mem):
        nonlocal previous,calls
        if not guard.observation(state):
            raise ValueError('Invalid observation')
        i = calls
        calls+=1
        if i<AT:
            u = base(state,dim,rng,mem)[0][0]
        else:
            z = coords(state)
            if AT<i<=AT+3:
                effects.append(estimate(previous,z,weights)*PROBE)
            previous = z
            if i==AT:
                u = PROBE
            elif i==AT+1:
                u = -PROBE
            elif mode=='collect':
                u = command if i==AT+2 else 0.
            else:
                offset = sum(effects[:2])/2
                response = (effects[0]-effects[1])/(2*PROBE)
                desired = np.dot(COMMON['prototype']['gain'],difference(z,COMMON['prototype']['goal']))
                if mode=='memory':
                    u = desired*FACTORS[choose(COMMON,response)]
                elif mode=='gain':
                    u = desired/max(LIMIT,response)
                elif mode=='analytic':
                    u = (desired-offset)/max(LIMIT,response)
                else:
                    u = net.command(state,desired,offset,response,
                                    trip=mode=='protected' and i==46,
                                    reset=mode=='protected' and i==49)
                    if u is None:
                        return np.zeros(1),None
        u = float(np.clip(u,-1,1))
        if not guard.allow([u]):
            return np.zeros(1),None
        actual = u if i<AT else np.clip(u*gain+bias,-1,1)
        return np.array([actual]),None
    x,y = episode(TASKS[1],case,actor)
    if mode=='collect':
        return dict(case=case,command=command,effect=effects[2],offset=sum(effects[:2])/2,
                    response=(effects[0]-effects[1])/(2*PROBE))
    if mode=='protected':
        assert len(net.trace)==4 and not np.any(x[46:50,-1])
    return dict(case=case,mode=mode,reward=float(y[:,-1].sum()*10),end=bool((x[-20:,1]>.95).all()),
                probe=effects[:2],veto=len(net.trace))


def train():
    rows = []
    for s in HISTORY:
        plan = json.loads((SRC/f'bridge-{s}.json').read_text())
        rng = np.random.default_rng(s)
        for j in range(10):
            g,b,u = rng.uniform([.5,-.15,-.35],[2.,.15,.35])
            rows.append(dict(seed=s,**run(plan,s*1000+970+j,g,b,'collect',command=u)))
    rows = save(OUT/'episodes.json',rows)
    spec = save(OUT/'network.json',learn(rows,CONTRACT))
    print(Network(spec).names,spec['coeff'],spec['mse'],flush=True)
    return spec


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    spec = train()
    for s in TEST:
        plan = json.loads((PREV/f'plan-{s}.json').read_text())
        rows = [dict(condition=j,**run(plan,s*1000+970+i,g,b,m,spec))
                for i in range(2) for j,(g,b) in enumerate(CASES) for m in MODES]
        save(OUT/f'trials-{s}.json',rows)
        print(s,[round(np.mean([r['reward'] for r in rows if r['mode']==m]),1) for m in MODES],flush=True)
