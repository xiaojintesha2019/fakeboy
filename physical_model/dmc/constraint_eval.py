"""Independent state checks and paired fault-injection runs on the skill controller."""
import json
from .constraints import DOMAIN,Guard,forbidden,learn_interlock,discover,np
from .experience_eval import OUT as OLD,TEST,Controller,episode,TASKS,save

OUT = OLD.parent/'constraints'


def make_bank():
    ids = np.random.default_rng(192).choice(len(DOMAIN),16,replace=False)
    lock = learn_interlock([(DOMAIN[i],forbidden(DOMAIN[i])) for i in ids])
    states = np.concatenate([episode(TASKS[0],411000+i)[0][:,:5] for i in range(4)])
    return dict(scope='planar-rotation-v1',candidates=discover(states),interlock=lock,
                sampled_ids=ids.tolist(),low=states.min(0).tolist(),high=states.max(0).tolist())


def check_states(bank,task):
    guard = Guard(bank,task)
    counts = dict(valid=0,false_alarm=0,range_alarm=0,radial_missed=0,phase_missed=0)
    for i in range(8):
        for state in episode(task,421000+i)[0][:,:-1]:
            counts['valid']+=1
            counts['false_alarm']+=int(not guard.observation(state))
            if len(state)==5:
                counts['range_alarm']+=int(((state<bank['low'])|(state>bank['high'])).any())
            radial = state.copy()
            radial[[guard.i,guard.j]] *= 1.01
            counts['radial_missed']+=int(guard.observation(radial))
            phase = state.copy()
            phase[[guard.i,guard.j]] *= -1
            counts['phase_missed']+=int(guard.observation(phase))
    return counts


def trial(seed,case,mode,bank):
    plan = json.loads((OLD/f'plan-{seed}.json').read_text())
    memory = json.loads((OLD/'bank.json').read_text())
    actor = Controller(plan,memory,'memory')
    guard = Guard(bank,TASKS[1])
    events = []
    def policy(state,dim,rng,mem):
        i = actor.i
        if mode!='bare' and not guard.observation(state):
            raise ValueError('Quarantine inconsistent feedback')
        u,m = actor(state,dim,rng,mem)
        if mode in ('guard','unprotected'):
            if i==34:
                u = np.array([1.25])
            if i in (35,36,37,60,61,62):
                u = np.array([-.5])
            if i in (38,63):
                u = np.zeros(1)
        injecting = mode in ('guard','unprotected')
        trip,reset = injecting and i==60,injecting and i in (37,38,62,63)
        if mode!='bare':
            accepted = guard.allow(u,trip,reset)
            if not accepted:
                events.append(i)
                if mode!='unprotected':
                    # Simulated inhibit. A zero drive is not a physical brake.
                    u = np.zeros(1)
        return np.clip(u,-1,1),m
    x,y = episode(TASKS[1],case,policy)
    return dict(seed=seed,case=case,mode=mode,events=events,reward=float(y[:,-1].sum()*10),
                sent=[float(x[i,-1]) for i in events]),x,y


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    bank = save(OUT/'bank.json',make_bank())
    checks = {t:check_states(bank,t) for t in TASKS[:3]}
    rows = []
    for s in TEST:
        for j in range(2):
            group = [trial(s,s*1000+950+j,m,bank) for m in ('bare','clean','unprotected','guard')]
            for a,b in zip(group[0][1:],group[1][1:]):
                np.testing.assert_array_equal(a,b)
            assert group[1][0]['events']==[]
            for r,_,_ in group[2:]:
                assert r['events']==[34,35,36,37,60,61,62]
            assert not any(group[-1][0]['sent'])
            rows.extend(r for r,_,_ in group)
    save(OUT/'trials.json',rows)
    scores = {m:float(np.mean([r['reward'] for r in rows if r['mode']==m]))
              for m in ('bare','clean','unprotected','guard')}
    print(save(OUT/'audit.json',dict(checks=checks,scores=scores,episodes=len(rows))))


if __name__=='__main__':
    run()
