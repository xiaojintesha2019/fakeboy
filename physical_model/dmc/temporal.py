"""Temporal evidence can trigger a warning, never a certified prohibition."""
from .constraint_eval import OUT,episode,TASKS,Guard,save,json,np


def residual(before,after,guard,dt):
    def angle(x):
        return np.arctan2(x[:,guard.j],x[:,guard.i])
    change = angle(after)-angle(before)
    return np.abs(np.angle(np.exp(1j*(change-.5*dt*(before[:,-1]+after[:,-1])))))


def collect(bank,task,ids,dt=.1):
    guard = Guard(bank,task)
    scores = []
    for i in ids:
        x,_ = episode(task,i)
        s = x[:,:-1]
        damaged = s[1:].copy()
        damaged[:,[guard.i,guard.j]] *= -1
        scores.append(np.stack([residual(s[:-1],s[1:],guard,dt),residual(s[:-1],damaged,guard,dt)]))
    return np.concatenate(scores,axis=1)


def run():
    bank = json.loads((OUT/'bank.json').read_text())
    clean,_ = collect(bank,TASKS[0],range(411000,411004))
    bound = float(max(clean))
    report = dict(bound=bound,support=len(clean),status='warning')
    for task in TASKS[:3]:
        valid,flipped = collect(bank,task,range(431000,431008))
        report[task] = dict(pairs=len(valid),false_alarm=int((valid>bound).sum()),
                            missed=int((flipped<=bound).sum()))
    print(save(OUT/'temporal.json',report))
    from .run import suite,REPEAT
    task = TASKS[2]
    dt = suite.load(*task.split('-')).control_timestep()*REPEAT
    valid,flipped = collect(bank,task,range(441000,441008),dt)
    print(save(OUT/'timing.json',dict(task=task,dt=dt,pairs=len(valid),
               false_alarm=int((valid>bound).sum()),missed=int((flipped<=bound).sum()))))


if __name__=='__main__':
    run()
