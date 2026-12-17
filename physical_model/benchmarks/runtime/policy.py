"""Selection is independent of the environment schedule and has no simulator inputs."""
import copy
import torch
from ..central.routing import local_fit
from ..differentiation.evolve import propose,robust

BLOCK = 120
MAX_LEAVES = 4
CAPACITY = 10


def batch(trials):
    entries = [b for trial in trials for b in trial['blocks']]
    if not entries:
        return None
    return tuple(torch.tensor([b[key] for b in entries]) for key in ('x','a','y'))


@torch.no_grad()
def error(model, trials):
    data = batch(trials)
    if data is None:
        return 0.
    x,a,y = data
    return float(((model.step(x,a)-y)*256).norm(dim=1).clamp_max(80).mean())


@torch.no_grad()
def calibrate(base, history):
    # Estimate actuator response from actual displacement and commanded action only.
    result = copy.deepcopy(base)
    data = batch(history)
    if data is None:
        return result
    x,a,y = data
    u = base.motor(a)
    v = (y[:,:2]-x[:,:2])*256
    valid = (u.norm(dim=1)>8) & (v.norm(dim=1)<160)
    if int(valid.sum())>=8:
        scale = ((u*v).sum(1)/u.square().sum(1).clamp_min(1))[valid].median()
        scale = scale.clamp(.4,1.8)
        if abs(float(scale)-1)>.08:
            result.motor.weight.mul_(scale)
            result.motor.bias.mul_(scale)
    return result


def propose_pool(active, archive, history, energy, seed, device,fast=False):
    """Only committed live observations and the original training clips are visible."""
    pool, ledger = {}, {}
    last = history[-12:]
    errors = [error(active,last[:6]),error(active,last[6:])]
    failures = sum(not t['success'] for t in last)
    trigger = min(errors)>4. or failures>=2
    meta = dict(errors=errors,failures=failures,trigger=trigger,before=energy,
                costs=ledger,examples=sum(len(t['blocks']) for t in history))
    if not trigger or energy<1 or not batch(last):
        return pool,meta
    corrected = (copy.deepcopy(active) if fast else calibrate(active,last)).requires_grad_(True)
    if not torch.equal(corrected.motor.weight,active.motor.weight):
        pool['motor'] = corrected
        ledger['motor'] = 1
        energy -= 1
    x0,y0 = archive
    x1,y1 = corrected.examples(*batch(history))
    # Rehearse past unit coordinates, independent of the previous actuator scale.
    repeat = min(20,max(1,len(x0)//(2*len(x1))))
    x = torch.cat((x0,x1.repeat(repeat,1)))
    y = torch.cat((y0,y1.repeat(repeat,1)))
    weights = corrected.routing(x)
    with torch.no_grad():
        severity = (corrected.predict(x)-y).square().mean(1).sqrt().clamp_max(2)
    parent = max(corrected.leaves,key=lambda k:float((severity*weights[k][:,0]).sum()))
    offers = propose(corrected,x,y)
    if offers:
        parent = offers[0]['parent']
    if energy>=2:
        tune = copy.deepcopy(corrected)
        selected = weights[parent][:,0]>.12
        local_fit(tune.leaves[parent],(x[selected],y[selected]),robust,2*BLOCK,seed,device)
        pool['reinforce'] = tune
        ledger['reinforce'] = 2
        energy -= 2
    if energy>=2 and offers and len(active.leaves)<MAX_LEAVES:
        p = offers[0]
        branch = corrected.split(parent,(p['axis'],p['threshold'],p['softness']))
        gates = branch.routing(x)
        for i in range(2):
            key = parent+str(i)
            idx = gates[key][:,0]>.12
            local_fit(branch.leaves[key],(x[idx],y[idx]),robust,BLOCK,seed+i,device)
        pool['split'] = branch
        meta['split'] = p
        ledger['split'] = 2
        energy -= 2
    if energy>=2 and active.siblings():
        pair = min(active.siblings(),key=lambda k:float(weights[k].mean()))
        keep = '0' if weights[pair+'0'].mean()>=weights[pair+'1'].mean() else '1'
        compact = corrected.collapse(pair,keep)
        idx = weights[pair][:,0]>.12
        with torch.no_grad():
            target = .65*y[idx]+.35*corrected.predict(x[idx])
        local_fit(compact.leaves[pair],(x[idx],target),robust,2*BLOCK,seed+5,device)
        pool['merge'] = compact
        ledger['merge'] = 2
    return pool,meta


@torch.no_grad()
def response(model,blocks,current):
    """Estimate command response from only the last completed observation cycle."""
    if len(blocks)<3:
        return current
    x,a,y = batch([dict(blocks=blocks)])
    command = model.motor(a)/current
    measured = (y[:,:2]-x[:,:2])*256
    valid = (command.norm(dim=1)>8)&(measured.norm(dim=1)<160)
    if int(valid.sum())<3:
        return current
    gain = ((command*measured).sum(1)/command.square().sum(1).clamp_min(1))[valid]
    estimate = float(gain.median().clamp(.4,1.8))
    if abs(estimate-current)<.12:
        return current
    return 1. if abs(estimate-1)<.09 else estimate


def summarize(model,trials,live):
    return dict(hits=sum(int(t['success']) for t in trials),
                steps=sum(t['n'] for t in trials), error=error(model,live),
                leaves=len(model.leaves))


def decide(stats):
    """Success has priority. A simpler model can win a near tie."""
    base = stats['active']
    def value(d):
        return d['hits']-.012*d['error']-.0004*d['steps']-.018*d['leaves']
    if 'previous' in stats:
        old = stats['previous']
        if old['hits']>=base['hits']+2 or (
                old['hits']>=base['hits'] and base['error']>old['error']*1.45):
            return 'previous'
    eligible = {k:v for k,v in stats.items() if k not in ('previous','active')
                and v['hits']>=base['hits'] and v['error']<=base['error']*1.20}
    if not eligible:
        return 'active'
    winner = max(eligible,key=lambda k:value(eligible[k]))
    return winner if value(eligible[winner])>value(base)+.012 else 'active'


def replenish(meta, live):
    return min(CAPACITY,meta['before']-sum(meta['costs'].values())+
               2+sum(t['success'] for t in live)//4)
