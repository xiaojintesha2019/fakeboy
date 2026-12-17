"""Consolidate shared feedback laws and learn conditional handoff exceptions."""
import numpy as np
from .chain import coords,difference,step
from .bridge import Capture

OPTIONS = ('common','local','handoff','damped','boost','strong')
FACTORS = {'common':1.,'damped':.5,'boost':1.6,'strong':2.4}
PROBE = .25
AT = 25


def prototype(plans):
    # Aligned coordinates and units are required before aggregating controllers.
    vectors = np.stack([np.r_[p['bridge_gain'],p['bridge_goal']] for p in plans])
    center = np.median(vectors,axis=0)
    return dict(gain=center[:4].tolist(),goal=center[4:].tolist(),
                mad=np.median(abs(vectors-center),axis=0).tolist())


def consolidate(rows,common):
    # One paired comparison per training source and response band.
    groups = {}
    for row in rows:
        key = row['seed'],row['case']
        g = groups.setdefault(key,{})
        if row['mode'] in g:
            raise ValueError('Duplicate comparison')
        g[row['mode']] = row
    bands = {}
    for (seed,case),g in groups.items():
        if set(g)!=set(OPTIONS):
            raise ValueError('Missing counterfactual')
        response = g['common']['estimate']
        if not all(abs(r['estimate']-response)<1e-8 for r in g.values()):
            raise ValueError('Different pre-decision histories')
        band = int(np.digitize(response,[.5,.8,1.35]))
        b = bands.setdefault(band,{})
        delta = [g[m]['credit']-g['common']['credit'] for m in OPTIONS]
        b.setdefault(seed,[]).append((response,delta))
    rules = []
    for band,by_seed in sorted(bands.items()):
        values = np.stack([np.mean([v for _,v in samples],0) for samples in by_seed.values()])
        mean = values.mean(0)
        # Penalise uncertain gains. Aggregate by source to avoid duplicate votes.
        lower = mean-values.std(0)/np.sqrt(len(values))
        j = int(lower.argmax())
        wins = int((values[:,j]>0).sum())
        promote = len(values)>=4 and wins>=.625*len(values) and lower[j]>.005
        samples = [r for vs in by_seed.values() for r,_ in vs]
        rules.append(dict(band=band,center=float(np.median(samples)),sources=list(by_seed),
            candidate=OPTIONS[j],choice=OPTIONS[j] if promote else 'common',
            wins=wins,mean=mean.tolist(),lower=lower.tolist(),
            failures={m:[s for s,d in zip(by_seed,values[:,i]) if d<-.02]
                      for i,m in enumerate(OPTIONS)}))
    return dict(version=1,prototype=common,options=list(OPTIONS),rules=rules)


def choose(bank,response):
    if not np.isfinite(response):
        return 'common'
    for rule in bank['rules']:
        if rule['band']==int(np.digitize(response,[.5,.8,1.35])) and abs(response-rule['center'])<=.55:
            return rule['choice']
    return 'common'


def estimate(before,after,weights):
    free = step(before,0.,weights)
    change = step(before,PROBE,weights)-free
    return float(np.dot(difference(after,free),change)/max(1e-9,change@change))


class Controller:
    def __init__(self,plan,bank,mode):
        self.bank,self.mode = bank,mode
        self.base = Capture(plan,'approach_only')
        self.weights = np.array(plan['weights'])
        self.gain = np.array(bank['prototype']['gain'])
        self.goal = bank['prototype']['goal']
        self.calls = 0
        self.i = 0
        self.selected = None

    def __call__(self,state,dim,rng,memory):
        i = self.i
        self.i += 1
        self.base.mode = 'approach_only'
        if i<AT:
            return self.base(state,dim,rng,memory)
        z = coords(state)
        if i==AT:
            self.before = z
            return np.array([PROBE]),None
        if i==AT+1:
            self.response = estimate(self.before,z,self.weights)
            self.selected = choose(self.bank,self.response) if self.mode=='memory' else self.mode
        if self.selected in ('local','handoff'):
            if self.selected=='handoff':
                self.base.mode = 'full'
            result = self.base(state,dim,rng,memory)
            self.calls += int(self.base.events[-1]=='hold')
            return result
        factor = (1/np.clip(self.response,.35,2.5) if self.selected=='analytic'
                  else FACTORS[self.selected])
        return np.clip([factor*(self.gain@difference(z,self.goal))],-1,1),None
