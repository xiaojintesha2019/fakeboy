"""Typed relations connecting evidence, sparse inverse models and hard vetoes."""
from itertools import combinations
import numpy as np
from .constraints import Guard,matches

NAMES = ('one','request','offset','response')
LIMIT = .12


def terms():
    names = list(NAMES)
    for i,j in combinations(range(1,4),2):
        names.append(NAMES[i]+'*'+NAMES[j])
    for j in range(1,4):
        for i in range(4):
            if i!=j:
                names.append(NAMES[i]+'/'+NAMES[j])
    return names


def feature(name,x):
    for op in ('*','/'):
        if op in name:
            a,b = [x[...,NAMES.index(t)] for t in name.split(op)]
            if op=='*':
                return a*b
            if np.any(abs(b)<LIMIT):
                raise ValueError('Undefined or ill-conditioned ratio')
            return a/b
    return x[...,NAMES.index(name)]


def learn(rows,contract):
    Guard(contract,'cartpole-swingup')
    x = np.array([[1,r['effect'],r['offset'],r['response']] for r in rows])
    y = np.array([r['command'] for r in rows])
    groups = np.array([r['seed'] for r in rows])
    if len(set(groups))<4 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Insufficient evidence')
    allowed,blocked = [],[]
    for name in terms():
        # The desired effect and estimated offset may legitimately be zero.
        if '/' in name and name.split('/')[1] in ('request','offset'):
            blocked.append(name)
        else:
            allowed.append(name)
    design = np.column_stack([feature(k,x) for k in allowed])
    best = None
    scores = []
    for size in (1,2,3):
        for subset in combinations(range(len(allowed)),size):
            a = design[:,subset]
            errors = []
            for seed in np.unique(groups):
                mask = groups==seed
                coef = np.linalg.lstsq(a[~mask],y[~mask],rcond=None)[0]
                errors.append(float(np.mean((a[mask]@coef-y[mask])**2)))
            mse = float(np.mean(errors))
            score = mse+size*1e-5
            scores.append(score)
            if best is None or score<best[0]:
                best = (score,mse,[allowed[i] for i in subset],np.linalg.lstsq(a,y,rcond=None)[0].tolist())
    _,mse,names,coeff = best
    edges = [['episodes','supports','inverse'],['inverse','generates','correct'],
             ['common','requests','correct'],['observation','requires','rotation'],
             ['inverse','requires','identifiable'],['correct','requires','bounded']]
    edges += [[k,'contributes','inverse'] for k in names]
    edges += [['zero_denominator','forbids',k] for k in blocked]
    edges += [[f'lock{i}','forbids','drive'] for i in range(len(contract['interlock']['rules']))]
    return dict(version=1,edges=edges,contract=contract,inputs=list(NAMES),coeff=coeff,mse=mse,
                sources=sorted(set(groups.tolist())),samples=len(rows),searched=len(scores),
                limits=[float(min(x[:,3])),float(max(x[:,3]))])


class Network:
    def __init__(self,spec):
        self.guard = Guard(spec['contract'],'cartpole-swingup')
        self.spec = spec
        self.link = {}
        for a,rel,b in spec['edges']:
            self.link.setdefault((rel,b),[]).append(a)
        self.names = self.link['contributes','inverse']
        self.locks = self.link['forbids','drive']
        required = {('episodes','supports','inverse'),('inverse','generates','correct'),
                    ('common','requests','correct'),('observation','requires','rotation'),
                    ('inverse','requires','identifiable'),('correct','requires','bounded')}
        if spec['version']!=1 or not required.issubset(map(tuple,spec['edges'])):
            raise ValueError('Missing dependencies')
        if self.locks!=[f'lock{i}' for i in range(len(self.guard.rules))]:
            raise ValueError('Incomplete safety links')
        if any(n not in terms() or ('/' in n and not n.endswith('/response')) for n in self.names):
            raise ValueError('Unsafe expression')
        if len(self.names)!=len(spec['coeff']) or not np.isfinite(spec['coeff']).all():
            raise ValueError('Malformed skill')
        self.trace = []

    def veto(self,trip,reset):
        # Any nonzero command is forbidden under trip, latch or reset.
        conditions = [(int(trip),int(self.guard.latched),int(reset),p,1-p,0) for p in (0,1)]
        reasons = [node for node,rule in zip(self.locks,self.guard.rules)
                   if any(matches(rule,b) for b in conditions)]
        if reasons:
            self.trace.append(reasons)
            self.guard.allow([0.],trip,reset)
            return True
        return False

    def command(self,state,request,offset,response,trip=False,reset=False):
        if type(trip)!=bool or type(reset)!=bool or not self.guard.observation(state):
            self.guard.latched = True
            self.trace.append(['invalid_input'])
            return None
        if self.veto(trip,reset):
            return None
        x = np.array([1.,request,offset,response])
        if not np.isfinite(x).all() or response<LIMIT:
            self.trace.append(['identifiable'])
            return None
        result = float(np.dot(self.spec['coeff'],[feature(k,x) for k in self.names]))
        if not np.isfinite(result):
            return None
        action = float(np.clip(result,-1,1))
        return action if self.guard.allow([action]) else None
