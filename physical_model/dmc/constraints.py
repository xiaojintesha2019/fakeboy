"""Scoped negative memory. Empirical candidates never override the simulator contract."""
from itertools import combinations, product
import numpy as np

FIELDS = ('trip','latched','reset','positive','negative','service')
DOMAIN = tuple(product((0,1),repeat=len(FIELDS)))
SCHEMA = {'cartpole-balance':(5,1,2),'cartpole-swingup':(5,1,2),
          'pendulum-swingup':(3,0,1)}


def forbidden(bits):
    """Specification for a synthetic bidirectional drive. Reset consumes a cycle."""
    trip,latched,reset,pos,neg,_ = bits
    return bool((pos and neg) or ((trip or latched or reset) and (pos or neg)))


def matches(rule,bits):
    return all(bits[FIELDS.index(k)]==v for k,v in rule.items())


def denies(rules,bits):
    return any(matches(rule,bits) for rule in rules)


def propose(labels):
    # Minimal conjunctions supported by at least two distinct rejected examples.
    rules = []
    for size in (1,2,3):
        for keys in combinations(FIELDS,size):
            for values in product((0,1),repeat=size):
                rule = dict(zip(keys,values))
                if any(old.items()<=rule.items() for old in rules):
                    continue
                hit = [v for bits,v in labels.items() if matches(rule,bits)]
                if len(hit)>=2 and all(hit):
                    rules.append(rule)
    return rules


def learn_interlock(samples):
    labels = {}
    for bits,label in samples:
        if bits not in DOMAIN or type(label)!=bool:
            raise ValueError('Bad observation')
        if bits in labels and labels[bits]!=label:
            raise ValueError('Conflicting evidence')
        labels[bits] = label
    history = []
    while True:
        rules = propose(labels)
        bad = [b for b in DOMAIN if denies(rules,b)!=forbidden(b)]
        history.append(dict(rules=rules,samples=len(labels),
            over=sum(not forbidden(b) for b in bad),miss=sum(forbidden(b) for b in bad)))
        if not bad:
            return dict(scope='sim-drive-v1',fields=list(FIELDS),rules=rules,history=history)
        # Ask the specification for separating counterexamples, including support
        # when the learner has not yet seen a second positive example.
        b = next((x for x in bad if x not in labels),None)
        if b is None:
            b = next((x for x in DOMAIN if x not in labels),None)
        if b is None:
            raise ValueError('No consistent certificate')
        labels[b] = forbidden(b)
        history[-1]['counterexample'] = list(b)


def discover(states):
    x = np.asarray(states,float)
    if x.ndim!=2 or len(x)<3 or not np.isfinite(x).all():
        raise ValueError('Invalid training observations')
    found = []
    for i,j in combinations(range(x.shape[1]),2):
        length = np.hypot(x[:,i],x[:,j])
        if np.ptp(length)<1e-10 and min(np.ptp(x[:,i]),np.ptp(x[:,j]))>.01:
            found.append(dict(columns=[i,j],norm=float(np.median(length))))
    return found


class Guard:
    def __init__(self,bank,task):
        lock = bank['interlock']
        if task not in SCHEMA or bank['scope']!='planar-rotation-v1':
            raise ValueError('Unrecognised observation contract')
        if lock['scope']!='sim-drive-v1' or lock['fields']!=list(FIELDS):
            raise ValueError('Unrecognised drive contract')
        if any(denies(lock['rules'],b)!=forbidden(b) for b in DOMAIN):
            raise ValueError('Invalid interlock certificate')
        if not any(r['columns']==[1,2] and abs(r['norm']-1)<1e-10 for r in bank['candidates']):
            raise ValueError('Expected planar rotation missing')
        self.rules = tuple(dict(r) for r in lock['rules'])
        self.shape,self.i,self.j = SCHEMA[task]
        self.latched = False

    def observation(self,state):
        a = np.asarray(state)
        return bool(a.shape==(self.shape,) and a.dtype.kind in 'fiu' and np.isfinite(a).all()
                    and abs(np.hypot(a[self.i],a[self.j])-1)<=1e-8)

    def allow(self,command,trip=False,reset=False,service=False):
        if any(type(flag)!=bool for flag in (trip,reset,service)):
            self.latched = True
            return False
        a = np.asarray(command)
        if a.shape!=(1,) or a.dtype.kind not in 'fiu' or not np.isfinite(a).all() or abs(float(a[0]))>1:
            self.latched = True
            return False
        b = (int(trip),int(self.latched),int(reset),int(a[0]>0),int(a[0]<0),int(service))
        blocked = denies(self.rules,b)
        self.latched = trip or (self.latched and not (reset and a[0]==0))
        return not blocked
