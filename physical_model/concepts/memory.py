"""Relational motor concepts. No image, task label or absolute pose in the store."""
from dataclasses import dataclass
import math
import json
import numpy as np
from ..micrograph.graph import unpack

DIM=6
LIMIT=9
SLOTS=3


def signature(expected,measured,delta,progress):
    """Invariant to a common planar rotation and to translation of the workspace."""
    u,v=np.asarray(expected,float),np.asarray(measured,float)
    d=np.asarray(delta,float)*256
    scale=float(u@u+144)
    features=[(v-u)@u/scale,(u[0]*v[1]-u[1]*v[0])/scale,
              np.linalg.norm(v-u)/35,np.linalg.norm(d[:2])/40,
              np.linalg.norm(d[2:])/35,progress/50]
    if not np.isfinite(features).all():
        raise ValueError('Non-finite feedback')
    return np.clip(features,-1.5,1.5)


def gene(pair):
    g,links=pair
    if len(links)!=2 or any(type(i) is not int or i< -1 for i in links):
        raise ValueError('Invalid expert connection')
    return unpack(g),tuple(links)


@dataclass
class Evidence:
    key: np.ndarray
    pair: tuple
    mass: float
    immediate: float
    delayed: float

    def record(self):
        return [self.key.tolist(),self.pair,self.mass,self.immediate,self.delayed]


def credit(run,reference):
    """Assign a paired terminal advantage only to interventions with later exposure."""
    trace=run['trace']
    rows=[]
    key=None
    for j,b in enumerate(trace):
        e=b['evolution']
        if not b['valid']:
            key=None
            continue
        if e['decision']=='switch':
            assert key is not None
            seen=0.
            for k,f in enumerate(trace[j+1:],j+1):
                z=f['evolution']
                if not f['valid'] or z['version']!=e['next_version']:
                    break
                if f['graph_used'] or any(i>=0 for i in z['links']):
                    seen+=.85**(len(trace)-1-k)
            if seen:
                next_event=trace[j+1]['evolution']
                margin=e['scores'][0]-e['scores'][e['index']]
                short=.35*math.tanh(margin/4)+(.25 if next_event['decision']=='retain' else -.45)
                rows.append((key,gene((e['graph'],e['next_links'])),seen,short))
            key=None
        if 'proposed' in e:
            key=signature(b['expected'],b['measured'],np.subtract(b['y'][2:],b['x'][2:]),e['progress'])
    total=sum(row[2] for row in rows)
    advantage=2*(int(run['success'])-int(reference['success']))
    advantage+=np.clip((len(reference['actions'])-len(run['actions']))/20,-.75,.75)
    terminal=advantage+(.12 if run['success'] else -.35)
    return [Evidence(key,pair,w/total,short,float(short+terminal)) for key,pair,w,short in rows]


def merit(stat):
    mass,reward=stat
    return reward/(mass+1.)


class Prototype:
    def __init__(self,key,mass,scatter,slots):
        self.center=np.asarray(key,dtype=float)
        self.mass=mass
        self.scatter=scatter
        self.slots=slots
        if self.center.shape!=(DIM,) or not np.isfinite(self.center).all() or not math.isfinite(mass) or mass<=0:
            raise ValueError('Bad prototype')

    @property
    def radius(self):
        return math.sqrt(max(0.,self.scatter/self.mass))

    def merge(self,other):
        # Weighted Welford update. Scatter is the trace of the unnormalized covariance.
        m=self.mass+other.mass
        dx=other.center-self.center
        self.scatter+=other.scatter+float(dx@dx)*self.mass*other.mass/m
        self.center=self.center+dx*(other.mass/m)
        self.mass=m
        for pair,(n,s) in other.slots.items():
            a,b=self.slots.get(pair,(0.,0.))
            self.slots[pair]=(a+n,b+s)
        while len(self.slots)>SLOTS:
            # Retain repeated evidence including adverse returns.
            del self.slots[min(self.slots,key=lambda k:sum(map(abs,self.slots[k])))]

    def dump(self):
        return dict(center=self.center.tolist(),mass=self.mass,scatter=self.scatter,
                    slots=[[k,*v] for k,v in self.slots.items()])


class Concepts:
    def __init__(self,limit=LIMIT):
        if limit<1:
            raise ValueError('Missing capacity')
        self.limit=limit
        self.cells=[]

    def learn(self,row,short=False):
        reward=row.immediate if short else row.delayed
        if not math.isfinite(reward) or not 0<row.mass<=1:
            raise ValueError('Bad credit')
        new=Prototype(row.key,row.mass,0.,{gene(row.pair):(row.mass,row.mass*reward)})
        if self.cells:
            nearest=min(self.cells,key=lambda c:np.linalg.norm(c.center-new.center))
            if np.linalg.norm(nearest.center-new.center)<=.42:
                nearest.merge(new)
                return
        self.cells.append(new)
        if len(self.cells)>self.limit:
            # Merge the pair with minimum increase in within-concept squared distance.
            def ward(ij):
                a,b=[self.cells[i] for i in ij]
                return np.sum((a.center-b.center)**2)/(1/a.mass+1/b.mass)
            i,j=min(((i,j) for j in range(1,len(self.cells)) for i in range(j)),key=ward)
            self.cells[i].merge(self.cells.pop(j))

    def retrieve(self,key):
        matches=[]
        for i,c in enumerate(self.cells):
            dist=float(np.linalg.norm(c.center-key))
            if c.mass<1.99 or dist>min(1.1,.42+1.25*c.radius):
                continue
            for pair,stat in c.slots.items():
                score=merit(stat)
                if score>.025:
                    matches.append((score/(1+4*dist**2),i,pair,dist))
        return sorted(matches,key=lambda v:-v[0])

    def dump(self):
        return dict(version=1,limit=self.limit,cells=[c.dump() for c in self.cells])

    @classmethod
    def load(cls,data):
        if data['version']!=1 or len(data['cells'])>data['limit']:
            raise ValueError('Invalid concept bank')
        bank=cls(data['limit'])
        for c in data['cells']:
            slots={gene(pair):(n,r) for pair,n,r in c['slots']}
            if len(slots)>SLOTS or not math.isfinite(c['scatter']) or c['scatter']<0 or any(
                    not 0<n<=c['mass']+1e-8 or not math.isfinite(r) for n,r in slots.values()):
                raise ValueError('Invalid statistics')
            bank.cells.append(Prototype(c['center'],c['mass'],c['scatter'],slots))
        return bank


class Episodes:
    """Uncompressed nearest-success control with the same delayed labels."""
    def __init__(self,records):
        self.rows=[(np.array(x),gene(p),n,r) for x,p,n,_,r in records]

    def retrieve(self,key):
        choices=[]
        for i,(x,p,n,r) in enumerate(self.rows):
            dist=float(np.linalg.norm(x-key))
            if dist<1.1 and r>0:
                choices.append((r*n/(1+4*dist**2),i,p,dist))
        return sorted(choices,key=lambda v:-v[0])


def size(obj):
    return len(json.dumps(obj,allow_nan=False,separators=(',',':')).encode())
