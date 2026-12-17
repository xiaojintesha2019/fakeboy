"""Portable NumPy inference. No compound population, teacher or simulator required."""
import json
from pathlib import Path
import numpy as np
LEFT,RIGHT=np.triu_indices(7,1)


def features(x,h):
    x=np.asarray(x,dtype=float)
    return np.concatenate([np.ones(x.shape[:-1]+(1,)),x,abs(x),x*x,h,x*h,
                           x[...,LEFT]*x[...,RIGHT]],axis=-1)


class Attribute:
    """Standalone causal encoder, private trace and local four-coordinate contribution."""
    def __init__(self,spec):
        self.name=spec['id']
        self.decay=float(spec['decay'])
        self.encoder=np.array(spec['encoder'],dtype=float)
        self.output=np.array(spec['output'],dtype=float)
        if self.encoder.shape!=(57,) or self.output.shape!=(4,) or not 0<=self.decay<1:
            raise ValueError('Invalid attribute dimensions or decay')
        if not np.isfinite(self.encoder).all() or not np.isfinite(self.output).all():
            raise ValueError('Non-finite weights')
        self.reset()

    def reset(self):
        self.trace=np.zeros(7)

    def step(self,observation):
        x=np.asarray(observation,dtype=float)
        if x.shape!=(7,) or not np.isfinite(x).all():
            raise ValueError('Expected seven finite feedback values')
        activation=float(np.clip(features(x,self.trace)@self.encoder,-4.,4.))
        self.trace=self.decay*self.trace+(1.-self.decay)*x
        return activation,activation*self.output


class Bank:
    def __init__(self,spec):
        if spec['version']!=1:
            raise ValueError('Unknown bank format')
        self.units=[Attribute(u) for u in spec['units']]
        if not self.units or len({u.name for u in self.units})!=len(self.units):
            raise ValueError('Empty or duplicate units')
        self.bias=np.asarray(spec['bias'],dtype=float)
        if self.bias.shape!=(4,) or not np.isfinite(self.bias).all():
            raise ValueError('Invalid bias')

    @classmethod
    def load(cls,path):
        return cls(json.loads(Path(path).read_text(encoding='utf-8')))

    def reset(self):
        for u in self.units:
            u.reset()

    def step(self,observation,disabled=()):
        if observation is None:
            self.reset()
            return {},self.bias.copy()
        score=self.bias.copy()
        outputs={}
        for u in self.units:
            if u.name in disabled:
                continue
            a,delta=u.step(observation)
            outputs[u.name]=a
            score+=delta
        return outputs,score
