"""Causal, topologically ordered evaluation of the recursive attribute bank."""
import numpy as np
if __package__:
    from ..attributes.runtime import Bank
else:
    from base import Bank


def terms(x,history,left,right):
    a,b=x[...,left],x[...,right]
    h,k=history[...,left],history[...,right]
    return np.stack((a*b,np.abs(a-b),a*k-b*h),axis=-1).reshape((*x.shape[:-1],-1))


def layer_output(x,history,layer):
    left,right=np.asarray(layer['pairs']).T
    joint=terms(x,history,left,right)
    residual=joint-x@np.asarray(layer['linear'])-np.asarray(layer['offset'])
    return np.clip(residual@np.asarray(layer['encoder']),-4.,4.)


class Hierarchy:
    def __init__(self,spec,depth=None):
        self.spec=spec
        self.base=Bank(spec['base'])
        self.layers=spec['layers'][:depth]
        self.reset()

    def reset(self):
        self.base.reset()
        self.memory=[np.zeros(len(layer['inputs'])) for layer in self.layers]

    def step(self,observation,disabled=()):
        if observation is None:
            self.reset()
            return {},np.asarray(self.spec['readout'][0])
        a,_=self.base.step(observation)
        x=np.array(list(a.values()))
        score=np.r_[1.,x]@np.asarray(self.spec['readout'])
        for idx,layer in enumerate(self.layers):
            if list(a)!=layer['inputs']:
                raise ValueError('Inconsistent attribute ancestry')
            h=self.memory[idx]
            z=layer_output(x,h,layer)
            decay=layer['decay']
            self.memory[idx]=decay*h+(1-decay)*x
            for i,name in enumerate(layer['names']):
                if name in disabled:
                    z[i]=0.
                a[name]=float(z[i])
            score+=z@np.asarray(layer['output'])
            x=np.r_[x,z]
        return a,score
