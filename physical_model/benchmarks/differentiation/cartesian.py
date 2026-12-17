"""Remove the two explicit distance channels and re-run the full structural search."""
import argparse
from pathlib import Path
import torch
from ..central.experiment import SEEDS
from .evolve import train,OUT,load
from .tree import Tree

ALTERNATE = OUT/'cartesian'


class Cartesian(Tree):
    @staticmethod
    def hide_radius(x):
        return torch.cat([x[:,:6], torch.zeros_like(x[:,6:])],dim=1)

    def examples(self,x,a,y):
        inputs,target = super().examples(x,a,y)
        return self.hide_radius(inputs),target

    def predict(self,features):
        return super().predict(self.hide_radius(features))


def restore(seed,mode):
    return load(seed,mode,kind=Cartesian,out=ALTERNATE)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--backend',choices=['directml','cpu'],default='directml')
    parser.add_argument('--seeds',type=int,choices=SEEDS,nargs='+',default=SEEDS)
    args = parser.parse_args()
    for seed in args.seeds:
        train(args.root,seed,args.backend,kind=Cartesian,out=ALTERNATE)
