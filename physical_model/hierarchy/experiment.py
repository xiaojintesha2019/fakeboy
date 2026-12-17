"""Freeze the hierarchy before generating outcomes on the held-out panel."""
import json
from pathlib import Path
import h5py
import torch
from .collect import (HERE,OLD,SRC,PREV,DEV,TASKS,CASES,panels,read,write,load,args,digest,
                      PropertyLoop,Bank,trial,item)
from .learn import grow,sequence
from .runtime import Hierarchy

MODES=('original','flat','two','recursive')


def model(spec,mode):
    if mode=='original':
        return Bank(spec['base'])
    return Hierarchy(spec,dict(flat=0,two=1,recursive=None)[mode])


def run(a):
    torch.set_num_threads(1)
    folder=a.out/str(a.seed)
    base,net,bank=load(a.seed)
    stamp=read(folder/'manifest.json')
    assert stamp['seed']==a.seed and stamp['collector']==digest(HERE/'collect.py')
    assert stamp['bank']==digest(OLD/str(a.seed)/'bank.json')
    assert stamp['net']==digest(PREV/str(a.seed)/'model.json')
    pop=read(SRC/str(a.seed)/'model.json')['population']
    datasets=[]
    hashes={}
    for part in ('train','valid'):
        data=read(folder/(part+'.json'))
        datasets.append(sequence(data,bank,pop))
    spec,log=grow(bank,*datasets)
    paths=[folder/(part+'.json') for part in ('manifest','train','valid')]
    paths+=[HERE/k for k in ('experiment.py','learn.py','runtime.py','protocol.md')]
    paths+=[OLD.parent/'runtime.py',OLD.parent/'experiment.py',SRC/str(a.seed)/'model.json']
    meta=dict(log=log,n=[len(d[0]) for d in datasets],sources={
        str(p.relative_to(HERE.parent) if p.is_relative_to(HERE.parent) else p):digest(p) for p in paths})
    for name,obj in [('hierarchy',spec),('growth',meta)]:
        p=folder/(name+'.json')
        if p.exists() or a.verify:
            assert read(p)==obj
        else:
            write(p,obj)
        hashes[p.name]=digest(p)
    spec=read(folder/'hierarchy.json')
    with h5py.File(a.root/TASKS['pusht']) as f:
        assert panels(f)==stamp['tasks']
        if a.verify:
            for part in ('train','valid'):
                loop=PropertyLoop(*base,net=net,bank=Bank(bank))
                for i,(t,r) in enumerate(zip(stamp['tasks'][part],read(folder/(part+'.json')),strict=True)):
                    actual=trial(loop,item(f,t),i,DEV[i%len(DEV)])
                    assert json.loads(json.dumps(actual,allow_nan=False))==r
        examples=[item(f,t) for t in stamp['tasks']['test']]
    for j,case in enumerate(CASES):
        for mode in MODES[j:]+MODES[:j]:
            path=folder/f'{case}-{mode}.json'
            if a.verify or not path.exists():
                loop=PropertyLoop(*base,net=net,bank=model(spec,mode))
                ts=[trial(loop,t,i,case) for i,t in enumerate(examples)]
                assert loop.archive.state==base[1]
                if a.verify:
                    assert json.loads(json.dumps(ts,allow_nan=False))==read(path)['trials']
                else:
                    write(path,dict(trials=ts,model=hashes['hierarchy.json']))
            assert read(path)['model']==hashes['hierarchy.json']
            hashes[path.name]=digest(path)
        print(a.seed,case,'verified' if a.verify else 'run',flush=True)
    if a.verify:
        write(folder/'verified.json',hashes)


if __name__=='__main__':
    run(args())
