"""One inherited challenger per round. All writes occur after the training episode."""
import json
from time import perf_counter
import h5py
import numpy as np
import torch
from ..coevolution.control import Online
from ..coevolution.experiment import PREVIOUS
from .collect import (HERE,CONDITIONS,CASES,split,manifest,read,write,digest,trial,prepare,
                      TASKS,item,arguments)
from .memory import Concepts,Episodes,signature,credit

MODES=('none','episodes','short','concept','stream')


class Inherited(Online):
    def __init__(self,bundle,bank,graph,seed,memory):
        self.memory=memory
        super().__init__(bundle,bank,graph,'joint',seed)

    @torch.no_grad()
    def complete(self,y,valid=True):
        if self.pending is None:
            raise RuntimeError('Feedback without a command')
        x=self.pending[0]
        b=super().complete(y,valid)
        event=b['evolution']
        if self.memory is None or 'proposed' not in event:
            return b
        key=signature(b['expected'],b['measured'],(y[2:].double()-x[2:].double()).numpy(),event['progress'])
        event['key']=key.tolist()
        # Preserve the six-challenger budget and do not relabel existing options as inherited.
        existing={g for g,_ in self.pool}
        for rank,index,pair,dist in self.memory.retrieve(key):
            if pair[0] in existing or any(k>=self.model.count for k in pair[1]):
                continue
            self.pool[-1]=pair
            self.edits[-1]='inherit'
            event['proposed']=self.pool[1:]
            event['recall']=dict(index=index,rank=rank,distance=dist)
            break
        return b


def agent(bundle,bank,seed,memory):
    graph=read(PREVIOUS/str(seed)/'graphs.json')['recurrent']['selected']
    return Inherited(bundle,bank,graph,seed,memory)


def pack(runs,refs):
    long,short=Concepts(),Concepts()
    records=[]
    for r,ref in zip(runs,refs,strict=True):
        for row in credit(r,ref):
            records.append(row.record())
            short.learn(row,short=True)
            long.learn(row)
    return dict(episodes=records,short=short.dump(),concept=long.dump())


def restore(mode,data):
    if mode=='none':
        return None
    if mode=='episodes':
        return Episodes(data[mode])
    return Concepts.load(data[mode])


def stamp(folder):
    paths=[HERE/k for k in ('memory.py','experiment.py','protocol.md')]
    paths.extend(folder/k for k in ('manifest.json','dev-frozen.json','dev-joint.json'))
    return {p.name:digest(p) for p in paths}


def run(root,out,seed):
    torch.set_num_threads(1)
    folder=out/str(seed)
    bundle,bank=prepare(seed)
    with h5py.File(root/TASKS['pusht']) as f:
        tasks=split(f)
        assert read(folder/'manifest.json')==manifest(seed,tasks)
        test=[item(f,t) for t in tasks['test']]
        path=folder/'stream-dev.json'
        refs=read(folder/'dev-frozen.json')
        if not path.exists():
            memory=Concepts()
            online=agent(bundle,bank,seed,memory)
            records=[]
            for i,(t,ref) in enumerate(zip(tasks['dev'],refs,strict=True)):
                r=trial(online,item(f,t),i,CONDITIONS[i%len(CONDITIONS)])
                records.append(r)
                for row in credit(r,ref):
                    memory.learn(row)
            assert online.archive.state==bank
            write(path,dict(stamp=stamp(folder),runs=records,stream=memory.dump()))
        continual=read(path)
        assert continual['stamp']==stamp(folder)
        data=pack(read(folder/'dev-joint.json'),refs)
        data['stream']=continual['stream']
        data['source']=digest(path)
        path=folder/'banks.json'
        if not path.exists():
            write(path,data)
        assert read(path)==json.loads(json.dumps(data))
        print(seed,'banks ready',flush=True)
    data=read(path)
    for j,case in enumerate(CASES):
        for mode in MODES[j:]+MODES[:j]:
            dst=folder/f'{case}-{mode}.json'
            if dst.exists():
                assert read(dst)['banks']==digest(path)
                continue
            memory=restore(mode,data)
            online=agent(bundle,bank,seed,memory)
            start=perf_counter()
            trials=[trial(online,t,i,case) for i,t in enumerate(test)]
            seconds=perf_counter()-start
            assert online.archive.state==bank
            if isinstance(memory,Concepts):
                assert memory.dump()==restore(mode,data).dump()
            write(dst,dict(banks=digest(path),seconds=seconds,trials=trials))
        print(seed,case,flush=True)


if __name__=='__main__':
    args=arguments()
    run(args.root,args.out,args.seed)
