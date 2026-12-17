"""Re-run every controller and reconstruct each causal memory update."""
import json
from pathlib import Path
import torch
import h5py
from ..coevolution.verify import check
from .collect import (arguments,split,prepare,policy,manifest,trial,item,read,write,CONDITIONS,
                      CASES,TASKS,digest)
from .experiment import MODES,pack,stamp,restore,agent
from .memory import Concepts,credit


def plain(obj):
    return json.loads(json.dumps(obj,allow_nan=False))


def verify(root,out,seed):
    torch.set_num_threads(1)
    folder=out/str(seed)
    hashes={}
    def load(name):
        path=folder/(name+'.json')
        hashes[path.name]=digest(path)
        return read(path)
    with h5py.File(root/TASKS['pusht']) as f:
        tasks=split(f)
        assert len({r['episode'] for v in tasks.values() for r in v})==210
        assert manifest(seed,tasks)==load('manifest')
        data={k:[item(f,t) for t in v] for k,v in tasks.items()}
    bundle,bank=prepare(seed)
    records={m:load('dev-'+m) for m in ('frozen','joint')}
    continual=load('stream-dev')
    assert stamp(folder)==continual['stamp']
    memory=Concepts()
    n=0
    for m,rows in {**records,'stream':continual['runs']}.items():
        control=agent(bundle,bank,seed,memory) if m=='stream' else policy(bundle,bank,seed,m)
        for i,(r,t) in enumerate(zip(rows,data['dev'],strict=True)):
            actual=trial(control,t,i,CONDITIONS[i%len(CONDITIONS)])
            assert plain(actual)==r,(seed,m,i)
            if m=='stream':
                for row in credit(r,records['frozen'][i]):
                    memory.learn(row)
            n+=1
        assert control.archive.state==bank
        print(seed,m,n,flush=True)
    assert plain(memory.dump())==continual['stream']
    learned=pack(records['joint'],records['frozen'])
    learned.update(stream=memory.dump(),source=digest(folder/'stream-dev.json'))
    banks=load('banks')
    assert plain(learned)==banks
    for case in CASES:
        for mode in MODES:
            memory=restore(mode,banks)
            control=agent(bundle,bank,seed,memory)
            log=load(case+'-'+mode)
            assert hashes['banks.json']==log['banks']
            for i,(r,t) in enumerate(zip(log['trials'],data['test'],strict=True)):
                check(r,'joint',control.initial,control.model.count)
                actual=trial(control,t,i,case)
                assert plain(actual)==r,(seed,case,mode,i)
                n+=1
            assert control.archive.state==bank
            if isinstance(memory,Concepts):
                assert plain(memory.dump())==banks[mode]
        print(seed,case,n,flush=True)
    write(folder/'verified.json',dict(files=hashes,count=n,verifier=digest(Path(__file__))))


if __name__=='__main__':
    args=arguments()
    verify(args.root,args.out,args.seed)
