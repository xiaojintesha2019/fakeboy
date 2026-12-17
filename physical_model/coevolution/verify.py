"""Re-run planning and execution and independently check the admission timeline."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from .experiment import (OUT,SEEDS,TASKS,TRAIN,CASES,MODES,panels,manifest,select,read,
                         prepare,policy,item,trial,digest,write)
from .control import OFF,WIDTH,complexity
from ..micrograph.graph import unpack


def check(t,mode,initial,count):
    trace=t['trace']
    actions=np.array(t['actions'])
    assert 0<len(actions)<=50 and abs(actions).max()<=1 and len(actions)//5==len(trace)
    assert t['success'] or len(actions)==50
    assert t['cycles']==1+int(len(actions)>25)
    assert t['samples']==4800*t['cycles']+sum(b.get('revision',{}).get('samples',0) for b in trace)
    assert t['samples']<=6000*t['cycles']
    if mode in ('frozen','static'):
        return
    version=0
    current=initial
    pending=[]
    pool=None
    backup=None
    enabled=False
    for b in trace:
        e=b['evolution']
        assert e['version']==version and tuple(e['links'])==current[1]
        assert e['changed']==(current[0]!=initial[0])
        assert b['graph_used']==enabled
        if not b['valid']:
            assert e['decision']=='reset'
            current=initial
            pending=[]
            pool=backup=None
            enabled=False
            version+=1
            continue
        if pool:
            assert pool[0]==current
            assert e['probes']==len(pool)==len(e['errors'])
            pending.append(e['errors'])
        else:
            assert e['probes']==0
        if backup or len(pending)==2:
            values=np.mean(pending,axis=0)+[complexity(p) for p in pool]
            np.testing.assert_allclose(values,e['scores'])
            if backup:
                failed=values[0]>values[1]+1 or (mode!='local' and e['progress'] < -12)
                assert e['decision']==('rollback' if failed else 'retain')
                if failed:
                    current=backup
                    version+=1
                backup=None
            elif values.min()+.35<values[0]:
                assert e['decision']=='switch' and e['index']==int(values.argmin())
                backup=current
                current=pool[e['index']]
                version+=1
            else:
                assert e['decision']=='reject'
            pending=[]
            pool=[current,backup] if backup else None
        else:
            assert e['decision']=='wait'
        if 'proposed' in e:
            assert pool is None and len(e['proposed'])==WIDTH
            pool=[current]+[(unpack(g),tuple(l)) for g,l in e['proposed']]
            assert len({p[0] for p in pool})==WIDTH+1
            for _,links in pool:
                assert all(-1<=v<count for v in links)
                if count==1 or mode!='joint':
                    assert links==OFF
        assert e['next_version']==version and tuple(e['next_links'])==current[1]
        if 'graph' in e:
            assert unpack(e['graph'])==current[0]
        enabled=e['next_readout'] is not None


def verify(root,seed,out):
    torch.set_num_threads(1)
    folder=out/str(seed)
    bundle,bank=prepare(seed)
    hashes={}
    def load(name):
        path=folder/(name+'.json')
        hashes[path.name]=digest(path)
        return read(path)
    with h5py.File(root/TASKS['pusht']) as f:
        tasks=panels(f)
        assert len({t['episode'] for v in tasks.values() for t in v})==90
        assert manifest(seed,tasks)==load('manifest')
        examples={k:[item(f,t) for t in rows] for k,rows in tasks.items()}
    n=0
    dev={}
    for case in ('dev',*CASES):
        for mode in (('frozen','joint') if case=='dev' else MODES):
            log=load(f'{case}-{mode}')
            if case=='dev':
                records=dev[mode]=log
            else:
                assert log['selection']==hashes['selection.json']
                records=log['trials']
            loop=policy(bundle,bank,seed,mode)
            source=examples['dev' if case=='dev' else 'test']
            for i,(record,example) in enumerate(zip(records,source,strict=True)):
                check(record,mode,getattr(loop,'initial',None),loop.model.count)
                actual=trial(loop,example,i,TRAIN[i%4] if case=='dev' else case)
                assert json.loads(json.dumps(actual,allow_nan=False))==record,(seed,case,mode,i)
                n+=1
            assert bank==loop.archive.state
        if case=='dev':
            assert select(dev)==load('selection')
        elif loop.model.count==1:
            assert read(folder/f'{case}-task.json')['trials']==records
        print(seed,case,n,flush=True)
    write(folder/'verified.json',dict(hashes=hashes,count=n,experts=loop.model.count,
                                    verifier=digest(Path(__file__))))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('seed',type=int,choices=SEEDS)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    verify(args.root,args.seed,args.out)
