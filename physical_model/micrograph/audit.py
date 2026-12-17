"""Replay logged controls, reproduce search and compare on matched task families."""
import argparse
import csv
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from ..adaptive.audit import paired
from ..benchmarks.moments import describe
from .experiment import (HERE,OUT,BASE,OLD,SEEDS,TRAIN,CASES,MODES,TASKS,Plant,prepare,
                         sample,make_env,digest,write,PlasticLoop,Archive)
from .evolve import sequence,assess,evolve
from .graph import STATIC,unpack,compute,fit
from .ablation import remove_memory

METHODS=MODES+('stripped',)


def replay(file,t,trial,index,case,graph,loop):
    a=np.asarray(trial['actions'],dtype='f')
    assert trial['index']==index and 0<len(a)<=50 and abs(a).max()<=1
    assert len(a)==50 or trial['success']
    assert trial['cycles']==1+int(len(a)>25)
    trace=trial['trace']
    assert len(trace)==len(a)//5
    assert trial['samples']==4800*trial['cycles']+sum(b.get('revision',{}).get('samples',0) for b in trace)
    assert trial['samples']<=6000*trial['cycles']
    r=t['row']
    env=Plant(make_env('pusht',file['state'][r],file['state'][r+25],42+index),case)
    missing=[]
    x,_=describe('pusht',file['pixels'][[r,r+25]],missing)
    valid=not missing
    local=[]
    accepted=None
    if graph and trace:
        features=compute(graph,a[:len(trace)*5].astype('d'))[0].reshape(len(trace),10,-1)
    try:
        for j,cmd in enumerate(a):
            _,_,done,_,_=env.step(cmd)
            assert not done or j==len(a)-1
            if (j+1)%5:
                continue
            b=trace[j//5]
            missing=[]
            y=describe('pusht',[np.asarray(env.render())],missing)[0]
            assert b['valid']==(valid and not missing)
            assert b.get('graph_used',False)==(accepted is not None)
            if b['valid']:
                torch.testing.assert_close(x,torch.tensor(b['x']))
                torch.testing.assert_close(y,torch.tensor(b['y']))
                torch.testing.assert_close((y[:2]-x[:2])*256,torch.tensor(b['measured']))
                actual=(torch.tensor(a[j-4:j+1])-loop.mu)/loop.std
                expected=loop.model.motor(actual.flatten())
                torch.testing.assert_close(expected,torch.tensor(b['expected']))
                if graph:
                    f=loop.linear@features[j//5]
                    d=np.subtract(b['measured'],b['expected'])
                    if accepted is not None:
                        assert not b['used'] and b['recalled'] is None
                        np.testing.assert_allclose(b['graph_error'],np.linalg.norm(d-f@accepted),atol=2e-4)
                    local.append((f,d))
            else:
                local=[]
            x,valid=y,not missing
            comp=b.get('comparison',{})
            accepted=comp.get('accepted')
            if accepted is not None:
                assert len(local)>=2 and comp['error']<comp['threshold']
                np.testing.assert_allclose(accepted,fit(*map(np.stack,zip(*local))),atol=2e-5)
            assert b.get('revision',{}).get('samples',0) in (0,300)
        assert bool(done)==trial['success']
    finally:
        env.close()


def summarize(records):
    a=np.array([[int(t['success']) for t in part] for part in records])
    trials=sum(records,[])
    activations=[sum(b.get('graph_used',False) for b in t['trace']) for t in trials]
    return a,dict(hits=a.sum(1).tolist(),count=int(a.sum()),pct=round(float(100*a.mean()),2),
        first=sum(t['cycles']==1 and t['success'] for t in trials),
        used=sum(n>0 for n in activations),blocks=sum(activations),
        samples=sum(t['samples'] for t in trials),steps=sum(len(t['actions']) for t in trials))


def diff(a,b,groups):
    return dict(**paired(a,b,groups),wins=int((a>b).sum()),losses=int((a<b).sum()))


@torch.no_grad()
def audit(root,out):
    torch.set_num_threads(1)
    results={c:{m:[] for m in METHODS} for c in CASES}
    times={m:[] for m in METHODS}
    hashes,table={},[]
    prediction={c:[] for c in CASES}
    search={}
    with h5py.File(root/TASKS['pusht']) as file:
        tasks=sample(file)
        assert len({t['episode'] for ts in tasks.values() for t in ts})==90
        for seed in SEEDS:
            folder=out/str(seed)
            manifest=json.loads((folder/'manifest.json').read_text())
            assert manifest['seed']==seed and manifest['tasks']==tasks
            assert manifest['base']==digest(BASE/str(seed)/'weights.pt')
            assert manifest['archive']==digest(OLD/str(seed)/'archive.json')
            assert all(digest(HERE/k)==v for k,v in manifest['source'].items())
            bundle,bank=prepare(seed)
            loop=PlasticLoop(bundle,archive=Archive(bank))
            datasets={}
            for part in ('train','valid'):
                records=json.loads((folder/(part+'.json')).read_text())
                for i,(t,r) in enumerate(zip(tasks[part],records,strict=True)):
                    replay(file,t,r,i,TRAIN[i%4],None,loop)
                datasets[part]=sequence(records)
            path=folder/'graphs.json'
            graphs=dict(static=STATIC)
            search[seed]={}
            for mode,log in json.loads(path.read_text()).items():
                search[seed][mode]=log.pop('seconds')
                replica=evolve(datasets['train'],datasets['valid'],loop.linear,seed,mode=='recurrent')
                assert json.loads(json.dumps(replica))==log and log['searched']==288
                graphs[mode]=unpack(log['selected'])
            assert not any(n[4] for n in graphs['feedforward'])
            graphs['stripped']=remove_memory(graphs['recurrent'])
            for case in CASES:
                for mode in METHODS:
                    log=json.loads((folder/f'{case}-{mode}.json').read_text())
                    assert log['graphs']==digest(path)
                    if mode=='stripped':
                        assert log['source']==digest(HERE/'ablation.py')
                    times[mode].append(log['seconds'])
                    records=log['trials']
                    results[case][mode].append(records)
                    for i,(t,r) in enumerate(zip(tasks['test'],records,strict=True)):
                        replay(file,t,r,i,case,graphs.get(mode),loop)
                        used=[5*j for j,b in enumerate(r['trace']) if b.get('graph_used')]
                        table.append([seed,case,mode,i,t['episode'],t['group'],int(r['success']),len(r['actions']),
                                      r['samples'],len(used),used[0] if used else ''])
                common=sequence(results[case]['prior'][-1])
                prediction[case].append({m:assess(g,common,loop.linear) for m,g in graphs.items()})
            for p in folder.glob('*.json'):
                hashes[p.relative_to(out).as_posix()]=digest(p)
            print(seed,'verified',flush=True)
    groups=np.array([t['group'] for t in tasks['test']])
    report=dict(test_count=len(table),test_steps=sum(row[7] for row in table),cases={},
                prediction=prediction,search_seconds=search,seconds={m:sum(v) for m,v in times.items()})
    arrays={mode:[] for mode in METHODS}
    for case,methods in results.items():
        stats={}
        for mode,records in methods.items():
            a,stats[mode]=summarize(records)
            arrays[mode].append(a)
        report['cases'][case]=dict(stats=stats,delta={m:diff(arrays['recurrent'][-1],arrays[m][-1],groups)
                                 for m in METHODS if m!='recurrent'})
        print(case,[stats[m]['count'] for m in METHODS],stats['recurrent']['used'])
    means={k:np.mean(v,axis=0) for k,v in arrays.items()}
    report['overall']={k:dict(**paired(means['recurrent'],means[k],groups),
                         wins=int((np.array(arrays['recurrent'])>arrays[k]).sum()),
                         losses=int((np.array(arrays['recurrent'])<arrays[k]).sum()))
                       for k in METHODS if k!='recurrent'}
    report['total']={k:summarize([sum((results[c][k][s] for c in CASES),[])
                                 for s in range(len(SEEDS))])[1] for k in METHODS}
    report['common']={}
    for mode in METHODS[1:]:
        rows=[p[mode] for c in CASES for p in prediction[c]]
        report['common'][mode]=dict(error=float(np.average([r['error'] for r in rows],
            weights=[r['episodes'] for r in rows])),episodes=sum(r['episodes'] for r in rows),
            blocks=sum(r['blocks'] for r in rows))
    print(report['total'],report['overall'],report['common'],report['seconds'])
    write(out/'audit.json',report)
    write(out/'checksums.json',hashes)
    with (out/'trials.csv').open('w',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow('seed case mode i episode group success steps samples graph_blocks first_used_after'.split())
        writer.writerows(table)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    audit(args.root,args.out)
