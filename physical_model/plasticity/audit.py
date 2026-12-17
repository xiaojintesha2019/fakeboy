"""Reconstruct archive admissions and verify trajectories independently from the recorded commands."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from ..adaptive.audit import paired
from ..benchmarks.moments import describe
from .experiment import CASES, MODES, TASKS, BASE, SEEDS, HERE, OUT, Channel, make_env, panel, digest, write
from .control import Archive
from .library import valid, active


def replay(file,t,trial,index,case,mode,archive):
    a=np.asarray(trial['actions'],dtype='f')
    assert trial['index']==index and 0<len(a)<=50 and abs(a).max()<=1
    assert len(a)==50 or trial['success']
    assert trial['cycles']==1+int(len(a)>25)
    trace=trial['trace']
    assert len(trace)==len(a)//5
    assert trial['samples']==4800*trial['cycles']+sum(b.get('revision',{}).get('samples',0) for b in trace)
    assert trial['samples']<=6000*trial['cycles']
    r=t['row']
    env=Channel(make_env('pusht',file['state'][r],file['state'][r+25],42+index),case)
    evidence=[]
    previous={}
    try:
        for j,cmd in enumerate(a):
            _,_,done,_,_=env.step(cmd)
            assert not done or j==len(a)-1
            if (j+1)%5:
                continue
            b=trace[j//5]
            if b['valid']:
                measured=describe('pusht',[np.asarray(env.render())])[0]
                torch.testing.assert_close(measured,torch.tensor(b['y']))
            if mode=='previous':
                continue
            if b['valid']:
                assert b['used']==previous.get('terms',[])
                assert b['recalled']==previous.get('ref')
                if 'benefit' in b:
                    evidence.append((np.array(previous['weights']),b['benefit'],b['recalled']))
            choice=b.get('choice',{})
            if 'weights' in choice:
                w=np.asarray(choice['weights'])
                assert valid(w) and choice['terms']==active(w)
                if choice['ref'] is not None:
                    assert mode=='memory'
                    entry=next(e for e in archive.state['items'] if e['id']==choice['ref'])
                    assert entry['support']>=2 and entry['value']>=1
                    assert entry['weights']==choice['weights']
                elif mode=='cold':
                    assert np.count_nonzero(w)<=3
            previous=choice
        assert bool(done)==trial['success']
    finally:
        env.close()
    return evidence


def audit(root,out):
    torch.set_num_threads(1)
    results={c:{m:[] for m in MODES} for c in CASES}
    hashes,table={},[]
    prep={}
    with h5py.File(root/TASKS['pusht']) as file:
        tasks=panel(file)
        assert len({t['episode'] for t in tasks['adapt']+tasks['test']})==90
        for seed in SEEDS:
            folder=out/str(seed)
            manifest=json.loads((folder/'manifest.json').read_text())
            assert manifest['tasks']==tasks and manifest['base']==digest(BASE/str(seed)/'weights.pt')
            assert all(digest(HERE/k)==v for k,v in manifest['sources'].items())
            memory=Archive()
            archive=json.loads((folder/'archive.json').read_text())
            actions=Counter()
            for i,(item,entry) in enumerate(zip(tasks['adapt'],archive['runs'],strict=True)):
                assert entry['case']==CASES[1+i%4]
                trial=entry['trial']
                ev=replay(file,item,trial,i,entry['case'],'memory',memory)
                updates=memory.finish(trial['success'],ev)
                assert updates==entry['events']
                actions.update(u[0] for u in updates)
            assert memory.state==archive['state']
            prep[seed]=dict(events=dict(actions),retained=len(memory.state['items']),
                eligible=sum(e['support']>=2 and e['value']>=1 for e in memory.state['items']),
                hits=sum(t['trial']['success'] for t in archive['runs']),
                steps=sum(len(t['trial']['actions']) for t in archive['runs']))
            for case in CASES:
                for mode in MODES:
                    log=json.loads((folder/f'{case}-{mode}.json').read_text())
                    assert log['archive']==digest(folder/'archive.json')
                    records=log['trials']
                    results[case][mode].append(records)
                    for i,(t,r) in enumerate(zip(tasks['test'],records,strict=True)):
                        replay(file,t,r,i,case,mode,memory)
                        reused=[5*j for j,b in enumerate(r['trace']) if b.get('recalled') is not None]
                        table.append([seed,case,mode,i,t['episode'],t['group'],int(r['success']),len(r['actions']),
                                      r['samples'],len(reused),reused[0] if reused else ''])
            for path in folder.glob('*.json'):
                hashes[path.relative_to(out).as_posix()]=digest(path)
            print(seed,'verified',prep[seed],flush=True)
    groups=np.array([t['group'] for t in tasks['test']])
    report=dict(adaptation=prep,test_count=len(table),test_steps=sum(row[7] for row in table),cases={})
    arrays={mode:[] for mode in MODES}
    for case,methods in results.items():
        stats={}
        for mode,records in methods.items():
            a=np.array([[int(t['success']) for t in runs] for runs in records])
            arrays[mode].append(a)
            trials=sum(records,[])
            stats[mode]=dict(hits=a.sum(1).tolist(),count=int(a.sum()),pct=round(float(100*a.mean()),2),
                first=sum(t['cycles']==1 and t['success'] for t in trials),
                recalled=sum(any(b.get('recalled') is not None for b in t['trace']) for t in trials),
                early=sum(len(t['trace'])>=2 and t['trace'][1].get('recalled') is not None for t in trials),
                samples=sum(t['samples'] for t in trials))
        report['cases'][case]=dict(stats=stats,delta={m:paired(arrays['memory'][-1],arrays[m][-1],groups)
                                 for m in MODES[:-1]})
        print(case,[stats[m]['count'] for m in MODES],stats['memory']['recalled'])
    means={k:np.mean(v,axis=0) for k,v in arrays.items()}
    report['overall']={k:paired(means['memory'],means[k],groups) for k in MODES[:-1]}
    report['total']={k:int(np.array(v).sum()) for k,v in arrays.items()}
    print(report['total'],report['overall'])
    write(out/'audit.json',report)
    write(out/'checksums.json',hashes)
    with (out/'trials.csv').open('w',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow('seed case mode i episode group success steps samples recalled first_recall_after'.split())
        writer.writerows(table)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    audit(args.root,args.out)
