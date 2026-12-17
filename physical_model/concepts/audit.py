"""Audit the representation, inheritance funnel, and matched final outcomes."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from ..adaptive.audit import paired
from .collect import OUT,HERE,SEEDS,CASES,read,digest,write
from .experiment import MODES
from .memory import size,Concepts


def statistics(r):
    events=[b['evolution'] for b in r['trace']]
    switches=[i for i,e in enumerate(events) if e.get('edit')=='inherit']
    used=rolled=kept=0
    for i in switches:
        if i+1==len(events):
            continue
        decision=events[i+1]['decision']
        rolled+=decision=='rollback'
        kept+=decision=='retain'
        for j in range(i+1,len(events)):
            b=r['trace'][j]
            if events[j]['version']!=events[i]['next_version']:
                break
            if b['valid'] and (b['graph_used'] or max(events[j]['links'])>=0):
                used+=1
                break
    return dict(hits=int(r['success']),early=int(r['success'] and r['cycles']==1),
                steps=len(r['actions']),samples=r['samples'],recalls=sum('recall' in e for e in events),
                switches=len(switches),used=used,retained=kept,rolled=rolled,
                touched=int(bool(switches)),exposed=int(bool(used)))


def totals(stats):
    return {k:sum(s[k] for s in stats) for k in stats[0]}


def audit(out):
    table={m:[] for m in MODES}
    times={m:0. for m in MODES}
    storage,rows={},[]
    for seed in SEEDS:
        folder=out/str(seed)
        check=read(folder/'verified.json')
        assert check['count']==1290 and check['verifier']==digest(HERE/'verify.py')
        assert all(digest(folder/k)==v for k,v in check['files'].items())
        tasks=read(folder/'manifest.json')['tasks']['test']
        if seed==SEEDS[0]:
            groups=np.array([t['group'] for t in tasks])
        assert groups.tolist()==[t['group'] for t in tasks]
        data=read(folder/'banks.json')
        records=[[x,p,w,r] for x,p,w,_,r in data['episodes']]
        # Also compare to an episodic list with a deduplicated graph dictionary.
        genes=[]
        small=[]
        for x,p,w,r in records:
            if p not in genes:
                genes.append(p)
            small.append([x,genes.index(p),w,r])
        storage[seed]=dict(records=len(records),raw=size(records),dictionary=size([genes,small]),
            concept=size(data['concept']),stream=size(data['stream']),
            mass=sum(c['mass'] for c in data['concept']['cells']),
            cells=len(data['concept']['cells']),slots=sum(len(c['slots']) for c in data['concept']['cells']),
            training=totals([statistics(t) for t in read(folder/'stream-dev.json')['runs']]))
        for mode in ('concept','stream'):
            raw=json.dumps(data[mode],separators=(',',':'),allow_nan=False)
            (folder/(mode+'.json')).write_text(raw,encoding='ascii')
            assert Concepts.load(json.loads(raw)).dump()==Concepts.load(data[mode]).dump()
        for case in CASES:
            baseline=read(folder/f'{case}-none.json')['trials']
            for mode in MODES:
                log=read(folder/f'{case}-{mode}.json')
                times[mode]+=log['seconds']
                entries=[]
                for i,(t,b,task) in enumerate(zip(log['trials'],baseline,tasks,strict=True)):
                    s=statistics(t)
                    s['changed']=int(t['actions']!=b['actions'])
                    entries.append(s)
                    rows.append(dict(seed=seed,case=case,mode=mode,i=i,episode=task['episode'],
                                     group=task['group'],**s))
                table[mode].append(entries)
    a={m:np.array([[r['hits'] for r in v] for v in values]).reshape(3,5,30)
       for m,values in table.items()}
    def delta(m):
        x,y=a['concept'],a[m]
        return dict(**paired(x.mean(1),y.mean(1),groups),wins=int((x>y).sum()),losses=int((x<y).sum()))
    report=dict(verified=1290*3,storage=storage,seconds=times,
                totals={m:totals(sum(v,[])) for m,v in table.items()},
                cases={k:a[k].sum((0,2)).tolist() for k in MODES},
                seeds={k:a[k].sum((1,2)).tolist() for k in MODES},
                vs={k:delta(k) for k in MODES if k!='concept'})
    write(out/'audit.json',report)
    with (out/'trials.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    audit(p.parse_args().out)
