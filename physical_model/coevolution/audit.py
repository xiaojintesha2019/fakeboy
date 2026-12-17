"""Count actual command changes separately from structural decisions."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import numpy as np
from ..adaptive.audit import paired
from .experiment import OUT,SEEDS,CASES,MODES,digest,read,write


def row(t,base):
    events=[b.get('evolution',{}) for b in t['trace']]
    counts=Counter(e.get('decision') for e in events)
    # Compare complete command sequences. Include final partial segments here.
    delta=next((i for i,(a,b) in enumerate(zip(t['actions'],base['actions'])) if a!=b),None)
    if delta is None:
        assert len(t['actions'])==len(base['actions']) and t['success']==base['success']
    elif events and events[0]:
        switches=[j for j,e in enumerate(events) if e['decision']=='switch']
        assert switches and delta>=5*(1+switches[0])
    return dict(success=int(t['success']),early=int(t['success'] and t['cycles']==1),
                steps=len(t['actions']),samples=t['samples'],probes=sum(e.get('probes',0) for e in events),
                candidates=sum(len(e.get('proposed',[])) for e in events),
                switches=counts['switch'],kept=counts['retain'],rolled=counts['rollback'],
                rejected=counts['reject'],switched=int(bool(counts['switch'])),
                links=sum(any(k>=0 for k in e.get('links',[])) for e in events),
                linked=int(any(any(k>=0 for k in e.get('links',[])) for e in events)),
                applied=sum(b.get('graph_used',False) and e.get('changed',False)
                            for b,e in zip(t['trace'],events)),
                changed=int(delta is not None),first_diff=delta+1 if delta is not None else 0)


def totals(rows):
    return {k:sum(row[k] for row in rows) for k in rows[0] if k not in
            ('seed','case','mode','group','episode','i','first_diff')}


def audit(out):
    rows=[]
    dev={}
    edits=Counter()
    times={m:0. for m in MODES}
    table={m:[] for m in MODES}
    trace={}
    for seed in SEEDS:
        folder=out/str(seed)
        verified=read(folder/'verified.json')
        assert verified['count']==870 and verified['verifier']==digest(Path(__file__).with_name('verify.py'))
        assert all(digest(folder/k)==v for k,v in verified['hashes'].items())
        tasks=read(folder/'manifest.json')['tasks']['test']
        if seed==SEEDS[0]:
            groups=np.array([t['group'] for t in tasks])
        assert groups.tolist()==[t['group'] for t in tasks]
        dev[seed]=read(folder/'selection.json')
        trace[seed]={}
        for case in CASES:
            base=read(folder/f'{case}-frozen.json')['trials']
            for mode in MODES:
                log=read(folder/f'{case}-{mode}.json')
                times[mode]+=log['seconds']
                table[mode].append([int(t['success']) for t in log['trials']])
                for i,(t,u,task) in enumerate(zip(log['trials'],base,tasks,strict=True)):
                    r=row(t,u)
                    rows.append(dict(seed=seed,case=case,mode=mode,group=task['group'],
                                     episode=task['episode'],i=i,**r))
                    if mode=='joint':
                        edits.update(b['evolution']['edit'] for b in t['trace'] if 'edit' in b['evolution'])
                        trace[seed].setdefault(case,[]).append(dict(
                            **r,frozen=int(u['success']),blocks=[{k:v for k,v in b['evolution'].items()
                                if k not in ('proposed','errors','next_readout')} for b in t['trace']]))
    a={m:np.array(v).reshape(len(SEEDS),len(CASES),-1) for m,v in table.items()}
    a['selected']=np.stack([a[dev[s]['chosen']][i] for i,s in enumerate(SEEDS)])
    def delta(x,y):
        return dict(**paired(x.mean(1),y.mean(1),groups),
                    wins=int((x>y).sum()),losses=int((x<y).sum()))
    report=dict(dev=dev,total={m:totals([r for r in rows if r['mode']==m]) for m in MODES},
                cases={c:{m:totals([r for r in rows if r['case']==c and r['mode']==m])
                      for m in MODES} for c in CASES},verified=870*len(SEEDS),edits=dict(edits),
                seconds=times,by_seed={k:v.sum((1,2)).tolist() for k,v in a.items()},
                joint_vs={m:delta(a['joint'],a[m]) for m in MODES if m!='joint'},
                selected_vs_frozen=delta(a['selected'],a['frozen']))
    assert len(rows)==2250
    write(out/'audit.json',report)
    write(out/'timeline.json',trace)
    with (out/'trials.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(report['total'],report['joint_vs'],report['by_seed'],times,edits)
    for c,v in report['cases'].items():
        print(c,[v[m]['success'] for m in MODES],v['joint']['changed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    audit(parser.parse_args().out)
