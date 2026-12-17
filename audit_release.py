"""Check reported quantities locally. No simulator or remote access needed."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
def read(p):
    return json.loads((ROOT / p).read_text(encoding='utf8'))

def count(net):
    return sum(p.numel() for p in net.parameters())

def verify():
    with (ROOT/'review/audit/results/trials.csv').open() as f:
        rows = list(csv.DictReader(f))
    for method,expected in [('dual',535),('off',494),('evolved',538),('matched',541)]:
        subset = [r for r in rows if r['method']==method and r['lag']=='25']
        assert len(subset)==600 and len({r['episode'] for r in subset})==200
        assert sum(int(r['success']) for r in subset)==expected
        print(method,expected,'/ 600')
    path='physical_model/dmc/results/'
    stats=read(path+'knowledge/audit.json')
    assert stats['train']==80 and stats['test']==320
    print('Generated compensation',stats['stats']['generated']['mean'])
    print('Analytic compensation',stats['stats']['analytic']['mean'])
    h=read('physical_model/hierarchy/results/audit.json')
    assert sum(sum(r['units']) for r in h['stats'].values())==34
    assert sum(r['helpful'] for r in h['stats'].values())==16
    assert h['totals']['recursive']['success']==226
    print('Recursive controller',226,'/ 270')
    if '--parameters' in sys.argv:
        from physical_model.benchmarks.central.specialists import SpecialistSystem
        from physical_model.benchmarks.dual.controller import Advisor
        p=SpecialistSystem()
        sizes=[count(m) for m in (p.motor,p.units,p.central,Advisor())]
        assert sizes==[22,15177,3459,10952]
        print('Active parameter counts',sizes,sum(sizes),'Excluded pooled control',count(p.pooled))
        if '--checkpoint' in sys.argv:
            import torch
            state=torch.load(sys.argv[sys.argv.index('--checkpoint')+1],map_location='cpu',weights_only=True)
            total=sum(v.numel() for k,v in state.items() if not k.endswith(('running_mean','running_var','num_batches_tracked')))
            print('External checkpoint',total)
            assert total==18034478

if __name__=='__main__':
    verify()
