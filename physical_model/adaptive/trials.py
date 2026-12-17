"""Causal stream execution and separate pose-family holdout."""
import json
from pathlib import Path
import numpy as np
import torch
from ..coordination.train import AUDIT, OUT as PREVIOUS
from ..coordination.experiment import make_env, describe, control, Advisor
from .reflex import ContextAssembly, Reflex, GLOBAL_ROUNDS

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
WINDOW = 10
SCHEDULE = (1.,.6,.6,.6,1.,1.)
MODES = ('prior','drive','reflex','single','fixed','online')
GAINS = (1.,.6)


def panels(f):
    prev = json.loads((PREVIOUS/'11/protocol.json').read_text())['tasks']
    groups = json.loads((AUDIT/'grouped/design.json').read_text())
    earlier = json.loads((AUDIT/'panel.json').read_text())
    exclude = set(sum(earlier['groups'].values(),[]))|{t['episode'] for t in groups['tasks']+prev}
    start = np.flatnonzero(f['step_idx'][:].ravel()==0)
    lengths = np.diff(np.r_[start,len(f['state'])])
    assert np.array_equal(f['episode_idx'][:].ravel()[start],np.arange(len(start)))
    _,fam = np.unique(f['state'][:][start,:5],axis=0,return_inverse=True)
    fam = fam.ravel()
    assert fam.tolist()==groups['groups']
    rng = np.random.default_rng(616097)
    families = rng.permutation([t['group'] for t in prev])
    assert len(set(families))==60
    assert not set(families)&set(groups['splits']['train']['groups']+groups['splits']['valid']['groups'])
    result = {}
    for label,allowed in [('stream',families[:30]),('test',families[30:])]:
        rows = []
        for g in np.tile(allowed,2):
            pool = [int(e) for e in np.flatnonzero((fam==g)&(lengths>25)) if e not in exclude]
            ep = int(rng.choice(pool))
            exclude.add(ep)
            r = int(start[ep]+rng.integers(lengths[ep]-25))
            assert f['episode_idx'][r]==f['episode_idx'][r+25]==ep
            rows.append(dict(group=int(g),episode=ep,row=r))
        result[label]=rows
    return result


def item(f,t):
    r = t['row']
    return f['state'][r],f['state'][r+25],f['pixels'][[r,r+25]]


def make_loop(bundle,version,mode):
    if mode=='prior':
        return control(bundle,'complete')
    advisor = Advisor()
    advisor.load_state_dict(bundle['advisor'])
    snapshot = bundle['single'] if mode=='single' else version
    # The first two ablations retain the original global short-term credit.
    if mode in ('reflex','drive'):
        from ..coordination.network import Assembly
        class GlobalCredit(Assembly):
            def clear(self):
                self.credit.zero_()
        net = GlobalCredit.restore(snapshot)
    else:
        net = ContextAssembly.restore(snapshot)
    return Reflex(net,advisor,bundle['stats'])


@torch.no_grad()
def execute(loop,example,index,gain,mode):
    initial,goal,images = example
    env = make_env('pusht',initial.copy(),goal.copy(),42+index)
    loop.reset()
    missing = []
    x,g = describe('pusht',images,missing)
    valid = not missing
    commands,records = [],[]
    primary = 20 if mode in ('prior','drive') else GLOBAL_ROUNDS
    try:
        for cycle in range(2):
            random = torch.Generator().manual_seed(42+index*2+cycle)
            queue = loop.plan(x,g,random,primary)
            for j in range(5):
                block = queue[j]
                if mode not in ('prior','drive'):
                    expected = loop.model.step(x[None],block.view(1,10))[0]
                sent = loop.issue(x,block,valid).numpy()
                for step,a in enumerate(sent):
                    _,_,done,_,_ = env.step(a*np.float32(gain))
                    commands.append(a.tolist())
                    if done:
                        break
                if step==4:
                    missing = []
                    before = x
                    x = describe('pusht',[np.asarray(env.render())],missing)[0]
                    valid = not missing
                    detail = loop.complete(x,valid)
                    if detail['valid']:
                        detail.update(x=before.tolist(),y=x.tolist(),a=block.flatten().tolist())
                    if not done and j<4 and mode not in ('prior','drive'):
                        local = torch.Generator().manual_seed(75000+index*10+cycle*5+j)
                        revised,log = loop.revise(x,g,queue[j+1:],expected,detail,local)
                        if log['changed']:
                            log['next_delta'] = float((revised[0]-queue[j+1]).norm())
                            queue[j+1:] = revised
                        detail['revision']=log
                    records.append(detail)
                if done:
                    break
            if done:
                break
    finally:
        env.close()
    return dict(index=index,actions=commands,success=bool(done),trace=records,cycles=cycle+1,
                samples=(cycle+1)*primary*300+sum(b.get('revision',{}).get('samples',0) for b in records))
