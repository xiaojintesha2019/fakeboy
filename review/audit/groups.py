"""Post-discovery sensitivity check. Repartition cached RGB by initial pose."""
import sys
from pathlib import Path
import json
import h5py
import numpy as np
import torch
from .panel import OUT, TASKS, sha, save, hard_cases
from .run import Advisor, SpecialistSystem, DualController, samples, ev, trial, SEEDS
from .score import paired, replay

DIR = OUT/'grouped'
MODES = ('dual','matched','evolved','direct','seen')


def design(root,f):
    original = json.loads((OUT/'panel.json').read_text())
    src = torch.load(root/'pusht-moments.pt',weights_only=True)
    starts = np.flatnonzero(f['step_idx'][:].ravel()==0)
    ep = f['episode_idx'][:].ravel()
    assert np.array_equal(ep[starts],np.arange(len(starts)))
    lengths = np.diff(np.r_[starts,len(ep)])
    _,fam,count = np.unique(f['state'][:][starts,:5],axis=0,return_inverse=True,return_counts=True)
    fam = fam.ravel()
    assert len(count)==185 and np.all(count==101)
    previous = original['groups']
    history = np.concatenate(list(previous.values()))
    cache_group = fam[src['episode'].numpy()]
    rng = np.random.default_rng(712009)
    # Eligible families must have a cached clip for the deliberate overlap arm.
    order = rng.permutation(np.unique(cache_group))
    test,val,fit = order[:60],order[60:80],order[80:]
    tasks = []
    for g in test:
        e = int(rng.choice(np.flatnonzero((fam==g)&(lengths>=26)&~np.isin(np.arange(len(fam)),history))))
        step = int(rng.integers(lengths[e]-25))
        r = int(starts[e]+step)
        tasks.append(dict(episode=e,row=r,lag=25,step=step,group=int(g),
                          hard=hard_cases('pusht',f['state'][r],f['state'][r+25])))
    def choose(ids,n):
        pool = np.flatnonzero(np.isin(cache_group,ids))
        ix = rng.permutation(pool)
        _,first = np.unique(cache_group[ix],return_index=True)
        return np.r_[ix[first],np.delete(ix,first)][:n]
    tr = choose(fit,300)
    va = choose(val,60)
    seen = np.r_[tr[:240],choose(test,60)]
    assert len(tr)==len(seen)==300 and len(va)==60
    assert set(cache_group[tr]).isdisjoint(test) and set(cache_group[va]).isdisjoint(test)
    assert set(cache_group[tr]).isdisjoint(cache_group[va])
    assert set(test).issubset(cache_group[seen])
    assert not set(history)&{t['episode'] for t in tasks}
    splits = {}
    for k,idx in [('train',tr),('valid',va),('seen',seen)]:
        splits[k] = dict(index=idx.tolist(),groups=np.unique(cache_group[idx]).tolist())
    report = {k:[int(np.unique(fam[ids]).size),int(np.isin(fam[ids],cache_group[:500]).sum())]
              for k,ids in previous.items()}
    result = dict(code=sha(Path(__file__)),counts=report,old_families=len(np.unique(fam[np.concatenate(
        [v for k,v in previous.items() if not k.startswith('new')])])),groups=fam.tolist(),
        tasks=tasks,splits=splits)
    save(DIR/'design.json',result)
    return src,result


def models(src,design,f,seed,seen):
    idx = design['splits']['seen' if seen else 'train']['index']+design['splits']['valid']['index']
    rows = src['row'][idx].tolist()
    a = np.stack([f['action'][r:r+50] for r in rows])
    fit = a[:300].reshape(-1,2).astype('d')
    stats = np.array([fit.mean(0),fit.std(0)],dtype='f')
    z = src['emb'][idx]
    acts = torch.from_numpy(((a-stats[0])/stats[1]).reshape(len(rows),10,10))
    inputs = samples(dict(emb=z,action=acts),slice(300))
    torch.manual_seed(seed)
    adv = Advisor()
    adv.fit(z[:300],seed+71,'cpu')
    torch.manual_seed(seed)
    manual = SpecialistSystem()
    manual.learn(*inputs,seed,'cpu')
    control = DualController(manual,adv).eval()
    if seen:
        return dict(seen=control),stats
    torch.manual_seed(seed)
    base = ev.Tree()
    base.fit_motor(*inputs)
    x,y = base.examples(*inputs)
    ev.local_fit(base.leaves['r'],(x,y),ev.robust,ev.BASE,seed,'cpu')
    # ev.evolve reads a fixed slice 500:600 only for validation. Map it to the 60 real clips.
    class Validation:
        def __init__(self, values):
            self.values = values[300:]
        def __getitem__(self, selection):
            assert selection==slice(500,600)
            return self.values
    valid = dict(emb=Validation(z),action=Validation(acts))
    evolved,_,log = ev.evolve(base,inputs,valid,seed,'cpu')
    for i in range(log['used']):
        ev.local_fit(base.leaves['r'],(x,y),ev.robust,ev.LOCAL,seed+10000+i,'cpu')
    log['tree'] = ev.record(evolved)
    save(DIR/f'tree-{seed}.json',log)
    return dict(dual=control,matched=DualController(base,adv).eval(),
                evolved=DualController(evolved,adv).eval(),direct=control),stats


def execute(root,seed):
    assert seed in SEEDS
    torch.set_num_threads(1)
    with h5py.File(root/TASKS['pusht']) as f:
        src,plan = design(root,f)
        tasks = plan['tasks']
        for seen in (False,True):
            controls,stats = models(src,plan,f,seed,seen)
            for k,c in controls.items():
                records = [trial(f,tasks,i,k,c,stats) for i in range(len(tasks))]
                save(DIR/f'{k}-{seed}.json',dict(stats=stats.tolist(),trials=records))
                print(seed,k,len(records))


def summary(root):
    with h5py.File(root/TASKS['pusht']) as f:
        _,plan = design(root,f)
        tasks = plan['tasks']
        hard = np.array([t['hard'] for t in tasks])
        results = {}
        arrays = {}
        for k in MODES:
            values = []
            for seed in SEEDS:
                trials = json.loads((DIR/f'{k}-{seed}.json').read_text())['trials']
                assert len(trials)==len(tasks)
                values.append([replay(f,tasks[i],i,t) for i,t in enumerate(trials)])
            v = np.array(values)
            a = arrays[k] = v[:,:,0]
            results[k] = dict(total=a.sum(1).tolist(),hard=a[:,hard].sum(1).tolist(),
                              pct=float(a.mean()*100),outside=int(v[:,:,3].sum()))
        result = dict(hard=int(hard.sum()),methods=results,
                      pairs={x+'-'+y:paired(arrays[x],arrays[y]) for x,y in [
                          ('evolved','matched'),('seen','dual'),('dual','direct')]})
        save(DIR/'scores.json',result)
        print(result)


if __name__=='__main__':
    root = Path(sys.argv[1])
    if sys.argv[2]=='design':
        with h5py.File(root/TASKS['pusht']) as file:
            print(design(root,file)[1]['counts'])
    elif sys.argv[2]=='summary':
        summary(root)
    else:
        execute(root,int(sys.argv[2]))
