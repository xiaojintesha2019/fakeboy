"""Candidate competition and rollback using only cached development clips."""
import copy
import torch
from ..benchmarks.differentiation import evolve as ev
from ..benchmarks.differentiation.tree import effective_inputs
from ..benchmarks.central.specialists import frame, outcome
from .network import Assembly

LINK_STEPS = 360


@torch.no_grad()
def evaluate(model,valid):
    z,a = valid['emb'],valid['action']
    x,act,y = ev.samples(valid,slice(None))
    _,_,w,delta = model.predict_block(x,act)
    truth = outcome(x,y,frame(x))
    loss = (delta-truth).square().mean(1).sqrt().view(len(z),10).mean(1)
    terminal = []
    for j in range(6):
        last = model.rollout(z[:,j],a[:,j:j+5])[:,-1]
        terminal.append(((last[:,2:]-z[:,j+5,2:])*256).norm(dim=1))
    end = torch.stack(terminal,1).mean(1)
    return dict(local=float(loss.mean()), terminal=float(end.mean()),
                halves=[float(h.mean()) for h in end.chunk(2)],
                activation=w.mean(0).tolist())


def admissible(new,old):
    return (ev.ratio(new,old)<1-ev.TAX and new['local']<=old['local']*1.02
            and new['terminal']<=old['terminal']*1.02
            and all(x<=1.08*y for x,y in zip(new['halves'],old['halves'])))


def grow(train,valid,seed,device):
    torch.manual_seed(seed)
    inputs = ev.samples(train,slice(None))
    x,a,y = inputs
    base = ev.Tree()
    base.fit_motor(*inputs)
    features,truth = base.examples(*inputs)
    ev.local_fit(base.leaves['r'],(features,truth),ev.robust,ev.BASE,seed,device)
    active = Assembly(copy.deepcopy(base),False)
    # Rank proposed cuts by residuals after removing the motor prediction error.
    # No future measurements enter a leaf's actual input at training or planning.
    observed = effective_inputs(x,(y[:,:2]-x[:,:2])*256)
    score = evaluate(active,valid)
    events,versions = [],[active.snapshot()]
    initial = score
    budget = 0
    for depth in range(2):
        choices = ev.propose(active.tree,observed,truth)
        options = []
        for j,p in enumerate(choices[:2]):
            run_seed = seed+1000*(depth+1)+10*j
            # Keep the cut only if both branches have support using predicted motion.
            axis,cut = p['axis'],p['threshold']
            reach = active.tree.routing(features)[p['parent']][:,0]>.45
            left = features[:,axis]<cut
            if min(int((reach&left).sum()),int((reach&~left).sum()))<160:
                continue
            source = copy.deepcopy(active.tree)
            source.leaves[p['parent']].requires_grad_(True)
            branch = ev.train_branch(source,p,features,truth,device,run_seed)
            candidate = Assembly(branch)
            budget += 2
            candidate.fit_links(*inputs,run_seed+2,device,LINK_STEPS)
            budget += 1
            for linked in [False,True]:
                candidate.linked = linked
                value = evaluate(candidate,valid)
                event = dict(change='split',proposal=p,linked=linked,metrics=value,
                             eligible=admissible(value,score),accepted=False)
                events.append(event)
                if event['eligible']:
                    options.append((ev.ratio(value,score),copy.deepcopy(candidate),event))
        if not options:
            break
        _,active,winner = min(options,key=lambda entry:entry[0])
        score = winner['metrics']
        winner['accepted'] = True
        versions.append(active.snapshot())
    # A compact student competes with siblings. Unaffected leaves remain frozen.
    if active.tree.siblings():
        parent = active.tree.siblings()[0]
        student = active.tree.collapse(parent,'0')
        student.leaves[parent].requires_grad_(True)
        mask = active.tree.routing(features)[parent][:,0]>.25
        with torch.no_grad():
            targets = .65*truth+.35*active.predict_block(x,a)[-1]
        ev.local_fit(student.leaves[parent],(features[mask],targets[mask]),ev.robust,
                     ev.LOCAL,seed+4030,device)
        budget += 1
        compact = Assembly(student)
        if compact.linked:
            compact.fit_links(*inputs,seed+4031,device,LINK_STEPS)
            budget += 1
        value = evaluate(compact,valid)
        ok = (ev.ratio(value,score)<=1+ev.TAX and value['terminal']<=score['terminal']*1.01
              and all(x<=y*1.08 for x,y in zip(value['halves'],score['halves'])))
        events.append(dict(change='merge',parent=parent,metrics=value,accepted=ok))
        if ok:
            score,active = value,compact
            versions.append(active.snapshot())
    matched = copy.deepcopy(base)
    for k in range(budget):
        ev.local_fit(matched.leaves['r'],(features,truth),ev.robust,ev.LOCAL,seed+10000+k,device)
    single = Assembly(matched,False)
    log = dict(initial=initial,events=events,selected=score,single=evaluate(single,valid),
               topology=ev.record(active.tree),linked=active.linked,updates=ev.BASE+budget*ev.LOCAL)
    return dict(versions=versions,single=single.snapshot()),log
