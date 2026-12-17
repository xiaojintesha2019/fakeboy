"""Select local predictors, their input links and output widths from train/validation only."""
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F

from ..device_check import device_for
from ..coordination.train import SEEDS, OUT as BASE, splits, digest
from ..coordination.experiment import load
from ..coordination.network import Assembly
from ..benchmarks.central.routing import network,local_fit
from ..benchmarks.central.specialists import frame,project
from ..benchmarks.dual.controller import Advisor

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
# Typed output channels. Unselected functions use zero residual or a direct plan.
PORTS = ('horizon','pusher','object','orientation','carry')
LINKS = {'spatial':(0,1,2,3,4,5,6,7),'distance':(8,9,10,11),
         'combined':tuple(range(12)),'command':tuple(range(4,14)),
         'history':tuple(range(14))}
STEPS = 420
WIDTH = 48


def spatial(x,g):
    local,_ = Advisor.features(x,g)
    d = ((g-x)*256).view(-1,3,2).norm(dim=2)
    return torch.cat((local,d/120,d.norm(dim=1,keepdim=True)/200),dim=1)


def targets(data,motor):
    z,a = data['emb'],data['action']
    # Compose goals at multiple distances. Keep clips separate in score aggregation.
    seq = []
    for h in (5,8,9,10):
        for j in range(11-h):
            seq.append((z[:,j],z[:,j+h],z[:,j+h//2],h))
    feature,waypoint,labels = [],[],[]
    for x,g,m,h in seq:
        feature.append(spatial(x,g))
        labels.append(x.new_full((len(x),1),float(h>5)))
        if h>5:
            # Learn bends relative to straight interpolation, using the local axes at x.
            base = (x+g)*.5
            shift = (m-base)*256/48
            waypoint.append(torch.cat([project(v,frame(x)) for v in shift.split(2,dim=1)],1))
    points = torch.stack(waypoint,dim=1)
    all_x = torch.stack(feature,dim=1)
    long_x = all_x[:,6:]
    result = dict(horizon=(all_x,torch.stack(labels,dim=1)))
    for k,key in enumerate(PORTS[1:4]):
        result[key] = (long_x,points[:,:,2*k:2*k+2])
    # At the next block boundary only the previous controls and proposed block are known.
    pred = motor(a[:,1:]).detach()
    delta = (z[:,2:,:2]-z[:,1:-1,:2])*256
    result['carry'] = (torch.cat([a[:,:-1,-4:],a[:,1:]],2),(delta-pred)/8)
    return result


def losses(port,out,y):
    if port=='horizon':
        return F.binary_cross_entropy_with_logits(out,y,reduction='none')
    return ((out-y).square()+.01).sqrt()-.1


def evaluate(port,estimate,y):
    # Per original clip; overlapping windows are not independent observations.
    loss = losses(port,estimate,y).mean((1,2))
    return [float(q.mean()) for q in (loss,*loss.chunk(2))]


def candidate(port,link,train,valid,seed,device):
    torch.manual_seed(seed)
    cols = list(LINKS[link])
    x,y = train[port]
    net = network(len(cols),y.shape[-1],WIDTH)
    def cost(pred,truth):
        return losses(port,pred,truth).mean()
    local_fit(net,(x[:,:,cols].flatten(0,1),y.flatten(0,1)),cost,STEPS,seed,device)
    net.requires_grad_(False)
    vx,vy = valid[port]
    pred = net(vx[:,:,cols])
    score = evaluate(port,pred,vy)
    base = evaluate(port,torch.zeros_like(vy),vy)
    gain = [1-s/max(1e-6,b) for s,b in zip(score,base)]
    params = sum(v.numel() for v in net.parameters())
    eligible = gain[0]>.035 and min(gain[1:])>0
    report = dict(link=link,params=params,score=score,gain=gain,eligible=eligible)
    model = dict(cols=cols,width=WIDTH,out=y.shape[-1],state=net.state_dict())
    return report,model


def grow(root,seed,backend,out):
    torch.set_num_threads(1)
    folder = out/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'bank.pt').exists():
        raise FileExistsError('Choose a fresh --out for a new fit')
    train,valid,scale,ids = splits(root)
    base = load(BASE/str(seed),seed)
    assert torch.equal(base['stats'],torch.from_numpy(scale))
    assert torch.equal(base['ids'],torch.from_numpy(ids))
    motor = Assembly.restore(base['versions'][-1]).motor
    device,name = device_for(backend)
    fit,val = targets(train,motor),targets(valid,motor)
    report,bank = {},{}
    for k,port in enumerate(PORTS):
        tx,ty = fit[port]
        debt = evaluate(port,torch.zeros_like(ty),ty)
        vx,vy = val[port]
        base_loss = evaluate(port,torch.zeros_like(vy),vy)
        log = dict(debt=debt,validation=base_loss,windows=tx.shape[0]*tx.shape[1],
                   candidates=[],selected=None)
        report[port] = log
        if min(debt[1:])<.025:
            continue
        offers = ('command','history') if port=='carry' else ('distance','spatial','combined')
        best = 0.
        for i,link in enumerate(offers):
            info,model = candidate(port,link,fit,val,seed+100*k+i,device)
            log['candidates'].append(info)
            utility = info['gain'][0]-.001*len(model['cols'])
            if info['eligible'] and utility>best:
                best = utility
                log['selected'] = link
                bank[port] = model
        print(seed,port,log['selected'],round(best,3),flush=True)
    parent = digest(BASE/str(seed)/'weights.pt')
    obj = dict(seed=seed,base=parent,bank=bank)
    torch.save(obj,folder/'bank.pt')
    summary = dict(seed=seed,device=name,roles=report,base=parent,
                   source=digest(Path(__file__)),weights=digest(folder/'bank.pt'))
    (folder/'growth.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


def restore(folder,seed):
    log = json.loads((folder/'growth.json').read_text())
    assert log['source']==digest(Path(__file__)) and log['weights']==digest(folder/'bank.pt')
    record = torch.load(folder/'bank.pt',weights_only=True)
    assert record['seed']==seed and record['base']==digest(BASE/str(seed)/'weights.pt')
    units = {}
    for name,unit in record['bank'].items():
        net = network(len(unit['cols']),unit['out'],unit['width'])
        net.load_state_dict(unit['state'])
        units[name]=(unit['cols'],net.requires_grad_(False).eval())
    return units


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--backend',choices=('cpu','directml'),default='directml')
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    args = parser.parse_args()
    for seed in args.seeds:
        grow(args.root,seed,args.backend,args.out)
