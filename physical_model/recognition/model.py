"""Local denoisers, prototype salience, and consensus across ambiguous matches."""
import numpy as np
import torch
from ..concepts.memory import DIM,Concepts,merit,signature


def keys(records):
    return np.stack([signature(b['expected'],b['measured'],np.subtract(b['y'][2:],b['x'][2:]),
                               b['evolution']['progress']) for t in records for b in t['trace']
                     if 'proposed' in b['evolution']])


def fit(records,bank,seed):
    x=keys(records)
    mu=x.mean(0)
    std=x.std(0).clip(min=.1)
    centers=np.stack([c.center for c in bank.cells])
    labels=np.linalg.norm(x[:,None]-centers,axis=2).argmin(1)
    # A dimension matters if it separates this neighborhood from other prototypes
    # more than it fluctuates locally. Shrink small sample estimates towards the pool.
    weights=[]
    for i,c in enumerate(centers):
        within=((x[labels==i]-c)**2).sum(0)
        scale=(within+8*std**2)/(8+(labels==i).sum())
        contrast=np.mean((centers-c)**2,axis=0)
        a=np.sqrt(contrast/(scale+.025))
        weights.append(.65+.35*a/a.mean().clip(min=1e-6))
    rng=torch.Generator().manual_seed(81027+seed)
    W=torch.nn.Parameter(torch.randn(DIM,12,20,generator=rng)*.22)
    B=torch.nn.Parameter(torch.zeros(DIM,1,20))
    V=torch.nn.Parameter(torch.randn(DIM,20,2,generator=rng)*.12)
    C=torch.nn.Parameter(torch.zeros(DIM,1,2))
    opt=torch.optim.Adam([W,B,V,C],lr=.009,weight_decay=1e-5)
    corpus=torch.tensor(x,dtype=torch.float32)
    mean,stddev=map(lambda v:torch.tensor(v,dtype=torch.float32),(mu,std))
    for _ in range(1100):
        y=corpus[torch.randint(len(x),(128,),generator=rng)]
        mask=torch.rand(y.shape,generator=rng)>.25
        noisy=y+torch.randn(y.shape,generator=rng)*torch.rand(128,1,generator=rng)*.095
        fault=(torch.rand(y.shape,generator=rng)<.12)&mask
        noisy+=fault*torch.randn(y.shape,generator=rng).sign()*(.4+torch.rand(y.shape,generator=rng)*1.2)
        z=torch.cat((((noisy-mean)/stddev).clamp(-7,7)*mask,mask.float()),1)
        # Six disjoint parameter slices. No gradient passes through another output unit.
        raw=(torch.matmul(z,W)+B).tanh().bmm(V)+C
        pred,logit=raw.permute(1,0,2).unbind(-1)
        target=(y-mean)/stddev
        error=torch.nn.functional.smooth_l1_loss(pred,target,reduction='none')
        loss=(error*(1.+fault*2.)+.4*torch.nn.functional.binary_cross_entropy_with_logits(
            logit,fault.float(),reduction='none')).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    info=dict(version=1,n=len(x),mu=mu.tolist(),std=std.tolist(),weights=np.array(weights).tolist(),
              centers=centers.tolist(),params=[p.detach().numpy().tolist() for p in (W,B,V,C)])
    # Directional links: damage from hiding a second channel when predicting the first.
    model=Matcher(bank,info)
    links=np.zeros((DIM,DIM))
    for i in range(DIM):
        a=x.copy()
        a[:,i]=np.nan
        pred=model.predict(a)[0][:,i]
        baseline=np.mean((pred-x[:,i])**2)
        for j in range(DIM):
            b=a.copy()
            b[:,j]=np.nan
            q=model.predict(b)[0][:,i]
            links[i,j]=max(0.,float(np.mean((q-x[:,i])**2)-baseline))/std[i]**2
    info['links']=links.tolist()
    return info


class Matcher:
    def __init__(self,bank,info):
        self.bank=bank
        self.centers=np.stack([c.center for c in bank.cells])
        if info['version']!=1 or not np.array_equal(info['centers'],self.centers):
            raise ValueError('Recognition model does not match this concept store')
        self.mu,self.std,self.weights=(np.array(info[k]) for k in ('mu','std','weights'))
        self.w,self.b,self.v,self.c=map(np.array,info['params'])

    def predict(self,x):
        mask=np.isfinite(x)
        z=np.where(mask,np.asarray(x,float),self.mu)
        a=np.concatenate((((z-self.mu)/self.std).clip(-7,7)*mask,mask),axis=-1)
        y=(np.tanh(a@self.w+self.b)@self.v+self.c).transpose(1,0,2)
        return (self.mu+self.std*y[:,:,0]).clip(-1.5,1.5),1/(1+np.exp(-y[:,:,1]))

    def recognize(self,key,mode='full'):
        x=np.asarray(key,float)
        if x.shape!=(DIM,):
            raise ValueError('Expected a six-dimensional feedback key')
        mask=np.isfinite(x)
        clean=np.where(mask,x,self.mu)
        reliability=mask.astype(float)
        weights=np.ones_like(self.weights)
        reason=None
        if mode in ('denoise','weighted','full'):
            pred,bad=self.predict(x[None])
            alpha=np.where(mask,((bad[0]-.08)*1.65).clip(0.,1.),1.)
            alpha[np.abs(clean)>1.5]=1.
            clean=(1-alpha)*clean+alpha*pred[0]
            reliability=1-alpha
            if mode!='denoise':
                weights=self.weights*(.6+.4*reliability)
                weights=weights/weights.mean(1,keepdims=True)
        elif mode=='mask':
            weights=weights*mask*DIM/max(1,mask.sum())
        elif mode!='mean':
            raise ValueError(mode)
        d=np.sqrt((weights*(self.centers-clean)**2).sum(1))
        i,j=map(int,np.argsort(d)[:2])
        if mode=='full':
            if mask.sum()<3 or (abs(np.where(mask,x,0))>1.5).sum()>1:
                reason='insufficient'
            elif reliability.sum()<2.15 or d[i]>1.1:
                reason='unreliable'
            elif d[j]-d[i]<.035:
                reason='ambiguous'
        return dict(index=i if reason is None else -1,nearest=i,second=j,reason=reason,
                    restored=clean.tolist(),reliability=reliability.tolist(),distances=d.tolist())

    def candidates(self,report):
        if report['reason'] in ('insufficient','unreliable'):
            return []
        allowed=None
        if report['reason']=='ambiguous':
            # An uncertain identity can only propose a graph supported by both neighbors.
            a,b=(self.bank.cells[report[k]] for k in ('nearest','second'))
            allowed={g for g in a.slots.keys() & b.slots.keys()
                     if merit(a.slots[g])>.025 and merit(b.slots[g])>.025}
        matches=[]
        for i,(c,d) in enumerate(zip(self.bank.cells,report['distances'],strict=True)):
            if c.mass<1.99 or d>min(1.1,.42+1.25*c.radius):
                continue
            if allowed is not None and i not in (report['nearest'],report['second']):
                continue
            for pair,stat in c.slots.items():
                if merit(stat)>.025 and (allowed is None or pair in allowed):
                    matches.append((merit(stat)/(1+4*d*d),i,pair,d))
        return sorted(matches,key=lambda v:-v[0])

    def retrieve(self,key):
        return self.candidates(self.recognize(key))
