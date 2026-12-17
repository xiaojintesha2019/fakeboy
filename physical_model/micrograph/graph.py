"""Bounded two-channel computation graphs. Edge zero denotes the raw command."""
import numpy as np

OPS=('linear','abs','square','tanh','product','spin','stretch','norm')
DECAY=(0.,.25,.5,.75,.9)
LIMIT=5
STATIC=(('linear',0,0,0.,0.),('abs',0,0,0.,0.),('linear',0,0,0.,.5))


def unpack(obj):
    graph=tuple(map(tuple,obj))
    if not 1<=len(graph)<=LIMIT:
        raise ValueError('Invalid graph size')
    for k,(op,i,j,beta,alpha) in enumerate(graph):
        if (op not in OPS or not all(isinstance(v,int) and 0<=v<=k for v in (i,j))
                or alpha not in DECAY or not -1<=beta<=1):
            raise ValueError('Cyclic or unsupported node')
    return graph


def compute(graph,commands,initial=None):
    """Input [..., time, xy]. A scan is pure; never update committed state in-place."""
    sources=[commands]
    states=[]
    for k,(op,i,j,beta,alpha) in enumerate(graph):
        u=sources[i]+beta*sources[j]
        if op=='abs':
            z=abs(u)
        elif op=='square':
            z=u*abs(u)
        elif op=='tanh':
            z=np.tanh(3*u)*.5
        elif op=='product':
            z=sources[i]*sources[j]
        elif op=='spin':
            z=np.stack((-u[...,1],u[...,0]),-1)
        elif op=='stretch':
            z=u*np.array([1.,-1.])
        elif op=='norm':
            z=u*np.linalg.norm(u,axis=-1,keepdims=True)
        else:
            z=u
        z=z.clip(-1.5,1.5)
        if alpha:
            h=np.zeros_like(z[...,0,:]) if initial is None else initial[...,k,:].copy()
            for t in range(z.shape[-2]):
                h=alpha*h+(1-alpha)*z[...,t,:]
                z[...,t,:]=h
        sources.append(z)
        states.append(z[...,-1,:])
    return np.stack(sources[1:],axis=-1),np.stack(states,axis=-2)


def node(rng,k,stateful):
    op=str(rng.choice(OPS))
    i,j=map(int,rng.integers(0,k+1,size=2))
    beta=float(rng.choice([-.5,0.,0.,.5])) if k and op!='product' else 0.
    alpha=float(rng.choice(DECAY)) if stateful and rng.random()<.55 else 0.
    return op,i,j if beta or op=='product' else 0,beta,alpha


def mutate(g,rng,stateful):
    nodes=list(g)
    k=int(rng.integers(len(g)))
    op,i,j,b,a=g[k]
    choices=['operator','wire','weight']
    if stateful:
        choices.append('memory')
    if len(g)<LIMIT:
        choices+=['insert','insert']
    if len(g)>1:
        choices.append('delete')
    edit=str(rng.choice(choices))
    if edit=='insert':
        nodes.append(node(rng,len(g),stateful))
    elif edit=='delete':
        nodes.pop(k)
        def redirect(src):
            if src==k+1:
                return i
            return src-int(src>k+1)
        nodes=[(fn,redirect(p),redirect(q),w,h) for fn,p,q,w,h in nodes]
    elif edit=='wire':
        nodes[k]=(op,int(rng.integers(k+1)),int(rng.integers(k+1)),b,a)
    elif edit=='operator':
        nodes[k]=(str(rng.choice(OPS)),i,j,b,a)
    elif edit=='weight':
        nodes[k]=(op,i,j,float(rng.choice([-.75,-.5,-.25,0.,.25,.5,.75])),a)
    else:
        nodes[k]=(op,i,j,b,float(rng.choice(DECAY)))
    return unpack([(fn,p,q if w or fn=='product' else 0,0. if fn=='product' else w,h)
                   for fn,p,q,w,h in nodes]),edit


def fit(f,y):
    # Readout: a scalar gain per vector node. Both coordinates stay together.
    k=f.shape[-1]
    return np.linalg.solve(np.einsum('...ndk,...ndl->...kl',f,f)+100*np.eye(k),
                           np.einsum('...ndk,...nd->...k',f,y)[...,None])[...,0]


def inverse(graph,w,nominal,state):
    """Bounded search over unissued controls. Internal memories start at the same point."""
    best=nominal.clip(-1,1)
    def error(cmd):
        return cmd+compute(graph,cmd,state)[0]@w-nominal
    residual=error(best)
    for _ in range(6):
        trial=(best-.8*residual).clip(-1,1)
        delta=error(trial)
        if np.linalg.norm(delta)>=np.linalg.norm(residual):
            break
        best,residual=trial,delta
    return best
