"""Derive reachability from experienced transitions. No maze array or privileged state."""
import heapq
import gymnasium as gym
import ogbench
import numpy as np
from .general_bench import OUT,save


def reset(env,seed,goal=None):
    np.random.seed(seed)
    env.action_space.seed(seed)
    x,info = env.reset(seed=seed,options={'task_id':goal} if goal else {})
    return x,info['goal']


def key(x):
    return tuple(np.rint(x).astype(int))


def explore(env,seed):
    rng = np.random.default_rng(seed)
    edges = {}
    for i in range(30):
        x,_ = reset(env,seed+i)
        for j in range(1000):
            if j%12==0:
                act = rng.uniform(-1,1,2)
            y,_,done,tr,_ = env.step(act)
            a,b = key(x),key(y)
            if a!=b:
                edges.setdefault(a,set()).add(b)
                edges.setdefault(b,set()).add(a)
            x = y
            if done or tr:
                break
    return edges


def plan(edges,x,g):
    nodes = np.array(sorted(edges))
    start,end = [tuple(nodes[np.argmin(np.linalg.norm(nodes-p,axis=1))]) for p in [x,g]]
    seen = {start:None}
    todo = [(0,start)]
    while todo:
        d,u = heapq.heappop(todo)
        if u==end:
            path = []
            while seen[u] is not None:
                path.append(np.array(u))
                u = seen[u]
            return path[::-1]
        for v in sorted(edges[u]):
            if v not in seen:
                heapq.heappush(todo,(d+1,v))
                seen[v]=u
    return []


def evaluate(env,seed,task,edges):
    x,g = reset(env,seed,task)
    initial = np.r_[x,g].tolist()
    route = plan(edges,x,g) if edges else []
    length = len(route)
    for j in range(1000):
        while route and np.linalg.norm(route[0]-x)<.56:
            route.pop(0)
        target = route[0] if route else g
        x,_,d,tr,info = env.step(np.clip((target-x)*5,-1,1))
        if info['success'] or d or tr:
            break
    return dict(initial=initial,success=int(info['success']),steps=j+1,path=length)


if __name__=='__main__':
    for size in ('medium','large'):
        env = gym.make('pointmaze-'+size+'-v0')
        edges = explore(env,701000)
        rows = []
        for t in range(1,6):
            for i in range(5):
                a,b = [evaluate(env,702000+t*10+i,t,graph) for graph in [None,edges]]
                assert a['initial']==b['initial']
                rows.append(dict(task=t,straight=a,graph=b))
        print(size,len(edges),[sum(r[m]['success'] for r in rows) for m in ['straight','graph']])
        save(OUT/f'{size}.json',dict(nodes=len(edges),trials=rows))
        env.close()
