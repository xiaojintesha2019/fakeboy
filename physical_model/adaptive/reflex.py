"""Act on measurements before the next full planning cycle."""
import torch
from ..coordination.control import DriveLoop
from ..coordination.network import Assembly, errors
from ..benchmarks.differentiation.tree import effective_inputs
from ..benchmarks.central.specialists import frame, outcome

LOCAL_ROUNDS = 3
LOCAL_BATCH = 100
GLOBAL_ROUNDS = 16


class ContextAssembly(Assembly):
    """Remember local relative errors separately for translation and rotation."""
    def __init__(self,tree,linked=True):
        super().__init__(tree,linked)
        self.memory = []

    def clear(self):
        self.memory.clear()
        self.credit.zero_()

    def weights(self,context,prior,adjust=None):
        if not self.linked or adjust is not None or not self.memory:
            return super().weights(context,prior,adjust)
        # No global penalty for losing a competition in another contact regime.
        keys = torch.stack([m[0] for m in self.memory])
        scores = torch.stack([m[1] for m in self.memory])
        dist = (context[:,None,:4]-keys).square().sum(-1)
        age = torch.arange(len(keys)-1,-1,-1,dtype=dist.dtype)
        influence = (-dist/1.5-age*.35).exp()
        bias = (influence @ scores.flatten(1))/influence.sum(1,keepdim=True).clamp_min(1.)
        return super().weights(context,prior,bias.view(-1,2,self.count))

    @torch.no_grad()
    def observe(self,x,a,y,update):
        motion = (y[:2]-x[:2])*256
        feature = effective_inputs(x[None],motion[None])
        pred = torch.stack([unit(feature) for unit in self.tree.leaves.values()],1)
        costs = errors(pred,outcome(x[None],y[None],frame(x[None])))[0].clamp_max(2.)
        _,ctx,prior,_ = self.messages(x[None],a[None])
        before = self.weights(ctx,prior)[0]
        if self.linked and update:
            reward = ((costs.mean(1,keepdim=True)-costs)*1.6).clamp(-1.,1.)
            self.memory = (self.memory+[(feature[0,:4].clone(),reward)])[-4:]
        return dict(costs=costs.tolist(),weights=before.tolist(),
                    after=self.weights(ctx,prior)[0].tolist())


class Reflex(DriveLoop):
    def reset(self):
        super().reset()
        self.model.clear()
        self.last_correction = 0

    @torch.no_grad()
    def complete(self,y,valid=True):
        before = self.gain
        result = super().complete(y,valid)
        if result['valid'] and self.calibrate:
            expected = torch.tensor(result['expected'])
            measured = torch.tensor(result['measured'])
            # A large aligned under-response can bypass the two-sample median.
            if expected.norm()>20 and measured.norm()>6:
                proj = float((expected@measured)/expected.square().sum())
                cosine = float((expected@measured)/(expected.norm()*measured.norm()))
                if cosine>.96 and .4<proj<.78*before:
                    self.gain = max(.45,proj)
                    self.history = [proj]
            result['gain'] = self.gain
        return result

    def achievable(self,a):
        # Predict only the commanded range remaining after inverse compensation.
        shape = a.shape
        raw = a.reshape(-1,5,2)*self.std+self.mu
        nominal = (raw/self.gain).clamp(-1.,1.)*self.gain
        return ((nominal-self.mu)/self.std).reshape(shape)

    @torch.no_grad()
    def revise(self,x,goal,tail,expected,report,generator):
        """Search only unissued actions, with the original queue as a protected candidate."""
        if self.pending is not None:
            raise RuntimeError('Only revise after a completed block')
        if not len(tail) or not report['valid']:
            return tail,dict(samples=0,changed=False)
        residual = (expected-x)*256
        err = float(residual.norm())
        if err<6 and abs(report['gain']-report['before'])<.12:
            return tail,dict(samples=0,changed=False,error=err)
        original = tail.flatten(1)
        seed = original.clone()
        # Catch up to the originally predicted path, distributing large corrections.
        correction = residual[:2].clamp(-40,40) @ self.controller.inverse
        seed[0] += correction*(.8 if len(seed)>1 else 1.)
        if len(seed)>1:
            seed[1] += .2*correction
        mean = seed
        std = torch.full_like(mean,min(.65,.22+err/100))
        best,initial,cost_best = original,None,float('inf')
        for _ in range(LOCAL_ROUNDS):
            noise = torch.randn((LOCAL_BATCH,*mean.shape),generator=generator)
            proposals = mean+noise*std
            proposals[:4] = torch.stack([original,seed,mean,best])
            actions = self.achievable(proposals)
            pred = self.model.rollout(x,actions)[:,-1]
            change = (actions-original).square().mean((1,2))
            cost = ((pred-goal)*256).square().sum(1)+24*change
            if not torch.isfinite(cost).all():
                raise FloatingPointError('Non-finite local plan')
            if initial is None:
                initial = float(cost[0])
            indices = cost.topk(12,largest=False).indices
            if float(cost[indices[0]])<cost_best:
                best = actions[indices[0]].clone()
                cost_best = float(cost[indices[0]])
            elite = actions[indices]
            mean,std = elite.mean(0),elite.std(0).clamp_min(.06)
        changed = initial-cost_best>max(4.,.04*initial)
        if changed:
            self.last_correction += 1
            # The controller uses this prediction to judge advice next cycle.
            self.controller.forecast = self.model.rollout(x,best[None])[0,-1].clone()
        return (best.view_as(tail) if changed else tail),dict(
            samples=LOCAL_ROUNDS*LOCAL_BATCH,changed=changed,error=err,
            baseline=initial,selected=cost_best,remaining=len(tail))
