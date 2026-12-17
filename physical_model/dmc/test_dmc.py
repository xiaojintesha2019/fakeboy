import unittest
import json
import numpy as np
from .run import Model, episode, evaluate, ROOT
from .audit import summarize,TASKS,SEEDS,NEW


class Benchmark(unittest.TestCase):
    def test_replay(self):
        record = ROOT/'results/cartpole-swingup-11.json'
        self.assertEqual(json.loads(record.read_text()),evaluate('cartpole-swingup',11))

    def test_no_planning_branch_leakage(self):
        task = TASKS[1]
        model = Model([episode(task,i) for i in (21,22)],[episode(task,23)])
        self.assertTrue(model.layers)
        x,_ = episode(task,24)
        state = x[0,:-1]
        action,mem = model.policy('recursive')(state,1,np.random.default_rng(0),None)
        _,expected = model.predict('recursive',np.r_[state,action],None)
        for got,ref in zip(mem,expected,strict=True):
            np.testing.assert_allclose(got,ref,atol=1e-10)
        batch,_ = model.predict('recursive',x[1:3],mem)
        for row,p in zip(x[1:3],batch):
            np.testing.assert_allclose(model.predict('recursive',row,mem)[0],p,atol=1e-10)

    def test_summary(self):
        self.assertTrue(set(SEEDS).isdisjoint(NEW))
        results = json.loads((ROOT/'results/audit.json').read_text())
        for section,seeds in [('screen',SEEDS),('replication',NEW)]:
            for t,r in results[section].items():
                for k,v in summarize(t,seeds).items():
                    self.assertEqual(r[k],v)
