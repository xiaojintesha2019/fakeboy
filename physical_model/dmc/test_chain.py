import unittest
import numpy as np
from .chain import difference,rollout,step
from .chain_audit import audit
from .chain_eval import OUT,json,trial
from .bridge import Capture


class ChainTest(unittest.TestCase):
    def test_wrap(self):
        np.testing.assert_allclose(difference(np.array([0.,np.pi+.1,0.,0.]),[0.,-np.pi,0.,0.]),
                                   [0.,.1,0.,0.])

    def test_rollout(self):
        p = json.loads((OUT/'bridge-211.json').read_text())
        a = np.array(p['actions'])
        w = np.array(p['weights'])
        path = rollout(np.array(p['start']),np.stack([a,a]),w)
        np.testing.assert_allclose(path[0],p['path'],atol=1e-10)
        np.testing.assert_allclose(path[1,1],step(path[0,0],a[0],w))

    def test_replay(self):
        p = json.loads((OUT/'bridge-241.json').read_text())
        rows = json.loads((OUT/'bridge-trials-241.json').read_text())
        for r,mode in zip(rows[2:4],['approach_only','full']):
            result = trial(p,None,mode,r['case'],Capture)
            self.assertEqual(result,dict(r,mode=mode))

    def test_metrics(self):
        self.assertEqual(audit(),json.loads((OUT/'audit.json').read_text()))
