import unittest
from .knowledge_eval import Network,OUT,json,np,PREV,run,CASES
from .knowledge_audit import audit


class Knowledge(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((OUT/'network.json').read_text())
        self.net = Network(self.spec)
        self.obs = np.array([0.,1.,0.,0.,0.])

    def test_relearn(self):
        self.assertEqual(audit(),json.loads((OUT/'audit.json').read_text()))

    def test_veto(self):
        call = lambda **flags:self.net.command(self.obs,.3,.1,1.,**flags)
        self.assertIsNone(call(trip=True))
        self.assertIsNone(call())
        self.assertIsNone(call(reset=True))
        self.assertAlmostEqual(call(),.2,delta=.02)
        self.assertIsNone(self.net.command(self.obs,.3,.1,0))
        self.assertIsNone(self.net.command(self.obs,.3,.1,np.nan))

    def test_broken_links(self):
        self.spec['edges'].pop()
        with self.assertRaises(ValueError):
            Network(self.spec)

    def test_expression(self):
        self.assertEqual(self.net.names,['request/response','offset/response'])
        self.assertEqual(self.net.command(self.obs,100.,0.,1.),1.)
        self.assertIsNone(self.net.command(np.zeros(5),.3,0.,1.))
        self.assertIsNone(self.net.command(self.obs,.3,0.,1.))

    def test_replay(self):
        plan = json.loads((PREV/'plan-307.json').read_text())
        for r in json.loads((OUT/'trials-307.json').read_text())[:20]:
            if r['mode'] in ('protected','generated'):
                j = r['condition']
                self.assertEqual(dict(condition=j,**run(plan,r['case'],*CASES[j],r['mode'],self.spec)),r)
