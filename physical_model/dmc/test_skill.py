import unittest
import numpy as np
from .skill_eval import prepare,OUT,episode,json
from .skill import extract,SkillPolicy
from .skill_credit import credit
from .skill_audit import audit


class Skills(unittest.TestCase):
    def test_no_reward(self):
        self.assertIsNone(extract([(np.ones((100,3)),np.zeros((100,3)))],'dummy'))

    def test_credit_boundaries(self):
        skill = {'center':[0.],'scale':[1.]}
        x = np.zeros((50,2))
        y = x.copy()
        y[-1,-1] = 1.
        self.assertIsNone(credit(x,y,[False]*50,skill))
        np.testing.assert_allclose(credit(x,y,[False]*49+[True],skill),[1,1,1])
        np.testing.assert_allclose(credit(x,y,[True]+[False]*49,skill),[1,0,.5/40])

    def test_replay(self):
        task = 'cartpole-balance'
        model,bank = prepare(task,23)
        s = bank['local']
        p = SkillPolicy(model,s,draw_shape=(5,64))
        _,y = episode(task,23300,p)
        row = next(r for r in json.loads((OUT/'trials-23.json').read_text())
                   if r['case']==23300 and r['mode']=='multi' and r['task']==task)
        self.assertEqual(p.calls,row['calls'])
        self.assertAlmostEqual(y[:,-1].sum()*10,row['reward'])
        self.assertGreater(p.calls,0)
        p(np.array(s['center']),1,np.random.default_rng(5),(None,np.ones(5)*1e6))
        self.assertGreater(p.rejected,0)

    def test_audit(self):
        self.assertEqual(audit(),json.loads((OUT/'audit.json').read_text()))
