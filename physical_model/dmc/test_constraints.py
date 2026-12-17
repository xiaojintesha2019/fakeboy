import unittest
from .constraints import DOMAIN,forbidden,denies,learn_interlock,Guard
from .constraint_eval import OUT,json,trial,np,TASKS


class NegativeMemory(unittest.TestCase):
    def setUp(self):
        self.bank=json.loads((OUT/'bank.json').read_text())
        self.guard=Guard(self.bank,TASKS[0])

    def test_certificate(self):
        lock=self.bank['interlock']
        self.assertEqual(learn_interlock([(DOMAIN[i],forbidden(DOMAIN[i]))
                                         for i in self.bank['sampled_ids']]),lock)
        for bits in DOMAIN:
            self.assertEqual(denies(lock['rules'],bits),forbidden(bits))
        lock['rules'].pop()
        with self.assertRaises(ValueError):
            Guard(self.bank,TASKS[0])

    def test_interlock(self):
        g=self.guard
        self.assertTrue(g.allow([0.],trip=True,reset=True))
        self.assertFalse(g.allow([.01],service=True))
        self.assertFalse(g.allow([-.1],reset=True))
        self.assertFalse(g.allow([.2]))
        self.assertTrue(g.allow([0.],reset=True))
        self.assertTrue(g.allow([-1.]))

    def test_unknown(self):
        for x in [[np.nan],[np.inf],[1.01],[],[0.,0.]]:
            self.assertFalse(self.guard.allow(x))
            self.assertFalse(self.guard.allow([1.]))
        self.assertFalse(self.guard.observation([0,1,1,0,0]))
        self.assertTrue(self.guard.observation([0,1,0,0,0]))
        with self.assertRaises(ValueError):
            Guard(self.bank,'walker-stand')

    def test_conflict(self):
        with self.assertRaises(ValueError):
            learn_interlock([(DOMAIN[0],False),(DOMAIN[0],True)])

    def test_replay(self):
        rows=json.loads((OUT/'trials.json').read_text())
        for row in rows[:4]:
            self.assertEqual(trial(row['seed'],row['case'],row['mode'],self.bank)[0],row)
