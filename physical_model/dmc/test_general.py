import unittest
from .general_audit import audit,read,np
from .general_bench import Adaptive,episode,TASKS
from .frozen_bench import play


class General(unittest.TestCase):
    def test_summary(self):
        self.assertEqual(audit(),read('summary'))

    def test_prediction(self):
        data = [episode(TASKS[0],521000+i) for i in range(10)]
        m = Adaptive(data[:8],data[8:])
        self.assertTrue(np.all(m.weights>=0))
        x = data[0][0][:4]
        batch,_ = m.predict('mix',x,None)
        for a,b in zip(x,batch):
            np.testing.assert_allclose(m.predict('mix',a,None)[0],b,atol=1e-10)
        _,y = episode(TASKS[0],521101,m.policy('mix'))
        self.assertAlmostEqual(y[:,-1].sum()*10,read('cartpole-balance-521')['scores']['mix'][0])

    def test_frozen(self):
        for task in TASKS[:2]:
            self.assertAlmostEqual(play(task,521101,True),read('frozen')[task]['calibrated'][0])
