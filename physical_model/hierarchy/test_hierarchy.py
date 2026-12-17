import unittest
import numpy as np
from .runtime import Hierarchy,layer_output,terms
from .collect import OUT,read
from .learn import grow,history


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec=read(OUT/'11/hierarchy.json')
        cls.obs=np.random.default_rng(11).uniform(-.5,.5,(15,7))

    def test_ancestry(self):
        for seed in (11,23,47):
            spec=read(OUT/str(seed)/'hierarchy.json')
            names=[u['id'] for u in spec['base']['units']]
            required=set(names)
            for layer in spec['layers']:
                self.assertEqual(names,layer['inputs'])
                for i,j in layer['pairs']:
                    self.assertTrue(required & {names[i],names[j]})
                for w in layer['mass']:
                    self.assertGreaterEqual(sum(t>=.04 for t in w),3)
                    self.assertLessEqual(max(w),.65)
                    self.assertAlmostEqual(sum(w),1)
                required=set(layer['names'])
                names.extend(layer['names'])

    def test_batch_and_stream(self):
        loop=Hierarchy(self.spec)
        reset=np.arange(len(self.obs))%5==0
        rows=[]
        for x,r in zip(self.obs,reset):
            if r:
                loop.reset()
            rows.append(loop.step(x)[0])
        for layer in self.spec['layers']:
            x=np.array([[r[k] for k in layer['inputs']] for r in rows])
            y=layer_output(x,history(x,reset,layer['decay']),layer)
            np.testing.assert_allclose(y,[[r[k] for k in layer['names']] for r in rows],atol=1e-8)

    def test_intervention_and_reset(self):
        a,b=Hierarchy(self.spec),Hierarchy(self.spec)
        unit=self.spec['layers'][0]['names'][0]
        x,y=self.obs[:2]
        before,p=a.step(x)
        masked,q=b.step(x,disabled={unit})
        self.assertEqual(masked[unit],0)
        self.assertNotEqual(before[unit],0)
        self.assertNotEqual(before['L3.1'],masked['L3.1'])
        self.assertFalse(np.allclose(p,q))
        a.step(y)
        a.step(None)
        np.testing.assert_allclose(a.step(x)[1],p)

    def test_perfect_fit_stops(self):
        x=np.ones((40,6))
        data=x,np.zeros((40,4)),np.zeros(40,bool),np.zeros((40,7))
        spec,log=grow(self.spec['base'],data,data)
        self.assertFalse(spec['layers'])
        self.assertEqual(log[0]['retained'],0)

    def test_temporal_order(self):
        x=np.array([2.,3.])
        h=np.array([1.,0.])
        self.assertEqual(terms(x,h,[0],[1])[-1],-terms(h,x,[0],[1])[-1])
