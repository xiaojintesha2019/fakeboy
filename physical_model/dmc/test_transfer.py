import unittest
from .transfer_eval import OUT, GAIN, TASKS, evaluate, identify, json, np, ROOT
from .transfer_swing import evaluate as swing
from .experience import prototype
from .bridge_eval import NEW


class Transfer(unittest.TestCase):
    def test_sources(self):
        plans = [json.loads((ROOT/'results/chains'/f'bridge-{s}.json').read_text()) for s in NEW]
        np.testing.assert_array_equal(GAIN,prototype(plans)['gain'])

    def test_insufficient(self):
        with self.assertRaises(ValueError):
            identify([(np.zeros(4),1,np.zeros(4))]*10,GAIN)

    def test_replay(self):
        for name in ('combined','mujoco_hidden'):
            rows = json.loads((OUT/f'{name}.json').read_text())
            self.assertEqual(rows[0],evaluate(name,820000))
        self.assertEqual(swing(1.,830000,False),json.loads((OUT/'swing.json').read_text())[0])

    def test_audit(self):
        for name in TASKS:
            data=json.loads((OUT/f'{name}.json').read_text())
            self.assertEqual(len(data),5)
            for row in data:
                self.assertEqual(row['skill']['order'],row['truth'])
                self.assertEqual(row['skill']['direction'],row['sign'])
                self.assertEqual(row['steps']['mapped'],[row['cap']]*6)
                self.assertEqual(row['steps']['select'],row['steps'][row['choice']])
