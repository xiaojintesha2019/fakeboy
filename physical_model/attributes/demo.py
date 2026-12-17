"""Run with Python 3 and NumPy in the unpacked attribute-runtime directory."""
import json
from pathlib import Path
import numpy as np
from runtime import Bank

ROOT=Path(__file__).resolve().parent
for seed in ('11','23','47'):
    bank=Bank.load(ROOT/(seed+'-bank.json'))
    example=json.loads((ROOT/(seed+'-example.json')).read_text())
    n=0
    for block in example['blocks']:
        if block is None:
            bank.reset()
            continue
        values,y=bank.step(block['input'])
        np.testing.assert_allclose(y,block['estimate'],atol=1e-7)
        for name,value in values.items():
            np.testing.assert_allclose(value,block['activations'][name],atol=1e-7)
        n+=1
    print(f'Seed {seed} matched all {n} valid blocks with {len(bank.units)} standalone units.')
