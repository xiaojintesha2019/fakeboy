"""After unpacking, run python demo.py with NumPy installed."""
import json
from pathlib import Path
import numpy as np
from runtime import Hierarchy

root=Path(__file__).resolve().parent
for seed in (11,23,47):
    spec=json.loads((root/f'{seed}.json').read_text())
    inputs=json.loads((root/f'{seed}-example.json').read_text())
    bank=Hierarchy(spec)
    for b in inputs:
        if b is None:
            bank.reset()
            continue
        a,y=bank.step(b['input'])
        np.testing.assert_allclose(y,b['estimate'],atol=1e-7)
        np.testing.assert_allclose(list(a.values()),list(b['activations'].values()),atol=1e-7)
    print(seed,'replay OK')
