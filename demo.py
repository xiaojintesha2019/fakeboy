"""Run a learned inverse expression with a synthetic fault and a reset."""
import json
from pathlib import Path
import numpy as np
from physical_model.dmc.knowledge import Network

path = Path(__file__).resolve().parent / 'physical_model/dmc/results/knowledge/network.json'
spec = json.loads(path.read_text(encoding='utf8'))
model = Network(spec)
print('Learned terms', dict(zip(model.names, spec['coeff'])))
state = np.array([0., 1., 0., 0., 0.])
for event, flags in [('normal', {}), ('fault', {'trip':True}), ('latched', {}),
                     ('reset', {'reset':True}), ('resume', {})]:
    u = model.command(state, request=.3, offset=.1, response=1.25, **flags)
    print(event, 'INHIBIT' if u is None else round(u, 5))
