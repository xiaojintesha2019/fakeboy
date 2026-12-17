"""Small deployment wrapper. Keep only the chosen seed's concept store on disk."""
import json
from pathlib import Path
from .memory import Concepts,credit
from .experiment import agent
from .collect import prepare,digest
from ..coevolution.experiment import PREVIOUS


class Session:
    def __init__(self,seed,path=None,*,initial=None):
        self.seed=seed
        self.path=Path(path) if path else None
        self.identity=digest(PREVIOUS/str(seed)/'graphs.json')
        if self.path and self.path.exists():
            record=json.loads(self.path.read_text(encoding='utf8'))
            if record['seed']!=seed or record['graph_source']!=self.identity:
                raise ValueError('The checkpoint belongs to another controller')
            self.memory=Concepts.load(record['bank'])
        elif initial is not None:
            self.memory=Concepts.load(json.loads(Path(initial).read_text(encoding='utf8')))
        else:
            self.memory=Concepts()
        self.controller=agent(*prepare(seed),seed,self.memory)

    def finish(self,trial,reference=None):
        """Call exactly once after a completed training task. No baseline means zero paired bonus."""
        rows=credit(trial,trial if reference is None else reference)
        candidate=Concepts.load(self.memory.dump())
        for row in rows:
            candidate.learn(row)
        if self.path:
            self.path.parent.mkdir(exist_ok=True,parents=True)
            tmp=self.path.with_suffix(self.path.suffix+'.tmp')
            payload=dict(seed=self.seed,graph_source=self.identity,bank=candidate.dump())
            tmp.write_text(json.dumps(payload,allow_nan=False,separators=(',',':')),encoding='utf8')
            tmp.replace(self.path)
        self.memory=self.controller.memory=candidate
        return len(rows)
