"""Post-screening replication on new training, validation and evaluation seeds."""
from .run import ROOT,TASKS,evaluate,json

NEW = (61,73,89,97,103,127,131,149)

if __name__=='__main__':
    for task in TASKS[:2]:
        for seed in NEW:
            path = ROOT/'results'/f'{task}-{seed}.json'
            result = evaluate(task,seed)
            if path.exists():
                assert json.loads(path.read_text())==result
            else:
                path.write_text(json.dumps(result,indent=2,allow_nan=False))
            print(task,seed,flush=True)
