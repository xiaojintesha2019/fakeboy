"""Extract official evaluation points at fixed commits, without smoothing."""
import csv
import gzip
import json
import subprocess
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).parent
TD = 'https://raw.githubusercontent.com/nicklashansen/tdmpc2/332f19e4aba4bffe2dc736f45ea7f7bdc585903a/results/tdmpc2/'
DV = 'https://raw.githubusercontent.com/danijar/dreamerv3/e01491fad6434b2245a3b8ca201dd7faedcc458c/scores/dmc_proprio-dreamerv3.json.gz'


def fetch(url):
    raw = subprocess.check_output(['curl','--retry','3','-fsSL',url])
    return raw,hashlib.sha256(raw).hexdigest()


def extract(task):
    raw,sha = fetch(TD+task+'.csv')
    rows = list(csv.DictReader(raw.decode().splitlines()))
    return task,dict(sha256=sha,series={s:[[int(r['step']),float(r['reward'])] for r in rows if r['seed']==s]
        for s in sorted({r['seed'] for r in rows})})


if __name__=='__main__':
    from .run import TASKS
    raw,sha = fetch(DV)
    rows = json.loads(gzip.decompress(raw))
    dream = {task:{str(r['seed']):list(zip(r['xs'],r['ys'],strict=True))
        for r in rows if r['task']=='dmc_'+task.replace('-','_')} for task in TASKS}
    with ThreadPoolExecutor(4) as pool:
        td = dict(pool.map(extract,TASKS))
    result = dict(dream_url=DV,td_url=TD,dream_sha256=sha,dream=dream,td=td)
    (ROOT/'results/references.json').write_text(json.dumps(result,allow_nan=False))
