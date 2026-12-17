"""Fetch author-published LeWorldModel assets. Verify SHA256 before reading."""
import argparse
import concurrent.futures as cf
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

ASSETS = {
    'tworoom.pt': ('quentinll/lewm-tworoom/resolve/main/weights.pt', 72290849,
                   '566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd'),
    'pusht.pt': ('quentinll/lewm-pusht/resolve/main/weights.pt', 72290721,
                 '48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607'),
    'tworoom.tar.zst': ('datasets/quentinll/lewm-tworooms/resolve/main/tworoom.tar.zst', 3425937909,
                         '494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca'),
    'pusht_expert_train.h5.zst': ('datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst',
                                  13136247974, '7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318'),
}


def obtain(root, filename, endpoint, workers):
    remote, size, checksum = ASSETS[filename]
    dest = root / filename
    block = 32 * 1024 ** 2
    def fetch(start):
        part = root / f'{filename}.{start}.part'
        end = min(size, start + block)
        for _ in range(6):
            if part.exists() and part.stat().st_size == end - start:
                return part
            subprocess.run(['curl', '-fsSL', '--connect-timeout', '15', '--max-time', '160',
                            '-r', f'{start}-{end-1}', '-o', str(part), f'{endpoint}/{remote}'])
            if part.exists() and part.stat().st_size == end - start:
                return part
            time.sleep(2)
        raise IOError(part)
    if not dest.exists():
        tmp = root / (filename + '.download')
        with cf.ThreadPoolExecutor(workers) as pool, tmp.open('wb') as out:
            for n, part in enumerate(pool.map(fetch, range(0, size, block))):
                with part.open('rb') as source:
                    shutil.copyfileobj(source, out)
                if n % 10 == 0:
                    print(filename, out.tell(), '/', size, flush=True)
        with tmp.open('rb') as data:
            if hashlib.file_digest(data, 'sha256').hexdigest() != checksum:
                raise ValueError(f'Bad digest for {tmp}')
        tmp.replace(dest)
        for offset in range(0, size, block):
            (root / f'{filename}.{offset}.part').unlink()
    else:
        with dest.open('rb') as data:
            if hashlib.file_digest(data, 'sha256').hexdigest() != checksum:
                raise ValueError(f'Bad digest for {dest}')
    print('Verified', filename, flush=True)
    if filename.endswith('.zst'):
        import zstandard
        h5 = root / ('tworoom.h5' if 'tworoom' in filename else 'pusht_expert_train.h5')
        if h5.exists():
            return
        partial = h5.with_suffix('.partial')
        with dest.open('rb') as data, zstandard.ZstdDecompressor().stream_reader(data) as source, partial.open('wb') as out:
            if filename.endswith('.tar.zst'):
                with tarfile.open(fileobj=source, mode='r|') as tar:
                    member = next(item for item in tar if item.name.endswith('tworoom.h5') and item.isfile())
                    shutil.copyfileobj(tar.extractfile(member), out, 4 * 1024**2)
            else:
                shutil.copyfileobj(source, out, 4 * 1024**2)
        partial.replace(h5)
        print(h5, h5.stat().st_size, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--endpoint', default=os.getenv('HF_ENDPOINT', 'https://huggingface.co'))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--task', choices=['tworoom','pusht','both'], default='both')
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for name in ASSETS:
        if args.task == 'both' or name.startswith(args.task):
            obtain(args.root, name, args.endpoint.rstrip('/'), args.workers)
