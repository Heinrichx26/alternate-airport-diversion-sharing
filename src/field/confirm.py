"""Check monthly files and run the locked evaluation without replacing the development archive."""
import argparse
import calendar
import hashlib
import json
import time
from pathlib import Path

from study import study, threadpool_limits
from prepare_panel import DATA, OUT, stage
from replay import validate


def ready():
    manifest = json.loads((DATA/'manifest.json').read_text())
    for month, item in enumerate(manifest,1):
        assert item['days']==calendar.monthrange(2026,month)[1]
        assert item['url'].endswith(f'_2026_{month}.zip')
        assert item['rows']>100000
        raw=DATA/'monthly'/f'2026_{month}.zip'
        if raw.exists():
            assert hashlib.sha256(raw.read_bytes()).hexdigest()==item['sha256']
    return len(manifest)


def execute():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',action='store_true')
    parser.add_argument('--skip-refit',action='store_true')
    parser.add_argument('--await-data',action='store_true')
    args=parser.parse_args()
    if args.await_data:
        while len(json.loads((DATA/'manifest.json').read_text()))<9:
            entries=list((DATA/'monthly').glob('*'))
            if time.time()-max(path.stat().st_mtime for path in entries)>420:
                raise RuntimeError('Check availability of next month before locking cohort')
            time.sleep(10)
    months=ready()
    print('Verified through',months,flush=True)
    if args.stage:
        stage(months)
    validate()
    study('check')
    study('test')
    if not args.skip_refit:
        study('refit')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        execute()
