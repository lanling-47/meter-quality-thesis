"""Reproduce the main experiment in a separate folder in this workspace."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/'outputs'
REF=OUT/'meter_display_v73_20261214'
DATA=OUT/'meter_samples_reflow_v73_20261214'


def call(script,*args):
    subprocess.run([sys.executable,'-u',str(script),*map(str,args)],check=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',required=True,type=Path,help='Original four-point temperature workbook')
    ap.add_argument('--layout-source',required=True,type=Path,help='Original line layout PDF')
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--data-only',action='store_true')
    opt=ap.parse_args()
    if not all(p.is_file() for p in (opt.source,opt.layout_source)):
        ap.error('Both source files are required')
    folder=Path(tempfile.mkdtemp(prefix='meter_v73_replay_',dir=OUT))
    print('Isolated run:',folder,flush=True)
    check=folder/'check'
    check.mkdir()
    data=folder/'data'
    shutil.copy2(REF/'check/audit_v73.py',check)
    shutil.copy2(REF/'plan.json',folder)
    call(HERE/'test_communication.py')
    call(HERE/'test_display.py')
    call(HERE/'generator.py','--source',opt.source,'--layout-source',opt.layout_source,
         '--legacy-root',OUT/'meter_samples_v6_20261116','--output',data)
    call(check/'audit_v73.py','--data',data)
    def read(p):
        return json.loads(p.read_text(encoding='utf-8'))
    if read(data/'data_hashes.json')!=read(DATA/'data_hashes.json'):
        raise RuntimeError('CSV reproduction differs, training skipped')
    print('All nine original CSV digests reproduced.',flush=True)
    if opt.data_only:
        return
    args=['--data',data,'--run',folder]
    call(HERE/'train_v7.py',*args,'--workers',opt.workers)
    for stage in ('freeze','test'):
        call(HERE/'evaluate_v7.py',stage,*args)


if __name__=='__main__':
    main()
