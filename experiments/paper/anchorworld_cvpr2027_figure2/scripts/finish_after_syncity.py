#!/usr/bin/env python3
"""Wait for the GPU generation queue, then export and compile the complete figure."""
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
PY='/opt/conda/envs/smw/bin/python'

def main():
    while not (ROOT/'SYNCITY_COMPLETE').exists():
        status=json.loads((ROOT/'status.json').read_text()) if (ROOT/'status.json').exists() else {}
        if any(v.get('status')=='failed' for v in status.values()):
            raise RuntimeError('SynCity queue failed; inspect status.json and logs before resuming')
        time.sleep(30)
    for script in ('prepare_assets.py','finalize_figure.py'):
        subprocess.run([PY,str(ROOT/'scripts'/script)],cwd=ROOT,check=True)

if __name__=='__main__':main()
