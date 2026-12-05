#!/usr/bin/env python3
"""One resumable queue: official SynCity, native renders, paper figure and compile."""
import json
import os
from pathlib import Path
import subprocess
import time
import requests

ROOT=Path(__file__).resolve().parents[1]
PY='/opt/conda/envs/smw/bin/python'
SERVER=Path('/root/gpufree-data/Code_base/syncity/FLUX_inpainting_server')
BETA=Path('/root/gpufree-data/models/FLUX.1-dev-Controlnet-Inpainting-Beta')

def state(stage,**extra):
    (ROOT/'pipeline_status.json').write_text(json.dumps({'stage':stage,'updated_unix':time.time(),**extra},indent=2)+'\n')

def healthy():
    try:return requests.get('http://127.0.0.1:7861/config',timeout=3).status_code==200
    except requests.RequestException:return False

def main():
    state('waiting_for_beta_checkpoint_and_existing_assets')
    while not ((BETA/'verified_sha256.txt').exists() and (ROOT/'EXISTING_ASSETS_COMPLETE').exists()):time.sleep(20)
    if not healthy():
        state('starting_official_beta_server')
        env=dict(os.environ,CUDA_HOME='/usr/local/cuda',HF_HUB_OFFLINE='1',
            HF_HOME='/root/gpufree-data/huggingface',FLUX_MODEL_PATH='/root/gpufree-data/models/FLUX.1-dev',
            FLUX_CONTROLNET_PATH=str(BETA),FLUX_OFFLOAD='sequential',GRADIO_SERVER_PORT='7861',
            OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1',PWD=str(SERVER))
        with (ROOT/'logs/flux_beta.log').open('a') as log:
            server=subprocess.Popen([PY,'-u','app.py'],cwd=SERVER,env=env,stdout=log,stderr=subprocess.STDOUT)
        (ROOT/'flux_beta.pid').write_text(str(server.pid)+'\n')
        for _ in range(120):
            if healthy():break
            if server.poll() is not None:raise RuntimeError('Beta FLUX server failed; inspect logs/flux_beta.log')
            time.sleep(5)
        else:raise RuntimeError('Beta FLUX server did not become healthy in ten minutes')
    for stage,script in [('generating_syncity','queue_syncity.py'),('exporting_native_panels','prepare_assets.py'),
                         ('building_and_compiling_figure2','finalize_figure.py')]:
        state(stage)
        with (ROOT/'logs'/f'{script}.log').open('a') as log:
            subprocess.run([PY,'-u',str(ROOT/'scripts'/script)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    state('exported_awaiting_visual_review')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('failed',error=str(exc));raise
