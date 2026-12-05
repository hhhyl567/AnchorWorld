#!/usr/bin/env python3
"""Pause only this experiment's GPU workers; always resume after the candidate."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import psutil

ROOT=Path(__file__).resolve().parents[1]
PY='/opt/conda/envs/smw/bin/python'
NAME='aw_exp_grid3_case01_ob_seed3404'
OUT=ROOT/'outputs'/NAME
STATUS=ROOT/'anchor_candidate_status.json'

def save(stage,**kwargs):
    STATUS.write_text(json.dumps({'stage':stage,'updated_unix':time.time(),'output':str(OUT),**kwargs},indent=2)+'\n')

def main():
    paused=[]
    for p in psutil.process_iter(['pid','cmdline','create_time']):
        args=p.info['cmdline'] or []
        if any(str(ROOT/'scripts'/name) in args for name in ('queue_syncity.py','syncity_entry.py')):
            paused.append({'pid':p.pid,'created':p.create_time()})
    server=psutil.Process(int((ROOT/'flux_beta.pid').read_text()))
    paused.append({'pid':server.pid,'created':server.create_time()})
    (ROOT/'candidate_paused_processes.json').write_text(json.dumps(paused,indent=2)+'\n')
    # A separate watchdog resumes them even if this orchestrator is killed.
    watchdog='''import json,time,sys,psutil
parent=int(sys.argv[1]);items=json.loads(sys.argv[2])
while psutil.pid_exists(parent):time.sleep(5)
for item in items:
 try:
  p=psutil.Process(item['pid'])
  if p.create_time()==item['created']:p.resume()
 except psutil.Error:pass
'''
    subprocess.Popen([PY,'-c',watchdog,str(os.getpid()),json.dumps(paused)],start_new_session=True,
                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    def stop(signum,frame):raise SystemExit(f'interrupted by signal {signum}')
    signal.signal(signal.SIGTERM,stop)
    try:
        for item in paused:psutil.Process(item['pid']).suspend()
        save('generating',seed=3404,paused_pids=[x['pid'] for x in paused])
        env=dict(os.environ,CUDA_HOME='/usr/local/cuda',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                 HF_HOME='/root/gpufree-data/huggingface',PYTHONUNBUFFERED='1',
                 PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
        with (ROOT/'logs'/f'{NAME}.log').open('a') as log:
            subprocess.run([PY,'-u',str(ROOT/'scripts/generate_anchor_candidate.py'),
                str(ROOT/'configs'/f'{NAME}.json'),str(OUT)],cwd='/root/gpufree-data/StyleMorphWorld',
                env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            save('rendering',seed=3404)
            subprocess.run([PY,str(ROOT/'scripts/render_selected.py'),'grid3_case01','anchorworld_ob',
                str(OUT/'gaussians_scene.ply'),'--out',str(OUT/'previews_4096')],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        save('ready_for_visual_review',seed=3404,panels=str(OUT/'previews_4096'))
    except BaseException as exc:
        save('failed',error=str(exc));raise
    finally:
        for item in paused:
            try:
                p=psutil.Process(item['pid'])
                if p.create_time()==item['created']:p.resume()
            except psutil.Error:pass

if __name__=='__main__':main()
