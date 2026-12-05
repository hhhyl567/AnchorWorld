#!/usr/bin/env python3
"""Run the two explicitly selected SynCity cases without altering source runs."""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPO=Path('/root/gpufree-data/Code_base/syncity')
PY='/opt/conda/envs/smw/bin/python'
STATUS=ROOT/'status.json'


def save(status):
    temporary=STATUS.with_suffix('.tmp')
    temporary.write_text(json.dumps(status,indent=2)+'\n');temporary.replace(STATUS)


def command(cmd,log):
    env=dict(os.environ,PWD=str(REPO),CUDA_HOME='/usr/local/cuda',HF_HUB_OFFLINE='1',
             HF_HOME='/root/gpufree-data/huggingface',ATTN_BACKEND='xformers',
             SPCONV_ALGO='native',PYTHONUNBUFFERED='1',
             FIGURE2_BLENDER_LOG=str(log.with_suffix('.blender.log')))
    with log.open('a') as handle:
        handle.write('\nCOMMAND '+json.dumps(cmd)+'\nSTART '+str(time.time())+'\n');handle.flush()
        process=subprocess.run(cmd,cwd=REPO,env=env,stdout=handle,stderr=subprocess.STDOUT)
        handle.write('\nRETURN_CODE '+str(process.returncode)+'\nEND '+str(time.time())+'\n')
    if process.returncode:raise RuntimeError(f'Command failed: {log}')


def main():
    manifest=json.loads((ROOT/'manifest.json').read_text())
    status=json.loads(STATUS.read_text()) if STATUS.exists() else {}
    for config in manifest['runs']:
        name=config['run'];output=Path(config['output']);state=status.setdefault(name,{})
        if state.get('status')=='complete':continue
        state.setdefault('started_unix',time.time());state['output']=str(output)
        grid=output/'grid.json'
        existing=json.loads(grid.read_text()) if grid.exists() else []
        by_position={(t['x'],t['y']):t for t in existing}
        for checkpoint in output.glob('*/complete_tile.json'):
            tile=json.loads(checkpoint.read_text())
            assert all((checkpoint.parent/name).exists() for name in ('tile.glb','mesh.ply','tile.pt','tile_info.json'))
            by_position[(tile['x'],tile['y'])]=tile
        if by_position:
            temporary=grid.with_suffix('.tmp');temporary.write_text(json.dumps(list(by_position.values()),indent=2)+'\n');temporary.replace(grid)
        count=len(json.loads(grid.read_text())) if grid.exists() else 0
        try:
            if count<9:
                state.update(status='generating_tiles',tiles=count,resumed_unix=time.time());state.pop('error',None);save(status)
                cmd=[PY,'-u',str(ROOT/'scripts/syncity_entry.py'),'tiles',f'--instructions={config["input"]}',
                     f'--prefix={output}','--parallel=False',f'--seed={config["seed"]}',
                     '--gradio_url=http://127.0.0.1:7861']
                if grid.exists():cmd.append('--skip_existing=True')
                command(cmd,ROOT/'logs'/f'{name}_tiles.log')
            count=len(json.loads(grid.read_text()))
            if count!=9:raise RuntimeError(f'Expected 9 completed tiles, found {count}')
            state.update(status='blending',tiles=count);save(status)
            command([PY,'-u',str(ROOT/'scripts/syncity_entry.py'),'blend','--compute_rescaled','--stitch_images',
                     '--stitch_slats',f'--prefix={output}',f'--seed={config["seed"]}',
                     '--gradio_url=http://127.0.0.1:7861'],ROOT/'logs'/f'{name}_blend.log')
            if not (output/'gaussians_scene.ply').exists():raise RuntimeError('Missing final blended Gaussian scene')
            state.update(status='complete',finished_unix=time.time(),elapsed_s=time.time()-state['started_unix'])
            save(status);print(name,'complete',flush=True)
        except Exception as exc:
            state.update(status='failed',error=str(exc));save(status);raise
    (ROOT/'SYNCITY_COMPLETE').write_text(str(time.time())+'\n')


if __name__=='__main__':main()
