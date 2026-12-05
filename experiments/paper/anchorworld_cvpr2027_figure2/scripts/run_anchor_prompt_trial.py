"""One requested forest-prompt deletion; keep baseline seed and native settings."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
PY = '/opt/conda/envs/smw/bin/python'
NAME = 'aw_exp_grid3_case01_ob_seed3404_no_dark_green'
OUT = ROOT / 'outputs' / NAME
STATUS = ROOT / 'anchor_prompt_trial_status.json'


def save(stage, **kwargs):
    STATUS.write_text(json.dumps({'stage': stage, 'updated_unix': time.time(),
        'output': str(OUT), 'seed': 3404, **kwargs}, indent=2) + '\n')


def main():
    assert not OUT.exists(), 'Refuse to overwrite an existing trial'
    env = dict(os.environ, CUDA_HOME='/usr/local/cuda', HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', HF_HOME='/root/gpufree-data/huggingface',
        PYTHONUNBUFFERED='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        OMP_NUM_THREADS='8', MKL_NUM_THREADS='8')
    start = time.time()
    try:
        save('generating', started_unix=start)
        with (ROOT / 'logs' / f'{NAME}.log').open('w') as log:
            subprocess.run([PY, '-u', str(ROOT/'scripts/generate_anchor_candidate.py'),
                str(ROOT/'configs'/f'{NAME}.json'), str(OUT)],
                cwd='/root/gpufree-data/StyleMorphWorld', env=env,
                stdout=log, stderr=subprocess.STDOUT, check=True)
            save('rendering', started_unix=start)
            subprocess.run([PY, str(ROOT/'scripts/render_selected.py'), 'grid3_case01',
                'anchorworld_ob', str(OUT/'gaussians_scene.ply'),
                '--out', str(OUT/'previews_4096')], cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT, check=True)
        save('ready_for_visual_review', elapsed_s=time.time()-start,
             panels=str(OUT/'previews_4096'))
    except BaseException as exc:
        save('failed', error=str(exc), elapsed_s=time.time()-start)
        raise


if __name__ == '__main__':
    main()
