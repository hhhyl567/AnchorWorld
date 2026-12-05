#!/usr/bin/env python3
"""Sequentially recover, render, and archive every selected comparison asset."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
PY='/opt/conda/envs/smw/bin/python'
SOURCE=Path('/root/gpufree-data/AnchorWorld_Writing/Version3/AnchorWorld_CVPR2027_source')
COMPARE=Path('/root/gpufree-data/3DGS/Compare')
EXTERNAL=ROOT.parent/'anchorworld_cvpr2027_external/scripts'
TW=Path('/root/gpufree-data/3DGS/TRELLISWORLD')


def run(command,method,log):
    env=dict(os.environ,CUDA_HOME='/usr/local/cuda',HF_HUB_OFFLINE='1',
             HF_HOME='/root/gpufree-data/huggingface',ATTN_BACKEND='xformers',SPCONV_ALGO='native')
    if method=='trellisworld_reproduction':
        lib=next((TW/'.venv/lib').glob('python*/site-packages/nvidia/cudnn/lib'))
        env['LD_LIBRARY_PATH']=str(lib)+os.pathsep+env.get('LD_LIBRARY_PATH','')
    with log.open('a') as stream:
        stream.write('\nCOMMAND '+json.dumps(command)+'\n');stream.flush()
        subprocess.run(command,env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)


def archive(file):
    target=file.with_suffix(file.suffix+'.gz')
    if not target.exists():
        tmp=target.with_suffix('.gz.tmp');digest=hashlib.sha256()
        with file.open('rb') as src,gzip.open(tmp,'wb',compresslevel=5) as dst:
            for chunk in iter(lambda:src.read(8*1024*1024),b''):digest.update(chunk);dst.write(chunk)
        check=hashlib.sha256()
        with gzip.open(tmp,'rb') as src:
            for chunk in iter(lambda:src.read(8*1024*1024),b''):check.update(chunk)
        assert digest.digest()==check.digest()
        tmp.replace(target)
        target.with_suffix('.gz.sha256').write_text(digest.hexdigest()+'  '+file.name+' (uncompressed)\n')
    # Only newly recovered, reproducible files in this task's directory are removed.
    if ROOT/'recovered' in file.parents:file.unlink()


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--existing-only',action='store_true')
    args=parser.parse_args()
    status={}
    for case in ('grid3_case01','grid3_case10'):
        for method in ('map2world_stage1','trellisworld_reproduction','anchorworld_ob','syncity'):
            if args.existing_only and method=='syncity':continue
            name=f'{case}/{method}';log=ROOT/'logs'/f'{case}_{method}_hires.log'
            status[name]={'status':'preparing','started_unix':time.time()}
            (ROOT/'assets_status.json').write_text(json.dumps(status,indent=2)+'\n')
            folder=ROOT/'recovered'/case/method
            folder.mkdir(parents=True,exist_ok=True)
            panels=SOURCE/'figures/figure2_subfigures'/case/method
            if not (panels/'render_manifest.json').exists():
                if method=='syncity':
                    source=ROOT/'outputs'/f'syncity_{case}_seed3403'/'gaussians_scene.ply'
                    assert source.exists(),source
                else:
                    python=str(TW/'.venv/bin/python') if method=='trellisworld_reproduction' else PY
                    run([python,str(ROOT/'scripts/recover_selected.py'),method,case],method,log)
                    source=folder/('gaussians_scene.ply' if method=='anchorworld_ob' else 'scene_native.ply')
                if not source.exists() and source.with_suffix('.ply.gz').exists():
                    with gzip.open(source.with_suffix('.ply.gz'),'rb') as src,source.open('wb') as dst:
                        shutil.copyfileobj(src,dst)
                if method!='anchorworld_ob':
                    target=folder/'scene_yup.ply'
                    run([PY,str(EXTERNAL/'convert_zup_to_yup.py'),str(source),str(target),
                         '--scale','3' if method=='map2world_stage1' else '1'],None,log)
                else:target=source
                run([PY,str(ROOT/'scripts/render_selected.py'),case,method,str(target)],None,log)
                archive(target)
                if source!=target and ROOT/'recovered' in source.parents:archive(source)
            compare=COMPARE/'cases'/case/'seed3403'/method
            compare.mkdir(parents=True,exist_ok=True)
            for view in ('top','oblique'):
                target=compare/f'{view}_4096.png'
                if not target.exists():target.symlink_to(panels/f'{view}.png')
                # Preserve the existing 640-pixel previews for the original three methods.
                if method=='syncity':
                    from PIL import Image
                    im=Image.open(panels/f'{view}.png');im.resize((640,640),Image.Resampling.LANCZOS).save(compare/f'{view}.png')
            if method=='syncity':
                output=ROOT/'outputs'/f'syncity_{case}_seed3403'
                shutil.copy2(ROOT/'configs'/f'syncity_{case}_seed3403.json',compare/'input_config.json')
                shutil.copy2(ROOT/'configs'/f'syncity_{case}_seed3403_conversion.json',compare/'input_conversion.json')
                (compare/'source.json').write_text(json.dumps({'source':str(output),'hires':str(panels)},indent=2)+'\n')
            status[name].update(status='complete',finished_unix=time.time(),panels=str(panels))
            (ROOT/'assets_status.json').write_text(json.dumps(status,indent=2)+'\n')
    (ROOT/('EXISTING_ASSETS_COMPLETE' if args.existing_only else 'ASSETS_COMPLETE')).write_text(str(time.time())+'\n')


if __name__=='__main__':main()
