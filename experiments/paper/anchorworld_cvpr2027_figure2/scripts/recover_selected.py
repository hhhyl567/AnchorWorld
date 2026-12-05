#!/usr/bin/env python3
"""Decode retained latents into this experiment only; never resample a world."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
EXPERIMENTS=ROOT.parent
EXTERNAL=EXPERIMENTS/'anchorworld_cvpr2027_external'
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('ATTN_BACKEND','xformers')
os.environ.setdefault('SPCONV_ALGO','native')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=['map2world_stage1','trellisworld_reproduction','anchorworld_ob'])
    p.add_argument('case',choices=['grid3_case01','grid3_case10'])
    a=p.parse_args()
    out=ROOT/'recovered'/a.case/a.method
    out.mkdir(parents=True,exist_ok=True)
    if (out/'recovery.json').exists():
        return
    start=time.time()
    if a.method=='anchorworld_ob':
        source=EXPERIMENTS/'anchorworld_cvpr2027_grid3/outputs/main'/f'aw_exp_{a.case}_ob_seed3403'
        sys.path.insert(0,'/root/gpufree-data/StyleMorphWorld')
        from core import _env
        from core.anchorworld.decode_logit_blend import decode_slat_windows_logit_blend
        from core.anchorworld.window_morph import build_window_plan
        from trellis import models
        from trellis.modules.sparse import SparseTensor
        from types import SimpleNamespace
        import torch
        config=json.loads((source/'config.json').read_text())
        aw=config['anchorworld'];m=config['morphing']
        bundle=torch.load(source/'cache/world_slat.pt',map_location='cpu',weights_only=True)
        coords=torch.load(source/'cache/world_coords.pt',map_location='cpu',weights_only=True).cuda()
        slat=SparseTensor(feats=bundle['feats'].cuda(),coords=bundle['coords'].cuda())
        assert torch.equal(coords,slat.coords)
        world,windows=build_window_plan(config['grid']['w'],config['grid']['h'],
                    window_size=aw['window_size'],overlap_ratio=aw['overlap_ratio'])
        decoder=models.from_pretrained('/root/gpufree-data/models/TRELLIS-image-large/ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16').eval().cuda()
        with torch.inference_mode():
            decode_slat_windows_logit_blend(SimpleNamespace(models={'slat_decoder_gs':decoder}),
                slat,coords,windows,str(out),tile_span=aw['tile_span'],overlap_ratio=aw['overlap_ratio'],
                flip_y=aw['flip_y'],world_voxel=world,sigma_vox=m['logit_blend_sigma'],
                emit_mode=m['logit_blend_emit'],kernel_sigma_local=m['overlap_kernel_sigma'],
                opacity_mode=m['overlap_opacity_mode'],ground_align=m['ground_align'],
                drop_underside=m['drop_underside'])
        original=json.loads((source/'gaussians_scene_meta.json').read_text())
        recovered=json.loads((out/'gaussians_scene_meta.json').read_text())
        for key in ('num_gaussians','num_voxels','num_gaussians_raw','stride','opacity_mode'):
            assert original[key]==recovered[key],(key,original[key],recovered[key])
        latents=[source/'cache/world_slat.pt',source/'cache/world_coords.pt']
        ply=out/'gaussians_scene.ply'
    else:
        source=EXTERNAL/'outputs'/f'ext_{a.method}_{a.case}_seed3403'
        sys.path.insert(0,str(EXTERNAL/'scripts'))
        if a.method=='map2world_stage1':
            from recover_map2world import decode,models
            config=json.loads((EXTERNAL/'experiments/map2world_runtime_pipeline.json').read_text())
            decoder=models.from_pretrained(config['args']['models']['slat_decoder_gs']).cuda().eval()
            latents=list(source.glob('logs/*/stage1_ss_slat.pt'))
            for file in latents:
                target=out/file.relative_to(source);target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():target.symlink_to(file)
            decode(decoder,out)
        else:
            from recover_trellisworld import decode,TrellisBackend
            latents=[source/'slat.pt']
            if not (out/'slat.pt').exists():(out/'slat.pt').symlink_to(latents[0])
            backend=TrellisBackend();decode(backend,backend.activate('gs_decoder'),out)
        ply=out/'scene_native.ply'
    import hashlib
    def sha(file):
        h=hashlib.sha256()
        with file.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
        return h.hexdigest()
    metadata={'source':str(source),'method':a.method,'case':a.case,'seed':3403,
              'operation':'decode existing latents; no stochastic generation',
              'latents':{str(f):sha(f) for f in latents},'ply':str(ply),
              'ply_sha256':sha(ply),'elapsed_s':time.time()-start}
    if a.method!='anchorworld_ob':
        reference=json.loads((source/'scene_yup.json').read_text())['source_sha256']
        assert metadata['ply_sha256']==reference,'Recovered scene differs from recorded original'
        metadata['original_native_sha256_match']=True
    (out/'recovery.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata),flush=True)


if __name__=='__main__':main()
