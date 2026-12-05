#!/usr/bin/env python3
"""Native 4096-pixel views with the same camera orientation and bbox-fit rule."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('/root/gpufree-data/AnchorWorld_Writing/Version3/AnchorWorld_CVPR2027_source')
sys.path.insert(0,'/root/gpufree-data/StyleMorphWorld')
from scripts.render_tile_previews import load_ply_gs,make_views,render_gs
import torch
from PIL import Image


def main():
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('method');p.add_argument('ply',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args();out=a.out or SOURCE/'figures/figure2_subfigures'/a.case/a.method
    out.mkdir(parents=True,exist_ok=True)
    if (out/'render_manifest.json').exists():return
    gs=load_ply_gs(str(a.ply))
    lower=gs['xyz'].amin(0).cpu().numpy();upper=gs['xyz'].amax(0).cpu().numpy()
    cameras=make_views(lower,upper,4096,4096,['top','oblique'],world_y_up=True)
    record={'ply':str(a.ply),'num_gaussians':len(gs['xyz']),'bbox_min':lower.tolist(),
            'bbox_max':upper.tolist(),'resolution':[4096,4096],'kernel_size':0.1,
            'framing':'per-world bbox; same orientation and FOV, not a shared physical scale',
            'camera_convention':'Y-up; top image up = world -Z = original grid +Y',
            'views':{}}
    with torch.inference_mode():
        for name,cam in cameras.items():
            image=render_gs(gs,cam,kernel_size=.1)
            file=out/f'{name}.png';Image.fromarray(image).save(file,dpi=(600,600))
            record['views'][name]={'file':str(file),'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
                'camera':{k:v.tolist() if isinstance(v,torch.Tensor) else v for k,v in cam.items()}}
            print('Rendered',file,flush=True)
    (out/'render_manifest.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
