from pathlib import Path
import sys,json,shutil,hashlib,subprocess
import numpy as np
import torch
from PIL import Image
root=Path('/root/gpufree-data/StyleMorphWorld');sys.path.insert(0,str(root))
from scripts.render_tile_previews import load_ply_gs,make_views,render_gs
out=root/'outputs/teaser_20261116';out.mkdir(exist_ok=True)
records=[]
for kind in ['river','road','wall']:
    src=root/f'outputs/demo48_{kind}_serpentine_seed42'
    dest=out/kind;dest.mkdir(exist_ok=True)
    for name in ['config.json','gaussians_scene_meta.json','harmonize_report.json']:
        shutil.copy2(src/name,dest/name)
    ply=src/'gaussians_scene_harm.ply'
    gs=load_ply_gs(str(ply));xyz=gs['xyz'].cpu().numpy()
    cams=make_views((xyz.min(0)+xyz.max(0))/2-(xyz.max(0)-xyz.min(0))*0.7,(xyz.min(0)+xyz.max(0))/2+(xyz.max(0)-xyz.min(0))*0.7,2200,2200,['oblique','oblique2','high','top'],world_y_up=True)
    for name,cam in cams.items():
        Image.fromarray(render_gs(gs,cam)).save(dest/f'{name}.png')
    records.append(dict(case=kind,source=str(ply),size=ply.stat().st_size,seed=42,cameras={n:{k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in c.items()} for n,c in cams.items()},postprocessing='ring repair, solidification, Poisson appearance harmonization; existing outputs'))
    del gs;torch.cuda.empty_cache()
    print(kind,flush=True)
shutil.copy2(root/'assets/topology_maps/serpentine_cross_v1.png',out/'guide.png')
(out/'manifest.json').write_text(json.dumps(records,indent=2))
(out/'code_commit.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True))
(out/'working_changes.patch').write_bytes(subprocess.check_output(['git','diff'],cwd=root))
shutil.copy2(__file__,out/'render_real.py')
