"""Render and summarize the paired radial-calibration experiment."""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scripts.make_bary4_detail_montage import render_run, font

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/bary4_experiment/norm_restore'
RUNS = [
 ('aw_bary4_blend_noschedule_seed2025', 'Velocity blend'),
 ('aw_bary4_ot_l0_seed2025', 'OT original'),
 ('aw_bary4_ot_norm_seed2025', 'OT norm restored'),
 ('aw_bary4_token_linear_seed2025', 'Linear original'),
 ('aw_bary4_linear_norm_seed2025', 'Linear norm restored'),
]

def main():
    global RUNS
    suffix = ''
    if '--local' in sys.argv:
        suffix = '_local'
        RUNS = [RUNS[0], RUNS[2],
                ('aw_bary4_ot_norm_local_v2_seed2025', 'OT norm + local'),
                RUNS[4], ('aw_bary4_linear_norm_local_v2_seed2025', 'Linear norm + local')]
    metrics = {}
    for run, label in RUNS:
        root = ROOT/'outputs'/run
        if not (root/'previews_detail/city_top.png').exists():
            render_run(root)
        metrics[run] = {}
        for roi in ('city','city_desert','desert'):
            a=np.asarray(Image.open(root/f'previews_detail/{roi}_top.png').convert('RGB'),dtype=float)/255
            metrics[run][roi]={'mean_g_minus_r_all_pixels':float((a[:,:,1]-a[:,:,0]).mean())}
    (OUT/('roi_metrics'+suffix+'.json')).write_text(json.dumps(metrics,indent=2))
    for name, images in [
        ('comparison_full', [('previews/gaussians_scene_top.png','Top'),('previews/gaussians_scene_oblique.png','Oblique')]),
        ('comparison_details', [(f'previews_detail/{r}_top.png',r) for r in ('city','city_desert','desert')])]:
        cell=360
        canvas=Image.new('RGB',(cell*len(RUNS),40+(cell+30)*len(images)),'white')
        draw=ImageDraw.Draw(canvas)
        for col,(run,label) in enumerate(RUNS):
            draw.text((col*cell+8,8),label,font=font(17),fill='black')
            for row,(path,caption) in enumerate(images):
                im=Image.open(ROOT/'outputs'/run/path).convert('RGB');im.thumbnail((cell,cell))
                y=40+row*(cell+30)
                draw.text((col*cell+8,y),caption,font=font(16),fill='black')
                canvas.paste(im,(col*cell+(cell-im.width)//2,y+30))
        canvas.save(OUT/(name+suffix+'.jpg'),quality=90)
    print(json.dumps(metrics,indent=2))

if __name__=='__main__': main()
