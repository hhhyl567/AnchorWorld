import gzip, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path[:0] = ["/root/gpufree-data/StyleMorphWorld", "/root/gpufree-data/StyleMorphWorld/scripts"]
import render_tile_previews as renderer
import torch

root = Path("/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_paper_hires/outputs")
runs = sorted(p for p in root.iterdir() if p.is_dir() and "grid3_case" in p.name)
res = 4096
raw = Path("/tmp/grid3_scene.ply")
for run in runs:
    out = run / "previews_hires" / f"gaussians_scene_top_{res}.png"
    if out.is_file() and out.stat().st_size > 1_000_000:
        print("skip", run.name, flush=True)
        continue
    ply = run / "gaussians_scene.ply.gz"
    cam_path = run / "previews_hires" / "camera.json"
    if not ply.is_file() or not cam_path.is_file():
        print("missing asset", run.name, flush=True)
        continue
    print("start", run.name, flush=True)
    with gzip.open(ply, "rb") as src, raw.open("wb") as dst:
        while True:
            block = src.read(8 << 20)
            if not block:
                break
            dst.write(block)
    gs = renderer.load_ply_gs(str(raw))
    cam = json.loads(cam_path.read_text())
    bounds = (np.array(cam["shared_bbox_min"]), np.array(cam["shared_bbox_max"]))
    cameras = renderer.make_views(bounds[0], bounds[1], res, res, ["top"], world_y_up=True)
    image = Image.fromarray(renderer.render_gs(gs, cameras["top"], kernel_size=0.1))
    image.save(out, dpi=(600, 600))
    print("WROTE", run.name, image.size, out.stat().st_size, flush=True)
    del gs
    torch.cuda.empty_cache()
raw.unlink(missing_ok=True)
print("ALL_DONE", flush=True)
