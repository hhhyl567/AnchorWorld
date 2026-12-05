import gzip, json, sys
from pathlib import Path
from PIL import Image
import numpy as np
sys.path[:0] = ["/root/gpufree-data/StyleMorphWorld", "/root/gpufree-data/StyleMorphWorld/scripts"]
import render_tile_previews as renderer
import torch

run = Path(sys.argv[1])
res = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
cam = json.loads((run / "previews_hires/camera.json").read_text())
raw = Path("/tmp/one_scene.ply")
print("decompress", flush=True)
with gzip.open(run / "gaussians_scene.ply.gz", "rb") as src, raw.open("wb") as dst:
    while True:
        block = src.read(8 << 20)
        if not block:
            break
        dst.write(block)
print("load", flush=True)
gs = renderer.load_ply_gs(str(raw))
bounds = (np.array(cam["shared_bbox_min"]), np.array(cam["shared_bbox_max"]))
cameras = renderer.make_views(bounds[0], bounds[1], res, res, ["top"], world_y_up=True)
print("render", flush=True)
image = Image.fromarray(renderer.render_gs(gs, cameras["top"], kernel_size=0.1))
out = run / "previews_hires" / f"gaussians_scene_top_{res}.png"
image.save(out, dpi=(600, 600))
print("WROTE", image.size, out, out.stat().st_size, flush=True)
del gs
torch.cuda.empty_cache()
raw.unlink()
