#!/usr/bin/env python3
"""Single-window probe: can a RENDERING-space posterior energy pave the band?

Chain (all differentiable):

    feats ──GS decoder──► gaussians ──rasterize(top)──► color image
                          └─ weight channel (FilamentField w) ──► band mask img

Energy = Σ_pixels m_pix · ‖color_pix − road_gray‖² (soft, no hard carve). Apply
a few normalised gradient steps to the feats and report band-pixel colour and
the change outside the band. If the band goes gray while surroundings stay,
the rendering-space path is viable for world SLAT guidance.

This starts from the final clean feats (t≈0) to isolate the render→feats
mechanics; the flow path is already proven differentiable elsewhere.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

SH_C0 = 0.28209479177387814
ROAD_GRAY = (0.46, 0.46, 0.47)


def _rms(t: torch.Tensor) -> float:
    return float(t.detach().pow(2).mean().sqrt())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--kappa", type=float, default=0.05)
    ap.add_argument("--res", type=int, default=400)
    args = ap.parse_args()

    from core import _env  # noqa: F401
    import trellis.modules.sparse as sp
    from core.trellis_text import load_trellis_text_pipeline
    from core.topo_field import FilamentField, parse_filament_map
    from scripts.render_tile_previews import make_camera

    pipe = load_trellis_text_pipeline()
    dev = pipe.device
    dec_gs = pipe.models["slat_decoder_gs"]

    d = torch.load(
        "outputs/anchorworld_5x5_reslat_baseline_seed42/cache/world_slat.pt",
        weights_only=True,
    )
    all_feats, all_coords = d["feats"].to(dev), d["coords"].to(dev)
    winm = (all_coords[:, 1] < 64) & (all_coords[:, 2] < 64)
    coords = all_coords[winm].clone().int()
    feats0 = all_feats[winm].clone()

    # Filament soft weight per point over the full window.
    classes = [{"name": "road", "color": "black", "appearance": list(ROAD_GRAY), "prompt": "x"}]
    parsed = parse_filament_map("assets/topology_maps/random_road_map_rot180.png", classes)
    field = FilamentField(parsed, extent=3.0, flip_y=True)
    wplan = coords[:, 1:3].double().cpu() / 64.0
    w = torch.as_tensor(field.at_points(wplan.numpy())[:, 0], device=dev)
    print(f"[probe] window points n={coords.shape[0]} "
          f"on-band w>.001={int((w>.001).sum())} w>.9={int((w>.9).sum())}")

    # Decode once to learn the gaussian world frame, then frame a top camera.
    with torch.no_grad():
        g0 = dec_gs(sp.SparseTensor(feats=feats0, coords=coords))[0]
        xyz0 = g0.get_xyz
        print(f"[probe] decoded gaussians N={xyz0.shape[0]}")
    lo = xyz0.min(0).values
    hi = xyz0.max(0).values
    ctr = 0.5 * (lo + hi)
    # Native ground plane is (x,y); vertical is z. Look straight down along z.
    planar_ext = float((hi[:2] - lo[:2]).max())
    # This rasterizer fork faults from the +z (above) view on this slab; view
    # from -z (below) — SH0 is view-independent and the ground opaque, so the
    # image is identical for the energy's purpose.
    eye = torch.stack([ctr[0], ctr[1], ctr[2] - planar_ext * 1.6]).cpu().numpy()
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    cam = make_camera(eye, ctr.cpu().numpy(), up, args.res, args.res, fov_y_deg=35.0)

    from diff_gaussian_rasterization import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )

    def rasterizer():
        tanfovx = math.tan(cam["fov_x_rad"] * 0.5)
        tanfovy = math.tan(cam["fov_y_rad"] * 0.5)
        settings = GaussianRasterizationSettings(
            image_height=args.res, image_width=args.res,
            tanfovx=tanfovx, tanfovy=tanfovy, kernel_size=0.1,
            subpixel_offset=torch.zeros((args.res, args.res, 2), device=dev),
            bg=torch.ones(3, device=dev), scale_modifier=1.0,
            viewmatrix=cam["world_view_transform"],
            projmatrix=cam["full_proj_transform"], sh_degree=0,
            campos=cam["camera_center"], prefiltered=False, debug=False,
        )
        return GaussianRasterizer(raster_settings=settings)

    def decode_attrs(fc: torch.Tensor):
        st = sp.SparseTensor(feats=fc, coords=coords)
        g = dec_gs(st)[0]
        N = g.get_xyz.shape[0]
        rgb = torch.clamp(g.get_features * SH_C0 + 0.5, 0.0, 1.0)
        return g, N, rgb

    # Band weight image computed ONCE (geometry changes negligibly; detached).
    with torch.no_grad():
        gd, N0, _ = decode_attrs(feats0)
        xyz_a = gd.get_xyz
        sca_a = gd.get_scaling
        rot_a = gd.get_rotation
        opa_a = gd.get_opacity.unsqueeze(-1)
        for nm, t in [("xyz", xyz_a), ("sca", sca_a), ("rot", rot_a), ("opa", opa_a)]:
            print(f"[probe] {nm}: finite={bool(torch.isfinite(t).all())} "
                  f"min={float(t.nan_to_num().min()):.4g} max={float(t.nan_to_num().max()):.4g}")
        wc = w[:, None].repeat(1, 3)
        wimg, _ = rasterizer()(
            means3D=xyz_a, means2D=torch.zeros(N0, 3, device=dev),
            shs=None, colors_precomp=wc, opacities=opa_a,
            scales=sca_a, rotations=rot_a, cov3D_precomp=None,
        )
        wimg = wimg[0]
    print(f"[probe] band image pixels >.5={int((wimg>.5).sum())}")

    feats = feats0.clone().requires_grad_(True)

    def render_color(fc: torch.Tensor):
        g, N, rgb = decode_attrs(fc)
        color, _ = rasterizer()(
            means3D=g.get_xyz, means2D=torch.zeros(N, 3, device=dev),
            shs=None, colors_precomp=rgb, opacities=g.get_opacity.unsqueeze(-1),
            scales=g.get_scaling, rotations=g.get_rotation, cov3D_precomp=None,
        )
        return color  # [3,H,W]

    target = torch.tensor(ROAD_GRAY, device=dev)[:, None, None]
    for s in range(args.steps):
        color = render_color(feats)
        mimg = (wimg > 0.5).float()
        if int(mimg.sum()) == 0:
            print("[probe] empty band mask"); break
        resid = (color - target).pow(2).mean(0)  # [H,W]
        E = (wimg * resid).sum() / wimg.sum().clamp_min(1e-8)
        g = torch.autograd.grad(E, feats)[0]
        gw = w[:, None].clamp(0.0, 1.0)  # localise grad to band points
        g = g * (gw > 0.001).float()
        gr = g.pow(2).mean().sqrt().clamp_min(1e-9)
        with torch.no_grad():
            feats.add_(-args.kappa * g / gr)
        if s % 2 == 0 or s == args.steps - 1:
            with torch.no_grad():
                band = mimg.bool()
                bc = color.permute(1, 2, 0)[band].mean(0)
                outside = ~wimg[None].bool().repeat(3, 1, 1)
                oc = color[outside].mean()
            print(f"step {s:2d} E={float(E):.4f} band RGB={(bc*255).cpu().numpy().round(1)} "
                  f"band n px={int(band.sum())} outside bright={float(oc):.3f} g_rms={_rms(g):.2e}")

    outdir = Path("outputs/probe_render_energy"); outdir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        color = render_color(feats)
        img = (color.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    from PIL import Image
    Image.fromarray(img).save(outdir / "guided.png")
    print(f"[probe] saved {outdir/'guided.png'}")


if __name__ == "__main__":
    main()
