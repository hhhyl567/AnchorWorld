#!/usr/bin/env python3
"""One-line JSON metrics for an AnchorWorld run (12h plan §0).

Reports: ss_n, mid_n, corner thickness, white holes, seam ratios.
Optional --clip: per-board top-crop CLIP similarity to mix of anchor prompts.

Usage:
  python scripts/eval_world.py --run outputs/<run>
  python scripts/eval_world.py --run outputs/a --run outputs/b --jsonl outputs/eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _load_coords(run: Path) -> np.ndarray:
    c = torch.load(run / "cache" / "world_coords.pt", map_location="cpu", weights_only=True)
    return c[:, 1:].numpy().astype(np.float64)


def _thick_frac(xyz: np.ndarray, ax: int = 2, thresh: float = 24.0) -> dict:
    """Fraction of planar columns whose span along ``ax`` exceeds ``thresh``."""
    if xyz.size == 0:
        return {"thick_frac": float("nan"), "median_span": float("nan"), "ncols": 0, "n": 0}
    others = [i for i in range(3) if i != ax]
    key = xyz[:, others[0]].astype(np.int64) * 100_000 + xyz[:, others[1]].astype(np.int64)
    order = np.argsort(key)
    ks, vs = key[order], xyz[order, ax]
    uniq, st = np.unique(ks, return_index=True)
    spans = np.empty(len(uniq), dtype=np.float64)
    for j, s in enumerate(st):
        e = st[j + 1] if j + 1 < len(st) else len(ks)
        u = np.unique(vs[s:e])
        spans[j] = float(u.max() - u.min() + 1)
    return {
        "thick_frac": float((spans > thresh).mean()),
        "median_span": float(np.median(spans)),
        "ncols": int(len(spans)),
        "n": int(len(xyz)),
    }


def _corner_boxes(world=(192, 192, 64), size: int = 64) -> dict[str, tuple]:
    sx, sy, _ = world
    return {
        "c00": (0, size, 0, size),
        "c_x": (sx - size, sx, 0, size),
        "c_y": (0, size, sy - size, sy),
        "c11": (sx - size, sx, sy - size, sy),
    }


def _mid_mask(xyz: np.ndarray, lo: int = 64, hi: int = 128) -> np.ndarray:
    return (xyz[:, 0] >= lo) & (xyz[:, 0] < hi) & (xyz[:, 1] >= lo) & (xyz[:, 1] < hi)


def _mask_board_counts(mask: np.ndarray, grid: int = 5) -> list[list[int]]:
    """White-pixel counts per board. Index ``[iy][ix]``; iy=0 is low planar y.

    Top-view images put high iy on row 0, so image row ``grid-1-iy`` maps to iy.
    """
    h, w = mask.shape[:2]
    bh, bw = max(h // grid, 1), max(w // grid, 1)
    counts = [[0 for _ in range(grid)] for _ in range(grid)]
    for iy in range(grid):
        r0 = (grid - 1 - iy) * bh
        r1 = h if iy == 0 else r0 + bh
        for ix in range(grid):
            c0 = ix * bw
            c1 = w if ix == grid - 1 else c0 + bw
            counts[iy][ix] = int(mask[r0:r1, c0:c1].sum())
    return counts


def _side_dark(png: Path) -> dict:
    """Near-black pixels in the lower part of the side-view content band."""
    im = np.asarray(Image.open(png).convert("RGB"), dtype=np.float64) / 255.0
    lum = im.mean(axis=-1)
    rows = np.where((lum < 0.97).any(axis=1))[0]
    if rows.size < 4:
        return {"side_dark_px": 0, "side_content_h": int(rows.size)}
    r0, r1 = int(rows.min()), int(rows.max())
    cut = int(r0 + 0.55 * (r1 - r0))
    dark = int((lum[cut : r1 + 1] < 0.12).sum())
    return {"side_dark_px": dark, "side_content_h": r1 - r0 + 1}


def _mush(png: Path, grid: int = 15) -> dict:
    """Large gray low-texture patches. Warm sand (chroma above 0.08) is not counted."""
    from scipy import ndimage

    im = np.asarray(Image.open(png).convert("RGB"), dtype=np.float64) / 255.0
    lum = im.mean(axis=-1)
    chroma = im.max(axis=-1) - im.min(axis=-1)
    painted = lum < 0.92
    k = 11
    pad = k // 2
    area = float(k * k)
    lum_i = np.pad(lum, pad, mode="edge")
    sq_i = np.pad(lum * lum, pad, mode="edge")
    ci = np.pad(np.cumsum(np.cumsum(lum_i, 0), 1), ((1, 0), (1, 0)))
    si = np.pad(np.cumsum(np.cumsum(sq_i, 0), 1), ((1, 0), (1, 0)))
    h, w = lum.shape
    mean = (ci[k : k + h, k : k + w] - ci[:h, k : k + w] - ci[k : k + h, :w] + ci[:h, :w]) / area
    mean2 = (si[k : k + h, k : k + w] - si[:h, k : k + w] - si[k : k + h, :w] + si[:h, :w]) / area
    std = np.sqrt(np.clip(mean2 - mean * mean, 0, None))
    flat = painted & (std < 0.035) & (chroma < 0.08) & (lum > 0.35) & (lum < 0.82)
    lab, n = ndimage.label(flat)
    if n == 0:
        return {"mush_px": 0, "mush_max_blob": 0, "mush_n_blobs": 0}
    sizes = np.bincount(lab.ravel())[1:]
    big = sizes[sizes >= 400]
    return {
        "mush_px": int(big.sum()) if big.size else 0,
        "mush_max_blob": int(sizes.max()),
        "mush_n_blobs": int((sizes >= 400).sum()),
    }


def _white_holes(run: Path, png: Path, thresh: float = 0.92, grid: int = 5) -> dict:
    from scripts.diag_white_holes import _raster_ss, _white_mask
    from numpy.lib.stride_tricks import sliding_window_view

    xyz = _load_coords(run)
    res = Image.open(png).size[0]
    ss = _raster_ss(xyz, res=res)
    white = _white_mask(png, thresh=thresh)
    painted = (~white).astype(np.uint8)
    if painted.shape[0] >= 9 and painted.shape[1] >= 9:
        pad = np.pad(painted, 4)
        dil = sliding_window_view(pad, (9, 9)).max(axis=(-2, -1))
        pad2 = np.pad(dil.astype(np.uint8), 6)
        interior = sliding_window_view(pad2, (13, 13)).min(axis=(-2, -1)).astype(bool)
    else:
        interior = painted.astype(bool)
    white_in = white & interior
    n = max(int(white_in.sum()), 1)
    with_ss = white_in & (ss > 0.5)
    no_ss = white_in & (ss <= 0.5)
    boards = _mask_board_counts(white_in, grid=grid)
    flat = [c for row in boards for c in row]
    return {
        "white_interior": int(white_in.sum()),
        "hole_with_ss": int(with_ss.sum()),
        "hole_no_ss": int(no_ss.sum()),
        "hole_with_ss_frac": float(with_ss.sum() / n),
        "board_white": boards,
        "board_white_max": int(max(flat) if flat else 0),
        "board_white_median": float(np.median(flat) if flat else 0),
    }


def _opacity_vs_content_holes(run: Path, png: Path, thresh: float = 0.92) -> dict:
    """Classify interior white pixels by local Gaussian opacity (§3 of 12h plan)."""
    from plyfile import PlyData
    from scripts.diag_white_holes import _white_mask
    from numpy.lib.stride_tricks import sliding_window_view

    ply = run / "gaussians_scene.ply"
    if not ply.exists():
        return {}
    v = PlyData.read(str(ply))["vertex"].data
    x = np.asarray(v["x"], dtype=np.float64)
    z = np.asarray(v["z"], dtype=np.float64)
    op = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], dtype=np.float64)))

    im = np.asarray(Image.open(png).convert("RGB"), dtype=np.float64) / 255.0
    h, w = im.shape[:2]
    white = _white_mask(png, thresh=thresh)
    painted = (~white).astype(np.uint8)
    if painted.shape[0] >= 9:
        pad = np.pad(painted, 4)
        dil = sliding_window_view(pad, (9, 9)).max(axis=(-2, -1))
        pad2 = np.pad(dil.astype(np.uint8), 6)
        interior = sliding_window_view(pad2, (13, 13)).min(axis=(-2, -1)).astype(bool)
    else:
        interior = painted.astype(bool)
    white_in = white & interior
    if not white_in.any():
        return {"opacity_class": 0, "content_class": 0, "empty_class": 0}

    # Map PLY (x,z) → image: top camera, up=(0,0,-1) → row 0 = high world-y = low PLY z
    # Approximate world extent for 5×5 half-overlap: x∈[-0.5, 2.5], z∈[-2.5, 0.5]
    xmin, xmax = -0.5, 2.5
    zmin, zmax = -2.5, 0.5
    cols = np.clip(((x - xmin) / (xmax - xmin) * (w - 1)).astype(np.int32), 0, w - 1)
    # image row increases as PLY z increases (bottom of image = high PLY z ≈ low iy)
    rows = np.clip(((z - zmin) / (zmax - zmin) * (h - 1)).astype(np.int32), 0, h - 1)

    max_op = np.zeros((h, w), dtype=np.float64)
    np.maximum.at(max_op, (rows, cols), op)

    wy, wx = np.where(white_in)
    mop = max_op[wy, wx]
    opacity_c = int((mop < 0.3).sum())
    content_c = int(((mop >= 0.3) & (mop > 0)).sum())
    empty_c = int((mop <= 0).sum())
    # mop<=0 means no gaussian landed in that pixel → empty; mop<0.3 with some → opacity
    opacity_c = int(((mop > 0) & (mop < 0.3)).sum())
    content_c = int((mop >= 0.3).sum())
    empty_c = int((mop <= 0).sum())
    return {
        "opacity_class": opacity_c,
        "content_class": content_c,
        "empty_class": empty_c,
        "n_white_classified": int(len(mop)),
    }


def _clip_board_scores(run: Path, png: Path, grid: int = 5) -> dict | None:
    """Mean CLIP cosine of each exclusive board crop vs weighted mix of prompts."""
    cfg_path = run / "config.json"
    if not cfg_path.exists():
        return None
    cfg = json.loads(cfg_path.read_text())
    anchors = cfg.get("anchors") or []
    if not anchors:
        return None
    try:
        from transformers import CLIPModel, CLIPProcessor
        from core.trellis_text import CLIP_LOCAL_DIR
    except Exception:
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(CLIP_LOCAL_DIR).to(device).eval()
    proc = CLIPProcessor.from_pretrained(CLIP_LOCAL_DIR)
    prompts = [a["prompt"] for a in anchors]
    with torch.no_grad():
        tin = proc(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device)
        tfeat = model.get_text_features(**tin)
        tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True)

    im = Image.open(png).convert("RGB")
    W, H = im.size
    bw, bh = W // grid, H // grid
    # top PNG: row 0 = high iy → board (ix, iy) at image row (grid-1-iy)
    scores = []
    positions = [tuple(a["position"]) for a in anchors]
    for iy in range(grid):
        for ix in range(grid):
            # soft weights by planar distance to anchors (grid units)
            d2 = np.array([(ix - ax) ** 2 + (iy - ay) ** 2 for ax, ay in positions], dtype=np.float64)
            g = np.exp(-d2 / (2.0 * (1.5 ** 2)))
            w = g / g.sum()
            target = (w[:, None] * tfeat.cpu().numpy()).sum(axis=0)
            target = target / (np.linalg.norm(target) + 1e-8)
            # image crop: row for iy
            r0 = (grid - 1 - iy) * bh
            c0 = ix * bw
            crop = im.crop((c0, r0, c0 + bw, r0 + bh))
            with torch.no_grad():
                iin = proc(images=crop, return_tensors="pt").to(device)
                ifeat = model.get_image_features(**iin)
                ifeat = ifeat / ifeat.norm(dim=-1, keepdim=True)
                sim = float((ifeat.cpu().numpy().reshape(-1) * target).sum())
            scores.append(sim)
    return {
        "clip_mean": float(np.mean(scores)),
        "clip_min": float(np.min(scores)),
        "clip_center": float(scores[grid // 2 * grid + grid // 2]),
        "n_boards": len(scores),
    }


def _corner_washout(png: Path, corner: str = "c11", *, lum_hi: float = 0.88, chroma_lo: float = 0.06) -> dict:
    """Snow-corner washout: high-luminance / low-chroma fraction (not white-holes).

    Snow that is a blank white field scores high; textured grey snow with rocks
    scores lower. Use on the snow-dominated corner (default c11 for diagonal).
    """
    boxes_frac = {
        "c00": (0.0, 0.33, 0.67, 1.0),   # top-left of image ≈ high iy
        "c_x": (0.67, 1.0, 0.67, 1.0),
        "c_y": (0.0, 0.33, 0.0, 0.33),
        "c11": (0.67, 1.0, 0.0, 0.33),   # bottom-right image ≈ (xmax, ymax) if flip_y
    }
    # Top PNG with flip_y: row0 = high iy. Anchor (4,4) snow sits bottom-right in
    # voxel but top-right or bottom-right in image depending on flip. Prefer
    # luminance stats over absolute corner naming — compute all four.
    im = np.asarray(Image.open(png).convert("RGB"), dtype=np.float64) / 255.0
    h, w = im.shape[:2]
    out = {}
    for name, (x0f, x1f, y0f, y1f) in boxes_frac.items():
        x0, x1 = int(x0f * w), int(x1f * w)
        y0, y1 = int(y0f * h), int(y1f * h)
        crop = im[y0:y1, x0:x1]
        if crop.size == 0:
            out[name] = {"wash_frac": float("nan"), "chroma_mean": float("nan")}
            continue
        lum = crop.mean(axis=-1)
        chroma = crop.max(axis=-1) - crop.min(axis=-1)
        wash = (lum >= lum_hi) & (chroma <= chroma_lo)
        out[name] = {
            "wash_frac": float(wash.mean()),
            "chroma_mean": float(chroma.mean()),
            "lum_mean": float(lum.mean()),
            "lum_std": float(lum.std()),
            # High = blank washed field; textured snow has chroma+lum_std.
            "blank_score": float(wash.mean() / (chroma.mean() + 0.02)),
        }
    out["wash_max"] = float(
        max(v["wash_frac"] for v in out.values() if isinstance(v, dict) and "wash_frac" in v)
    )
    out["blank_max"] = float(
        max(v["blank_score"] for v in out.values() if isinstance(v, dict) and "blank_score" in v)
    )
    out["pick"] = corner
    out["pick_wash"] = out.get(corner, {}).get("wash_frac", float("nan"))
    out["pick_blank"] = out.get(corner, {}).get("blank_score", float("nan"))
    out["pick_chroma"] = out.get(corner, {}).get("chroma_mean", float("nan"))
    out["pick_lum_std"] = out.get(corner, {}).get("lum_std", float("nan"))
    return out


def eval_run(run: Path, *, do_clip: bool = False, thick_thresh: float = 24.0) -> dict:
    run = Path(run)
    if not run.is_absolute():
        run = _ROOT / run
    out: dict = {"run": run.name, "path": str(run)}

    coords = _load_coords(run)
    out["ss_n"] = int(len(coords))
    mid = coords[_mid_mask(coords)]
    out["mid_n"] = int(len(mid))
    out["thick_all"] = _thick_frac(coords, ax=2, thresh=thick_thresh)

    boxes = _corner_boxes()
    corners = {}
    for name, (x0, x1, y0, y1) in boxes.items():
        m = (coords[:, 0] >= x0) & (coords[:, 0] < x1) & (coords[:, 1] >= y0) & (coords[:, 1] < y1)
        corners[name] = _thick_frac(coords[m], ax=2, thresh=thick_thresh)
    out["corners"] = corners
    out["corner_thick_max"] = float(max(c["thick_frac"] for c in corners.values() if c["n"] > 0))

    side = run / "previews" / "gaussians_scene_side.png"
    if side.exists():
        out["side"] = _side_dark(side)
    png = run / "previews" / "gaussians_scene_top.png"
    if png.exists():
        out["holes"] = _white_holes(run, png)
        out["hole_class"] = _opacity_vs_content_holes(run, png)
        out["washout"] = _corner_washout(png)
        out["mush"] = _mush(png)
        try:
            from scripts.diag_logit_emit_equal import render_seam_ratio

            out["seam_render"] = render_seam_ratio(png)
        except Exception as e:
            out["seam_render_error"] = str(e)
    else:
        out["holes"] = None
        out["washout"] = None

    ply = run / "gaussians_scene.ply"
    if ply.exists():
        try:
            from scripts.seam_score import score_ply

            out["seam_ply"] = score_ply(ply)
        except Exception as e:
            out["seam_ply_error"] = str(e)

    if do_clip and png.exists():
        try:
            out["clip"] = _clip_board_scores(run, png)
        except Exception as e:
            out["clip_error"] = str(e)

    cfg_path = run / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text())
            if cfg.get("filaments"):
                from scripts.topo_continuity import continuity_for_run

                out["continuity"] = continuity_for_run(run)
        except Exception as e:
            out["continuity_error"] = str(e)

    return out


def _print_summary(r: dict) -> None:
    holes = r.get("holes") or {}
    seam = r.get("seam_render") or {}
    hc = r.get("hole_class") or {}
    clip = r.get("clip") or {}
    wash = r.get("washout") or {}
    print(
        f"{r['run']}: ss_n={r['ss_n']} mid_n={r['mid_n']} "
        f"corner_thick_max={r['corner_thick_max']:.3f} "
        f"white={holes.get('white_interior', '—')} "
        f"(op={hc.get('opacity_class', '—')} cont={hc.get('content_class', '—')}) "
        f"wash_max={wash.get('wash_max', float('nan')):.3f} "
        f"blank={wash.get('blank_max', float('nan')):.2f} "
        f"side_dark={(r.get('side') or {}).get('side_dark_px', '—')} "
        f"mush={(r.get('mush') or {}).get('mush_px', '—')} "
        f"row_seam={seam.get('row_seam_ratio', float('nan')):.3f} "
        f"clip={clip.get('clip_mean', float('nan')):.3f}"
    )
    boards = holes.get("board_white")
    if boards:
        # Print high iy first so the text block matches the top-view image.
        lines = ["  " + " ".join(f"{c:5d}" for c in row) for row in reversed(boards)]
        print("  board_white (top→bottom = high iy→low iy):")
        print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--clip", action="store_true")
    ap.add_argument("--thick_thresh", type=float, default=24.0)
    args = ap.parse_args()

    rows = []
    for raw in args.run:
        r = eval_run(raw, do_clip=args.clip, thick_thresh=args.thick_thresh)
        rows.append(r)
        _print_summary(r)
        # compact JSON one-liner for piping
        compact = {
            "run": r["run"],
            "ss_n": r["ss_n"],
            "mid_n": r["mid_n"],
            "corner_thick_max": r["corner_thick_max"],
            "corners": {k: v["thick_frac"] for k, v in r["corners"].items()},
            "white_interior": (r.get("holes") or {}).get("white_interior"),
            "board_white_max": (r.get("holes") or {}).get("board_white_max"),
            "board_white": (r.get("holes") or {}).get("board_white"),
            "hole_with_ss": (r.get("holes") or {}).get("hole_with_ss"),
            "opacity_class": (r.get("hole_class") or {}).get("opacity_class"),
            "content_class": (r.get("hole_class") or {}).get("content_class"),
            "wash_max": (r.get("washout") or {}).get("wash_max"),
            "blank_max": (r.get("washout") or {}).get("blank_max"),
            "c11_blank": ((r.get("washout") or {}).get("c11") or {}).get("blank_score"),
            "c11_chroma": ((r.get("washout") or {}).get("c11") or {}).get("chroma_mean"),
            "c11_lum_std": ((r.get("washout") or {}).get("c11") or {}).get("lum_std"),
            "side_dark_px": (r.get("side") or {}).get("side_dark_px"),
            "mush_px": (r.get("mush") or {}).get("mush_px"),
            "mush_max_blob": (r.get("mush") or {}).get("mush_max_blob"),
            "row_seam_ratio": (r.get("seam_render") or {}).get("row_seam_ratio"),
            "h_rms": (r.get("seam_ply") or {}).get("h_rms"),
            "clip_mean": (r.get("clip") or {}).get("clip_mean"),
            "clip_center": (r.get("clip") or {}).get("clip_center"),
            "coverage": (r.get("continuity") or {}).get("coverage_frac"),
            "n_gaps": (r.get("continuity") or {}).get("n_gaps"),
            "max_gap_px": (r.get("continuity") or {}).get("max_gap_px"),
            "betti_error": (r.get("continuity") or {}).get("betti_error"),
            "junction_cov": (r.get("continuity") or {}).get("junction_cov"),
        }
        print(json.dumps(compact, ensure_ascii=False))

    if args.jsonl:
        out = Path(args.jsonl)
        if not out.is_absolute():
            out = _ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {out}")

    _print_group_medians(rows)


def _print_group_medians(rows: list[dict]) -> None:
    """Group runs that differ only by ``_seedN`` and report white medians."""
    import re
    from collections import defaultdict

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        stem = re.sub(r"_seed\d+$", "", str(r.get("run", "")))
        groups[stem].append(r)
    for stem, rs in groups.items():
        if len(rs) < 2:
            continue
        whites = sorted(
            int((r.get("holes") or {}).get("white_interior"))
            for r in rs
            if (r.get("holes") or {}).get("white_interior") is not None
        )
        if not whites:
            continue
        med = whites[len(whites) // 2]
        ratio = whites[-1] / max(whites[0], 1)
        print(
            f"MEDIAN {stem}: n={len(whites)} white_med={med} "
            f"min={whites[0]} max={whites[-1]} max/min={ratio:.2f}"
        )


if __name__ == "__main__":
    main()
