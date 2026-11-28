"""demo19 图像条件效果定量评估（无类特化）。

对每个 run 的顶视渲染图：按拓扑图骨架掩膜取带内像素，比较
带内均值颜色 vs 参考图均值颜色（Lab 距离 + RGB），并给出带内
饱和度/主色调，辅助判断图像 cond 的外观迁移是否生效。

用法: python scripts/eval_imgcond_band.py <run_dir> [--topo assets/topology_maps/meander_fork_v1.png] [--ref assets/ref_jade_water.png]
"""

import argparse

import numpy as np
from PIL import Image


def band_mask(topo_path: str, size: int, dilate_px: int = 24) -> np.ndarray:
    """拓扑图黑线 → 渲染图尺寸的带掩膜（图像坐标=渲染坐标，实机标定过）。"""
    from scipy.ndimage import binary_dilation

    topo = np.asarray(Image.open(topo_path).convert("L"), dtype=np.float32) / 255.0
    ink = topo < 0.5
    ink_img = Image.fromarray(ink).resize((size, size), Image.NEAREST)
    ink = np.asarray(ink_img)
    return binary_dilation(ink, iterations=dilate_px)


def lab_mean(rgb: np.ndarray) -> np.ndarray:
    from skimage.color import rgb2lab

    return rgb2lab(rgb[None, None, :] / 255.0)[0, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--topo", default="assets/topology_maps/meander_fork_v1.png")
    ap.add_argument("--ref", default="assets/ref_jade_water.png")
    args = ap.parse_args()

    render_path = f"{args.run_dir}/previews_ringfix/gaussians_scene_ringfix_top.png"
    render = np.asarray(Image.open(render_path).convert("RGB"), dtype=np.float32)
    size = render.shape[0]
    mask = band_mask(args.topo, size)

    band_px = render[mask]
    band_mean = band_px.mean(axis=0)
    ref = np.asarray(Image.open(args.ref).convert("RGB"), dtype=np.float32).reshape(-1, 3)
    ref_mean = ref.mean(axis=0)

    d_rgb = np.linalg.norm(band_mean - ref_mean)
    d_lab = np.linalg.norm(lab_mean(band_mean) - lab_mean(ref_mean))
    print(f"run: {args.run_dir}")
    print(f"  带内像素 {mask.sum()}  mean RGB = ({band_mean[0]:.1f}, {band_mean[1]:.1f}, {band_mean[2]:.1f})")
    print(f"  参考图       mean RGB = ({ref_mean[0]:.1f}, {ref_mean[1]:.1f}, {ref_mean[2]:.1f})")
    print(f"  RGB 距离 {d_rgb:.1f}   Lab 距离 {d_lab:.1f}")

    # 分象限带内颜色（检验区域差异，如 env_bleed 吸收）
    h = size // 2
    quads = {"左下": (slice(h, None), slice(0, h)), "右上": (slice(0, h), slice(h, None))}
    for name, (ys, xs) in quads.items():
        m = mask[ys, xs]
        if m.sum() > 100:
            q = render[ys, xs][m].mean(axis=0)
            print(f"  {name}象限带内 mean RGB = ({q[0]:.1f}, {q[1]:.1f}, {q[2]:.1f})  n={m.sum()}")


if __name__ == "__main__":
    main()
