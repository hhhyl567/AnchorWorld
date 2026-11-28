"""生成一张方形的随机道路路线图，道路用黑色标注。"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def smooth(signal, sigma=4):
    """简单高斯平滑（用 numpy 卷积，避免依赖 scipy）。"""
    radius = int(sigma * 3)
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()
    padded = np.pad(signal, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")

rng = np.random.default_rng(2026)

SIZE = 10.0          # 方形区域边长
N_GRID = 3           # 主干网格线数量（每个方向）
N_JITTER = 0.9       # 网格线抖动幅度
ROAD_LW_MAIN = 7.0   # 主干道路线宽


def jitter_line(fixed, n_points=40, horizontal=True):
    """生成一条带随机抖动、平滑弯曲的道路线。"""
    ts = np.linspace(0, SIZE, n_points)
    # 低频随机游走 -> 平滑弯曲
    walk = np.cumsum(rng.normal(0, 1, n_points))
    walk = smooth(walk, sigma=4)
    walk -= np.linspace(walk[0], walk[-1], n_points)  # 去掉整体漂移
    walk = walk / np.max(np.abs(walk)) * N_JITTER
    coord = fixed + walk
    if horizontal:
        return ts, coord
    return coord, ts


fig, ax = plt.subplots(figsize=(8, 8), dpi=150)

# --- 主干道路：带弯曲的网格 ---
mains = []
positions = np.linspace(0.8, SIZE - 0.8, N_GRID)
for p in positions:
    x, y = jitter_line(p, horizontal=True)
    ax.plot(x, y, color="black", lw=ROAD_LW_MAIN, solid_capstyle="round", zorder=3)
    mains.append(("h", y))
    x, y = jitter_line(p, horizontal=False)
    ax.plot(x, y, color="black", lw=ROAD_LW_MAIN, solid_capstyle="round", zorder=3)
    mains.append(("v", x))

ax.set_xlim(0, SIZE)
ax.set_ylim(0, SIZE)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_edgecolor("black")
    spine.set_linewidth(2.5)

plt.tight_layout(pad=0.5)
out = "/root/gpufree-data/StyleMorphWorld/random_road_map.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print("saved:", out)
