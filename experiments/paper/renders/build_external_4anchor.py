"""Paper figure: one four-anchor external comparison."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path("/root/gpufree-data/AnchorWorld_Writing/Version3/AnchorWorld_CVPR2027_source")
PANELS = ROOT / "figures/figure2_subfigures/grid3_case10"
FONT_DIR = ROOT / "figure_sources/fonts"
OUT = Path("/tmp/external_comparison")

INK = "#222222"
MUTED = "#5f6368"
LIGHT_RULE = "#a7abb0"
OURS = "#35745f"
COLORS = {"city": "#e6b07a", "forest": "#91b780", "fields": "#d5cf7d", "industrial": "#9ba9ba"}
SHORT = {"city": "C", "forest": "F", "fields": "T", "industrial": "I"}
METHODS = [
    ("syncity", "SynCity", "public implementation"),
    ("map2world_stage1", "Map2World", "official stage 1"),
    ("trellisworld_reproduction", "TRELLISWorld", "independent reproduction"),
    ("anchorworld_ob", "AnchorWorld", "OB (ours)"),
]
ANCHORS = [("city", 0, 0), ("forest", 2, 0), ("fields", 0, 2), ("industrial", 2, 2)]

for font_path in sorted(FONT_DIR.glob("*.ttf")):
    font_manager.fontManager.addfont(str(font_path))

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
})

fig_w, fig_h = 6.875, 2.05
panel_in, gap_in, left_in, footer_in, lay_in = 1.40, 0.055, 1.02, 0.16, 0.78
fig = plt.figure(figsize=(fig_w, fig_h))
xs = []
cursor = left_in
for _ in range(4):
    xs.append(cursor / fig_w)
    cursor += panel_in + gap_in
width = panel_in / fig_w
y = footer_in / fig_h
h = panel_in / fig_h

for xfrac, (method, title, note) in zip(xs, METHODS):
    color = OURS if method == "anchorworld_ob" else INK
    fig.text(xfrac + width / 2, 0.930, title, ha="center", va="center",
             fontsize=9.0, fontweight="bold", color=color)
    fig.text(xfrac + width / 2, 0.855, note, ha="center", va="center",
             fontsize=6.6, color=MUTED)
    ax = fig.add_axes([xfrac, y, width, h])
    ax.set_xticks([])
    ax.set_yticks([])
    image = Image.open(PANELS / method / "top.png")
    if image.size != (4096, 4096):
        raise SystemExit(f"{method} size {image.size}")
    ax.imshow(image, interpolation="none", aspect="equal")
    for spine in ax.spines.values():
        spine.set_color(LIGHT_RULE)
        spine.set_linewidth(0.5)

lay_y = footer_in + (panel_in - lay_in) / 2
ax = fig.add_axes([0.12 / fig_w, lay_y / fig_h, lay_in / fig_w, lay_in / fig_h])
ax.set_aspect("equal")
ax.set_xlim(-0.65, 2.65)
ax.set_ylim(-0.65, 2.65)
ax.axis("off")
for gx in range(3):
    for gy in range(3):
        ax.add_patch(Rectangle((gx - 0.5, gy - 0.5), 1, 1, fc="#f7f8fa", ec="#b7bdc4", lw=0.5))
for key, px, py in ANCHORS:
    ax.add_patch(Rectangle((px - 0.5, py - 0.5), 1, 1, fc=COLORS[key], ec="#737980", lw=0.6))
    ax.text(px, py, SHORT[key], fontsize=7.0, ha="center", va="center", fontweight="bold")

fig.text(0.092, 0.90, "Anchor layout", ha="center", va="center", fontsize=7.6, fontweight="bold")
fig.text(0.092, 0.045, "C: city  F: forest\nT: fields  I: industry",
         ha="center", va="center", fontsize=6.1, linespacing=1.15, color=MUTED)
fig.text(0.992, 0.028, "Top views  ·  seed 3403  ·  worlds framed separately",
         ha="right", va="center", fontsize=6.3, color=MUTED)

for image in [im for axis in fig.axes for im in axis.get_images()]:
    image.set_interpolation("none")
with matplotlib.rc_context({"image.composite_image": False}):
    fig.savefig(OUT.with_suffix(".pdf"), dpi=600, bbox_inches=None, pad_inches=0)
fig.savefig(OUT.with_suffix(".png"), dpi=160, bbox_inches=None, pad_inches=0)
print("WROTE", OUT.with_suffix(".pdf").stat().st_size, OUT.with_suffix(".png").stat().st_size)
