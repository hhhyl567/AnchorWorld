#!/usr/bin/env python
"""Build a left=blend / right=OT comparison montage from seed-comparison runs.

Rows: 4 scenarios x 2 seeds. Columns: 插值法(blend) | 最优传输(OT).
Each cell = top-down preview + caption (scenario, seed, wall time).
Timings are parsed from outputs/seed_compare.log.
"""
import json
import os
import re

from PIL import Image, ImageDraw, ImageFont

ROOT = "/root/gpufree-data/StyleMorphWorld"
OUT = os.path.join(ROOT, "outputs")
LOG = os.path.join(OUT, "seed_compare.log")
MONTAGE = os.path.join(OUT, "comparison_blend_vs_ot.png")

FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"

SCEN = [
    ("anchorworld_1x6_neoncity_forestmtn_text3d", "霓虹都市→森林山川 (1×6)"),
    ("anchorworld_1x6_desert_valley_text3d", "沙漠世界→山谷 (1×6)"),
    ("anchorworld_6x6_neoncity_forestmtn_diag_text3d", "霓虹都市→森林山川 (6×6 对角)"),
    ("anchorworld_6x6_desert_valley_diag_text3d", "沙漠世界→山谷 (6×6 对角)"),
]
SEEDS = [2025, 888]
METHODS = [("blend", "插值法 blend"), ("ot", "最优传输 OT")]


def parse_times():
    times = {}
    if not os.path.exists(LOG):
        return times
    pat = re.compile(r"wall=(\d+)s\s+(\S+)\s*$")
    for line in open(LOG, errors="ignore"):
        m = pat.search(line)
        if m and "[cmp] END" in line:
            times[m.group(2)] = int(m.group(1))
    return times


def font(sz):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


def fit(img, box_w, box_h):
    img = img.convert("RGB")
    w, h = img.size
    s = min(box_w / w, box_h / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    return img.resize((nw, nh), Image.LANCZOS)


def main():
    times = parse_times()

    CELL_W, IMG_H, CAP_H = 680, 470, 78
    ROWLABEL_W = 300
    HEADER_H = 150
    cols = 2
    rows = len(SCEN) * len(SEEDS)

    grid_w = ROWLABEL_W + cols * CELL_W
    grid_h = HEADER_H + rows * (IMG_H + CAP_H)
    canvas = Image.new("RGB", (grid_w, grid_h), "white")
    d = ImageDraw.Draw(canvas)

    f_title = font(40)
    f_head = font(34)
    f_cap = font(26)
    f_small = font(22)

    # Title
    d.text((20, 24), "插值法 vs 最优传输(OT) 同种子/同配置对照（俯视）",
           fill="black", font=f_title)

    # Column headers
    for c, (_, label) in enumerate(METHODS):
        x = ROWLABEL_W + c * CELL_W + CELL_W // 2
        d.text((x, 108), label, fill="black", font=f_head, anchor="mm")
    d.text((ROWLABEL_W // 2, 108), "场景 / 种子", fill=(90, 90, 90), font=f_head, anchor="mm")

    r = 0
    for stem, scen_label in SCEN:
        for S in SEEDS:
            y0 = HEADER_H + r * (IMG_H + CAP_H)
            # row label (scenario + seed), drawn vertically-ish in left band
            d.rectangle([0, y0, ROWLABEL_W, y0 + IMG_H + CAP_H], fill=(245, 245, 248))
            d.text((16, y0 + IMG_H // 2 - 30), scen_label, fill="black", font=f_cap)
            d.text((16, y0 + IMG_H // 2 + 12), f"seed = {S}", fill=(60, 60, 60), font=f_cap)
            # scenario separator line
            d.line([0, y0, grid_w, y0], fill=(200, 200, 200), width=2)

            for c, (m, mlabel) in enumerate(METHODS):
                name = f"{stem}_{m}_seed{S}"
                img_path = os.path.join(OUT, name, "previews", "gaussians_scene_top.png")
                cell_x = ROWLABEL_W + c * CELL_W
                # caption
                t = times.get(name)
                ttxt = f"{t}s" if t is not None else "时间未记录"
                cap = f"{mlabel}   {ttxt}"
                d.text((cell_x + 16, y0 + 8), cap, fill=(20, 20, 20), font=f_cap)
                # image
                if os.path.exists(img_path):
                    im = fit(Image.open(img_path), CELL_W - 24, IMG_H - 10)
                    px = cell_x + (CELL_W - im.size[0]) // 2
                    py = y0 + CAP_H + (IMG_H - im.size[1]) // 2
                    canvas.paste(im, (px, py))
                else:
                    d.rectangle([cell_x + 12, y0 + CAP_H, cell_x + CELL_W - 12, y0 + CAP_H + IMG_H - 10],
                                outline=(180, 180, 180), width=2)
                    d.text((cell_x + CELL_W // 2, y0 + CAP_H + IMG_H // 2), "(缺图)",
                           fill=(150, 150, 150), font=f_small, anchor="mm")
                d.rectangle([cell_x, y0, cell_x + CELL_W, y0 + IMG_H + CAP_H],
                            outline=(220, 220, 220), width=1)
            r += 1

    canvas.save(MONTAGE)
    print("saved", MONTAGE, canvas.size)
    # also dump a timing json
    summary = {n: t for n, t in times.items()}
    with open(os.path.join(OUT, "seed_compare_times.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("times:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
