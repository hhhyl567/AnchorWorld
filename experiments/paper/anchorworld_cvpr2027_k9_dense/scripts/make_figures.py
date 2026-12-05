#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

EXP = Path(__file__).resolve().parents[1]
SEED = 2025


def k9_comparison() -> None:
    case = "k9_mixed"
    methods = [("bb", "BB"), ("linear_b", "Linear–B"), ("ob", "OB")]
    thumb = 768
    header = 100
    canvas = Image.new("RGB", (thumb * 3 + 32, thumb + header), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 40)
    for col, (method, label) in enumerate(methods):
        x = col * (thumb + 16)
        draw.text((x + thumb // 2, 46), label, fill="black", font=font, anchor="mm")
        run = f"aw_exp_{case}_{method}_seed{SEED}"
        path = EXP / f"outputs/main/{run}/previews/gaussians_scene_oblique.png"
        if not path.is_file():
            raise SystemExit(f"Missing K9 image: {path}")
        image = Image.open(path).convert("RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
        canvas.paste(image, (x, header))
    canvas.save(EXP / "paper/k9_method_comparison.png")
    canvas.save(EXP / "paper/k9_method_comparison.pdf", resolution=300)


def dense_layout() -> None:
    manifest = json.loads((EXP / "experiments/demo_manifest.json").read_text())
    name = manifest["runs"][-1]["name"]
    cfg = json.loads((EXP / f"configs/{name}.json").read_text())
    kinds = list(dict.fromkeys(a["id"].rsplit("_", 1)[0] for a in cfg["anchors"]))
    colors = plt.cm.tab10.colors
    fig, ax = plt.subplots(figsize=(8, 8))
    for index, kind in enumerate(kinds):
        points = [a["position"] for a in cfg["anchors"] if a["id"].rsplit("_", 1)[0] == kind]
        ax.scatter([p[0] for p in points], [p[1] for p in points], s=55, color=colors[index], edgecolor="white", linewidth=0.5, label=kind)
    ax.set(xlim=(0, 9), ylim=(0, 9), xlabel="Grid x", ylabel="Grid y", title="9×9 world: 81 randomly placed anchors")
    ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.grid(alpha=0.25)
    ax.set_aspect("equal"); ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="Anchor type")
    fig.tight_layout()
    fig.savefig(EXP / "paper/dense81_layout.png", dpi=300, bbox_inches="tight")
    fig.savefig(EXP / "paper/dense81_layout.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    dense_layout()
    k9_comparison()
