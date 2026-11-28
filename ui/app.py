"""ui/app.py —— Gradio 单文件 UI，包装 build_world CLI。

用法：
    python -m ui.app

打开 http://localhost:7861，交互流程：
    1) 选网格尺寸 (H×W)
    2) 逐 anchor 上传图 or 输入 prompt + 风格 label + 位置 (x, y)
    3) 可选：上传 structure_ref.png + 选 control_type
    4) 调 sampling 参数
    5) 点 "Generate"，日志实时 tail
    6) 完成后嵌入 viewer + 下载链接

避免与 SynCity FLUX server (7860) 端口冲突 → UI 用 7861。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 延迟 import：gradio 是软依赖，无它也能跑 CLI
try:
    import gradio as gr
except ImportError:
    print("需要 pip install gradio")
    raise


def _build_config(grid_w, grid_h, anchors, structure_ref, control_type, steps_ss, steps_slat, cfg_strength, seed, threshold):
    """从 UI 输入构建 config dict。"""
    ancfg = []
    for a in anchors:
        entry = {"id": a["id"], "position": [a["x"], a["y"]], "label": a["label"]}
        if a.get("image_path"):
            entry["image"] = a["image_path"]
        elif a.get("prompt"):
            entry["prompt"] = a["prompt"]
        else:
            raise gr.Error(f"anchor {a['id']} 既没图也没 prompt")
        ancfg.append(entry)
    cfg = {
        "name": f"ui_run_{int(time.time())}",
        "grid": {"w": int(grid_w), "h": int(grid_h)},
        "anchors": ancfg,
        "morphing": {
            "sparse_structure_steps": int(steps_ss),
            "slat_steps": int(steps_slat),
            "cfg_strength": float(cfg_strength),
            "seed": int(seed),
            "single_cond_threshold": float(threshold),
            "flags": {"oc_flag": True, "init_morphing_flag": True,
                       "ss_mca_flag": False, "slat_mca_flag": False,
                       "ss_tfsa_flag": False, "slat_tfsa_flag": False},
        },
        "blend": {"compute_rescaled": True, "stitch_images": False, "stitch_slats": False},
        "viewer": {"engine": "splat", "port": 8000, "auto_open": False},
    }
    if structure_ref:
        cfg["control_reference"] = structure_ref
        cfg["control_type"] = control_type
    return cfg


def _run_build_streaming(cfg: dict, out_dir: str):
    """写 config 到临时文件，用子进程调 build_world，yield 增量日志 + 最终 returncode。

    Yields:
        ("log", line: str) 每次一行输出
        ("done", returncode: int) 最后一次
    """
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".json", mode="w")
    json.dump(cfg, tmp)
    tmp.close()

    cmd = [sys.executable, "-m", "pipeline.build_world",
           "--config", tmp.name, "--out", out_dir]
    yield ("log", f"$ {' '.join(cmd)}\n")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        yield ("log", line)
    proc.wait()
    yield ("done", proc.returncode)


# ---- 构建 UI ----

def _demo():
    with gr.Blocks(title="StyleMorphWorld") as demo:
        gr.Markdown("# StyleMorphWorld\n_Training-free K-style 3D world morph_")

        with gr.Row():
            grid_w = gr.Slider(2, 7, value=3, step=1, label="Grid width")
            grid_h = gr.Slider(2, 7, value=3, step=1, label="Grid height")

        gr.Markdown("### Anchors (最多 4，MVP)")
        anchor_rows = []
        for i, (default_id, default_label) in enumerate(
            [("nw", "electronic"), ("ne", "anime"), ("sw", "remote-sensing"), ("se", "medieval")]
        ):
            with gr.Row():
                aid = gr.Textbox(default_id, label=f"anchor {i} id", scale=1)
                px = gr.Number(value=0 if i in (0, 2) else 2, label="x", precision=0, scale=1)
                py = gr.Number(value=0 if i in (0, 1) else 2, label="y", precision=0, scale=1)
                label = gr.Textbox(default_label, label="style label", scale=1)
                image = gr.Image(type="filepath", label="image (or leave blank + fill prompt)", scale=2)
                prompt = gr.Textbox("", label="prompt", scale=2)
                anchor_rows.append((aid, px, py, label, image, prompt))

        with gr.Row():
            struct_ref = gr.Image(type="filepath", label="structure reference (optional)")
            control_type = gr.Radio(["depth", "canny", "hed"], value="depth", label="Control type")

        with gr.Accordion("Sampling params", open=False):
            with gr.Row():
                steps_ss = gr.Slider(5, 50, value=25, step=1, label="Sparse structure steps")
                steps_slat = gr.Slider(5, 50, value=25, step=1, label="SLAT steps")
                cfg_strength = gr.Slider(1.0, 8.0, value=3.5, step=0.1, label="CFG strength")
            with gr.Row():
                seed = gr.Number(value=42, label="Seed", precision=0)
                threshold = gr.Slider(0.5, 1.0, value=0.85, step=0.01, label="single_cond_threshold")

        with gr.Row():
            out_dir = gr.Textbox(str(ROOT / "outputs" / "ui_run"), label="Output dir")
            run_btn = gr.Button("Generate", variant="primary")

        log_box = gr.Textbox(label="Log", lines=20, interactive=False)
        result_ply = gr.Textbox(label="Scene .ply", interactive=False)
        viewer_link = gr.Markdown()

        def on_generate(gw, gh, sr, ct, s1, s2, cs, sd, th, od, *anchor_flat):
            anchors = []
            for i in range(4):
                aid_v, px_v, py_v, label_v, img_v, prompt_v = anchor_flat[i*6:(i+1)*6]
                if not aid_v:
                    continue
                anchors.append({
                    "id": aid_v, "x": int(px_v), "y": int(py_v),
                    "label": label_v, "image_path": img_v, "prompt": prompt_v,
                })
            cfg = _build_config(gw, gh, anchors, sr, ct, s1, s2, cs, sd, th)
            os.makedirs(od, exist_ok=True)

            # Stream log lines back to Gradio; every yield refreshes the UI.
            log_buf = []
            rc = -1
            for kind, payload in _run_build_streaming(cfg, od):
                if kind == "log":
                    log_buf.append(payload)
                    yield "".join(log_buf), "(running…)", ""
                else:  # done
                    rc = payload

            ply = os.path.join(od, "gaussians_scene.ply")
            link = ""
            if rc == 0 and os.path.exists(ply):
                splat = ply.replace(".ply", ".splat")
                # Note: build_world._launch_viewer mounts the dir at /asset/.
                # We just render a link the user can click after the run.
                link = (
                    f"[Open viewer](http://localhost:8000/viewer/index.html"
                    f"?asset=/asset/{os.path.basename(splat)})"
                )
            yield ("".join(log_buf),
                   ply if os.path.exists(ply) else "(not produced)",
                   link)

        run_btn.click(
            on_generate,
            inputs=[grid_w, grid_h, struct_ref, control_type, steps_ss, steps_slat,
                    cfg_strength, seed, threshold, out_dir,
                    *[c for row in anchor_rows for c in row]],
            outputs=[log_box, result_ply, viewer_link],
        )
    return demo


if __name__ == "__main__":
    demo = _demo()
    port = int(os.environ.get("SMW_UI_PORT", "7861"))
    demo.queue().launch(server_name="0.0.0.0", server_port=port)
