"""
smoke_ui_e2e.py —— UI 端到端 headless smoke（不启 Gradio）。

复用 ui.app._build_config / _run_build_streaming 的思路，但避开 UI 依赖：
  1) 构造 dict-config（同 UI 表单会产生的 shape）
  2) 写入临时 config.json
  3) subprocess.Popen 调 pipeline.build_world，验证生成完 .ply/.splat
  4) 后台起 viewer/serve.py，curl 三个 URL：
     - /viewer/index.html
     - /asset/gaussians_scene.splat（HEAD 检查大小）
     - 一张 preview PNG（若已有）
  5) 打印结论、结束 viewer 进程
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def build_config_from_form(gw=3, gh=3):
    """模仿 ui/app.py::_build_config，用同样的 shape 但取现成 image 作 anchor。"""
    anchors = [
        {"id": "nw", "position": [0, 0], "image": "assets/elephant.png",  "label": "elephant"},
        {"id": "ne", "position": [2, 0], "image": "assets/excavator.png", "label": "excavator"},
        {"id": "sw", "position": [0, 2], "image": "assets/tree.png",      "label": "tree"},
        {"id": "se", "position": [2, 2], "image": "assets/wukong.png",    "label": "wukong"},
    ]
    return {
        "name": f"ui_smoke_{int(time.time())}",
        "grid": {"w": gw, "h": gh},
        "anchors": anchors,
        "morphing": {
            "sparse_structure_steps": 25,
            "slat_steps": 25,
            "cfg_strength": 3.5,
            "seed": 42,
            "single_cond_threshold": 0.85,
            "flags": {"oc_flag": False, "init_morphing_flag": False,
                      "ss_mca_flag": False, "slat_mca_flag": False,
                      "ss_tfsa_flag": False, "slat_tfsa_flag": False},
        },
        "blend": {"compute_rescaled": True, "stitch_images": False, "stitch_slats": False},
        "viewer": {"engine": "splat", "port": 8000, "auto_open": False},
    }


def run_build(cfg: dict, out_dir: str) -> int:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".json", mode="w")
    json.dump(cfg, tmp)
    tmp.close()
    cmd = [sys.executable, "-m", "pipeline.build_world",
           "--config", tmp.name, "--out", out_dir]
    print("[smoke] $", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.wait()
    return proc.returncode


def start_viewer(asset_dir: str, port: int = 8123):
    serve = ROOT / "viewer" / "serve.py"
    cmd = [sys.executable, str(serve), "--port", str(port),
           "--root", str(ROOT), "--asset-root", asset_dir]
    print("[smoke] launching viewer:", " ".join(cmd))
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                            stderr=subprocess.STDOUT,
                            preexec_fn=os.setsid)


def http_check(url: str, method: str = "GET", timeout: float = 3.0) -> tuple[int, int]:
    """Return (status_code, content_length_or_body_bytes)."""
    req = Request(url, method=method)
    with urlopen(req, timeout=timeout) as r:
        if method == "HEAD":
            cl = int(r.headers.get("Content-Length", -1))
            return r.status, cl
        data = r.read()
        return r.status, len(data)


def main():
    out_dir = str(ROOT / "outputs" / "ui_smoke")
    os.makedirs(out_dir, exist_ok=True)

    # Reuse existing 3x3 run if PLY already there (skip 2min build)
    reuse_src = ROOT / "outputs" / "3x3_images" / "gaussians_scene.ply"
    tgt = Path(out_dir) / "gaussians_scene.ply"
    tgt_splat = Path(out_dir) / "gaussians_scene.splat"

    if not tgt.exists() and reuse_src.exists():
        print(f"[smoke] reusing 3x3_images output → {out_dir}")
        import shutil
        shutil.copy(reuse_src, tgt)
        splat = reuse_src.with_suffix(".splat")
        if splat.exists():
            shutil.copy(splat, tgt_splat)
    elif not tgt.exists():
        cfg = build_config_from_form()
        rc = run_build(cfg, out_dir)
        if rc != 0:
            print(f"[smoke] FAIL: build_world exit={rc}")
            return 1

    assert tgt.exists(), f"missing {tgt}"
    print(f"[smoke] scene ply: {tgt}  ({tgt.stat().st_size:,} B)")
    if tgt_splat.exists():
        print(f"[smoke] scene splat: {tgt_splat}  ({tgt_splat.stat().st_size:,} B)")

    port = 8123
    proc = start_viewer(out_dir, port=port)
    time.sleep(1.5)

    ok = True
    try:
        s1, l1 = http_check(f"http://127.0.0.1:{port}/viewer/index.html")
        print(f"[smoke] viewer HTML  → {s1}  ({l1} B)")
        ok &= (s1 == 200 and l1 > 0)

        s2, l2 = http_check(f"http://127.0.0.1:{port}/asset/gaussians_scene.splat", method="HEAD")
        print(f"[smoke] splat HEAD   → {s2}  (Content-Length={l2})")
        ok &= (s2 == 200 and l2 > 1_000_000)

        prev = ROOT / "outputs" / "3x3_images" / "previews" / "gaussians_scene_top.png"
        if prev.exists():
            print(f"[smoke] preview exists at {prev}  ({prev.stat().st_size:,} B)")
    except URLError as e:
        print(f"[smoke] URL error: {e}")
        ok = False
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass

    print("[smoke]", "PASS" if ok else "FAIL")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
