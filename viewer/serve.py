"""viewer/serve.py —— 静态 HTTP server，托管 viewer/index.html + outputs/。

用法（build_world 会自动启动）:
    python viewer/serve.py --port 8000 --root /path/to/StyleMorphWorld

除了 --root 目录本身，还可以通过 --extra-root 挂载额外的绝对路径到 URL
前缀 /asset/ 下，方便 index.html 用 ?asset=/asset/xxx.splat 读取任意位置
的输出文件（原实现只 serve 项目根目录，绝对路径 404）。
"""

from __future__ import annotations

import argparse
import http.server
import os
import socketserver
import urllib.parse
from pathlib import Path


class _MountedHandler(http.server.SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler + a single extra path prefix mount.

    Requests to ``/asset/<path>`` are served from ``self._asset_root``. Every
    other path falls through to the default (project root) handler.
    """

    _asset_root: str = ""

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def translate_path(self, path: str) -> str:
        # Strip query string and fragment first.
        clean = urllib.parse.urlsplit(path).path
        if clean.startswith("/asset/") and self._asset_root:
            # Map /asset/<rel> → <asset_root>/<rel>. Do a normalization guard
            # so a "../" component cannot escape the mount root.
            rel = clean[len("/asset/"):]
            candidate = os.path.normpath(os.path.join(self._asset_root, rel))
            if not candidate.startswith(os.path.normpath(self._asset_root)):
                # Path escapes root — refuse.
                return os.devnull
            return candidate
        return super().translate_path(path)


def _handler_class_for(asset_root: str):
    """Build a Handler subclass with the given mount configured."""
    cls = type("Handler", (_MountedHandler,), {"_asset_root": asset_root})
    return cls


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--root", type=str,
                   default=str(Path(__file__).resolve().parent.parent),
                   help="Project root served at /")
    p.add_argument("--asset-root", type=str, default="",
                   help="Absolute dir mounted at /asset/ (for outputs outside project root)")
    args = p.parse_args()

    os.chdir(args.root)
    handler = _handler_class_for(args.asset_root)
    with socketserver.TCPServer(("", args.port), handler) as httpd:
        print(f"[viewer/serve] serving {args.root} on http://localhost:{args.port}/viewer/index.html")
        if args.asset_root:
            print(f"[viewer/serve] extra mount /asset/ -> {args.asset_root}")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
