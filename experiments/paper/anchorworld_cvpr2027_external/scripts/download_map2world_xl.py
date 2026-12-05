#!/usr/bin/env python3
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

REPO = "microsoft/TRELLIS-text-xlarge"
REVISION = "e0b00432b8e3a8ecee0df806ab1df9f7281f2be4"
BASE = "https://hf-mirror.com"
OUT = Path("/root/gpufree-data/models/TRELLIS-text-xlarge")
FILES = [
    "README.md", "pipeline.json",
    "ckpts/slat_flow_txt_dit_XL_64l8p2_fp16.json",
    "ckpts/slat_flow_txt_dit_XL_64l8p2_fp16.safetensors",
    "ckpts/ss_flow_txt_dit_XL_16l8_fp16.json",
    "ckpts/ss_flow_txt_dit_XL_16l8_fp16.safetensors",
]


def download(rel: str) -> None:
    url = f"{BASE}/{REPO}/resolve/{REVISION}/{rel}"
    target = OUT / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    for attempt in range(1, 21):
        try:
            offset = partial.stat().st_size if partial.is_file() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                if response.status_code == 416 and offset:
                    partial.rename(target)
                    return
                response.raise_for_status()
                append = offset > 0 and response.status_code == 206
                if offset and not append:
                    offset = 0
                mode = "ab" if append else "wb"
                with partial.open(mode) as f:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            f.write(chunk)
            if target.exists():
                target.unlink()
            partial.rename(target)
            print(f"Downloaded {rel}: {target.stat().st_size / 2**20:.1f} MiB", flush=True)
            return
        except Exception as error:
            print(f"{rel} attempt {attempt}/20: {type(error).__name__}: {error}", flush=True)
            time.sleep(min(attempt * 3, 30))
    raise RuntimeError(f"Unable to download {rel}")


def main() -> None:
    for rel in FILES:
        if (OUT / rel).is_file():
            print(f"Already present: {rel}", flush=True)
        else:
            download(rel)
    manifest = {"repo": REPO, "revision": REVISION, "source": BASE,
                "files": {rel: (OUT / rel).stat().st_size for rel in FILES}}
    (OUT / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
