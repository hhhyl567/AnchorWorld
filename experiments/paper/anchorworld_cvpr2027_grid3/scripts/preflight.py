#!/usr/bin/env python3
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
SOURCE = Path("/root/gpufree-data/StyleMorphWorld")
PY = "/opt/conda/envs/smw/bin/python"


def main() -> None:
    configs = sorted((EXP / "configs").glob("*.json"))
    if len(configs) != 108:
        raise SystemExit(f"Expected 108 V2 configs, found {len(configs)}")
    status_path = EXP / "experiments/preflight_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    for index, cfg in enumerate(configs, 1):
        name = cfg.stem
        if status.get(name, {}).get("status") == "complete":
            continue
        out = EXP / "preflight" / name
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"Refusing to mix incomplete preflight output: {out}")
        log = EXP / "logs/preflight" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        status[name] = {"status": "running", "start_unix": time.time()}
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        with log.open("w") as f:
            proc = subprocess.run(
                [PY, "-m", "pipeline.build_anchorworld", str(cfg), str(out), "--dry_run"],
                cwd=SOURCE, stdout=f, stderr=subprocess.STDOUT,
            )
        if proc.returncode != 0:
            status[name].update(status="failed", returncode=proc.returncode)
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            raise SystemExit(f"Preflight failed: {name}; see {log}")
        shutil.rmtree(out)
        status[name].update(status="complete", returncode=0, end_unix=time.time())
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        if index % 12 == 0 or index == len(configs):
            print(f"[preflight {index}/{len(configs)}]", flush=True)
    print(f"Validated {len(configs)} grid3 configs; placeholder outputs removed", flush=True)


if __name__ == "__main__":
    main()
