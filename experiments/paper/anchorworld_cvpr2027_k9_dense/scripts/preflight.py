#!/usr/bin/env python3
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
SOURCE = Path("/root/gpufree-data/StyleMorphWorld")
PY = "/opt/conda/envs/smw/bin/python"


def main() -> None:
    configs = sorted((EXP / "configs").glob("*.json"))
    if len(configs) != 4:
        raise SystemExit(f"Expected four demo configs, found {len(configs)}")
    for cfg in configs:
        name = cfg.stem
        out = EXP / "preflight" / name
        log = EXP / "logs/preflight" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        with log.open("w") as f:
            proc = subprocess.run([PY, "-m", "pipeline.build_anchorworld", str(cfg), str(out), "--dry_run"], cwd=SOURCE, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise SystemExit(f"Preflight failed: {name}; see {log}")
        shutil.rmtree(out)
        print(f"[preflight OK] {name}", flush=True)


if __name__ == "__main__":
    main()
