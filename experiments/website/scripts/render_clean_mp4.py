import sys

import numpy as np
import torch

sys.argv = [sys.argv[0]] + sys.argv[1:]
import render_orbit_mp4 as rom

_load = rom.rtp.load_ply_gs
YBAND = (0.13, 0.27)


def load_clean(path):
    gs = _load(path)
    xyz = gs["xyz"].detach().float().cpu().numpy()
    n = xyz.shape[0]
    lo, hi = np.percentile(xyz, 0.5, axis=0), np.percentile(xyz, 99.5, axis=0)
    c, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    m = (np.abs(xyz[:, 0] - c[0]) <= half[0] * 1.01) & (np.abs(xyz[:, 2] - c[2]) <= half[2] * 1.01)
    ground = float(np.median(xyz[m, 1]))
    m &= (xyz[:, 1] >= ground - YBAND[0]) & (xyz[:, 1] <= ground + YBAND[1])
    keep = torch.from_numpy(m).to(gs["xyz"].device)
    out = {k: (v[keep] if torch.is_tensor(v) and v.shape[:1] == (n,) else v) for k, v in gs.items()}
    print("CLEAN kept", int(m.sum()), "of", n, flush=True)
    return out


rom.rtp.load_ply_gs = load_clean
for a in sys.argv[1].split(","):
    name, path = a.split("=", 1)
    rom.CASES[name] = path
    rom.render(name)
