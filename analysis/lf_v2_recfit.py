"""CW-07: hidden commit coefficients from lf_v2_probe --mode recfit moments. Same basis (HFEATS), same parameter count, three losses:
  rec_local  |h_b - x_b - sum c f|^2        rec_down  terminal hidden-state error after the actual sequential suffix
  rec_logit  KL-metric (Fisher) error of the output.  Only commit boundaries are corrected; the terminal boundary always uses the local fit.
Writes $LF_RAW/lf_v2/profrec/<model>_<sched>.pt and a JSON with fitted coefficients and cross-losses (fit docs)."""
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold import lf_v2_kv as LK  # noqa: E402

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")) + "/lf_v2"
out = sys.argv[1]
os.makedirs(f"{RAW}/profrec", exist_ok=True)
os.makedirs(out, exist_ok=True)
M = len(LK.HFEATS)


def solve(G, ridge=1e-3):
    g, c = G[:M, :M], G[:M, M]
    d = g.diagonal()
    return torch.linalg.solve(g + torch.diag(ridge * d.mean() + 1e-6 * d + 1e-30), c)


def rel(G, b):
    v = torch.cat([-b, torch.ones(1, dtype=b.dtype)])
    return float(v @ G @ v / G[M, M].clamp_min(1e-30))


for f in sorted(glob.glob(f"{RAW}/mom/rec_*_nat.pt")):
    key = os.path.basename(f)[4:-7]
    g = [torch.load(x, map_location="cpu", weights_only=False) for x in (f, f[:-7] + "_sol.pt") if os.path.exists(x)]
    if len(g) < 2:
        continue
    m = key.split("_")[0]
    base = torch.load(f"{RAW}/profx/{key}.pt", map_location="cpu", weights_only=False)["hid"]["all_layer"]
    D, H = base.shape[0] - 1, base.shape[1]
    S = {k: sum(x[k] / x[k][..., M, M].sum().clamp_min(1e-30) for x in g) for k in ("local", "down", "logit")}  # panels weighted equally
    hid, rep = {}, {}
    for loss in ("local", "down", "logit"):
        C = torch.zeros(D + 1, H, M + 1)
        rep[loss] = {}
        for b in range(1, D + 1):
            if not bool(S["local"][b].any()):
                continue
            q = solve(S["local" if b == D else loss][b])
            C[b, :, :M] = q.float()
            rep[loss][b] = {"coef": [round(float(x), 4) for x in q], "resid": {k: rel(S[k][b], q) for k in (("local",) if b == D else ("local", "down", "logit"))}}
        hid[f"rec_{loss}"] = C
    torch.save({"kv": {}, "hid": hid}, f"{RAW}/profrec/{key}.pt")
    json.dump(rep, open(f"{out}/{key}.json", "w"), indent=1)
    print(key, {l: {b: {k: round(v, 3) for k, v in r["resid"].items()} for b, r in q.items()} for l, q in rep.items()}, flush=True)
