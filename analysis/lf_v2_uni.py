"""schedule-independent variants of the projected-input KV correction: writes $LF_RAW/lf_v2/profx/uni_<model>.pt with
  xp_one    coefficient 1 for every layer (no calibration: first-order residual-stream identity)
  xp_uni    one scalar per (K|V, layer), averaged over all fitted schedules and depths (bank-error weighted is not needed: scalars)
  xp_loo_<sched>  the same average WITHOUT schedule <sched> (schedule transfer test)"""
import glob
import os
import sys

import torch

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
for m in sys.argv[1:]:
    C, sh = {}, None
    for f in sorted(glob.glob(f"{RAW}/lf_v2/profx/{m}_*.pt")):
        P = torch.load(f, map_location="cpu", weights_only=False)["kv"].get("xp_layer")
        c = P["coef"][:, :, :, 0, 0].double()  # [2,D,L]
        sh = P["coef"].shape
        live = (c.abs().sum((0, 2)) > 0)
        C[os.path.basename(f)[len(m) + 1:-3]] = c[:, live].mean(1)  # [2,L]
    mk = lambda v: {"feats": ["xp"], "coef": v.float()[:, None, :, None, None].expand(sh).clone(), "mu": None}  # noqa: E731
    kv = {"xp_one": mk(torch.ones(2, sh[2])), "xp_uni": mk(torch.stack(list(C.values())).mean(0))}
    for s in C:
        kv[f"xp_loo_{s}"] = mk(torch.stack([v for k, v in C.items() if k != s]).mean(0))
    torch.save({"kv": kv, "hid": {}}, f"{RAW}/lf_v2/profx/uni_{m}.pt")
    print(m, {k: [[round(float(x), 2) for x in r] for r in v] for k, v in C.items()}, flush=True)
