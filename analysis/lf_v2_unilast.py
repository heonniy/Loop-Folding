"""schedule-independent coefficients of the shared-bank projection (Huginn): writes $LF_RAW/lf_v2/proff/unilast_huginn.pt with
  lx_uni   one scalar per (K|V, layer) for the last loop, averaged over all fitted schedules;  lx_one  coefficient 1 (no calibration)
  lx_loo_<s>  the same average without schedule <s>"""
import glob
import os

import torch

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")) + "/lf_v2/proff"
C = {}
for f in sorted(glob.glob(f"{RAW}/huginn_*.pt")):
    P = torch.load(f, map_location="cpu", weights_only=False)["kv"]["xf_layer"]
    C[os.path.basename(f)[7:-3]], sh = P["coef"][:, -1, :, 0, 0].double(), P["coef"].shape  # [2,L]
mk = lambda v: {"feats": ["xf"], "coef": v.float()[:, None, :, None, None].expand(sh).clone(), "mu": None}  # noqa: E731
kv = {"lx_one": mk(torch.ones(2, sh[2])), "lx_uni": mk(torch.stack(list(C.values())).mean(0))}
for s in C:
    kv[f"lx_loo_{s}"] = mk(torch.stack([v for k, v in C.items() if k != s]).mean(0))
torch.save({"kv": kv, "hid": {}}, f"{RAW}/unilast_huginn.pt")
for k, v in C.items():
    print(k, v.numpy().round(2).tolist())
print("uni", torch.stack(list(C.values())).mean(0).numpy().round(3).tolist())
