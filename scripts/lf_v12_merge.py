"""Huginn coefficient files: first window from one fit, later windows from per-window fits of the actual-input error.  python scripts/lf_v12_merge.py
<name><r><w>.pt :  tr<r><w> (first window only, trajectory)  ->  te<r><w> = that + er (later windows)      er<r><w> = err fits of all windows"""
import glob, os, torch
C = os.environ["LF_RAW"] + "/lf_v12/coef/huginn"
for r in (32, 128, 256):
    for w in "SIXCD":
        E = [torch.load(f"{C}/er_w{i}_{r}{w}.pt", weights_only=True) for i in range(1, 8)]; H = {k: v for e in E for k, v in e["H"].items()}
        torch.save(dict(H=H, meta=[e["meta"] for e in E]), f"{C}/er{r}{w}.pt"); t = torch.load(f"{C}/tr{r}{w}.pt", weights_only=True)
        torch.save(dict(t, H={**{k: v for k, v in H.items() if k[0] != "1"}, **t["H"]}), f"{C}/te{r}{w}.pt")
print("merged")
