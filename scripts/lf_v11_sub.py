"""python scripts/lf_v11_sub.py <model> <src key> <dst key> <windows, e.g. 1 or 2,3,4> : copy of a corrector restricted to some windows (the other windows stay uncorrected)"""
import os, sys, torch
m, a, b, w = sys.argv[1:5]; R = f"{os.environ['LF_RAW']}/lf_v11/coef/{m}/"; c = torch.load(R + a + ".pt", map_location="cpu", weights_only=True); c["H"] = {k: v for k, v in c["H"].items() if k.split(".")[0] in w.split(",")}; c["meta"] = {**c.get("meta", {}), "restricted": w, "source": a}; torch.save(c, R + b + ".pt"); print(b, sorted(c["H"])[:8], len(c["H"]))
