"""drift over scored position in long own-cache runs: python analysis/lf_v2_drift.py long1 results/lf_v2/phase1/long1_drift.json"""
import collections
import glob
import json
import os
import sys

import numpy as np

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")) + "/lf_v2"
E = [0, 64, 128, 256, 512, 768, 1024]
A = collections.defaultdict(list)
for f in sorted(glob.glob(f"{RAW}/{sys.argv[1]}/*/*/*/b*.npz")):
    c = json.load(open(glob.glob(os.path.dirname(f) + "/config_*.json")[0]))
    z = np.load(f)
    v = z["valid"].astype(bool)
    for n, arm in enumerate(z["arms"]):
        for d in range(v.shape[0]):
            dn = z["nll"][n, d] - z["nat_nll"][d]
            A[(f.split("/")[-4], c["sched"], str(arm))].append([[v[d, a:b].sum(), z["kl"][n, d, a:b][v[d, a:b]].sum(), dn[a:b][v[d, a:b]].sum(), (1 - z["agree"][n, d, a:b][v[d, a:b]]).sum()] for a, b in zip(E, E[1:])])
out = []
for (m, s, a), x in A.items():
    x = np.array(x, float)
    t = x.sum(0)
    out.append({"model": m, "sched": s, "arm": a, "docs": len(x), "edges": E, "kl": list(t[:, 1] / t[:, 0]), "relppl": list(np.exp(t[:, 2] / t[:, 0])), "mm": list(t[:, 3] / t[:, 0])})
    print(f"{m:8s} {s:9s} {a:6s} n{len(x):3d} KL " + " ".join(f"{q:.2e}" for q in out[-1]["kl"]) + " | ppl " + " ".join(f"{q:.3f}" for q in out[-1]["relppl"]))
json.dump(out, open(sys.argv[2], "w"), indent=1)
