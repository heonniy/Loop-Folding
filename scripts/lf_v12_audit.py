"""lf_v12 S0: V11 test re-run (wave aud, split lf_v11, audit only, selects nothing) against the stored V11 rows, document by document; V10 main candidate and the string V11 called 'v10' under separate ids."""
import json, os, sys
import numpy as np
sys.argv = [sys.argv[0], "aud"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lf_v12_agg as g  # noqa
R = os.environ["LF_RAW"]; o = {}
RE = {"ouro14t": ("o2", "P0"), "ouro26t": ("t_O5d", "P0_O5d"), "huginn": ("m_Uu.25la.1", "m_Uc.5la.1")}
for m in ("ouro14t", "ouro26t", "huginn"):
    for p in ("nat", "sol"):
        g.RAW = R + "/lf_v12"; A = g.load(["aud"], m, p); g.RAW = R + "/lf_v11"; B = g.load(["test"], m, p); r = o[f"{m}|{p}"] = dict(docs_v11=len(B.get("base", {})), v11_arms=sorted(B)); us = sorted(set.intersection(*map(set, A.values()))); r["docs"] = len(us)
        for n, w in {"base": "base", "R11": RE[m][0], "E11": RE[m][1], "v10used": "v10", "onR11": "onR"}.items():
            c = [u for u in us if w in B and u in B[w]]
            if c: d = np.array([A[n][u][1] - B[w][u][1] for u in c]); t = np.array([A[n][u][0] for u in c]); r[n] = dict(docs=len(c), max_abs_per_token=float(np.abs(d / t).max()), mean=float(d.sum() / t.sum()), identical=int((d == 0).sum()))
        den = np.array([A["base"][u][0] for u in us]); r["vs"] = {f"{x}-{y}": g.boot(np.array([A[x][u][1] - A[y][u][1] for u in us]), den) for x, y in (("R11", "base"), ("E11", "base"), ("v10used", "base"), ("v10prim", "base"), ("v10prim", "v10used"), ("onR11", "R11"), ("onP11", "base"))}
        print(m, p, json.dumps(r))
json.dump(o, open("analysis/lf_v12/audit.json", "w"), indent=1)
