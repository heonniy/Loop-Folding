"""python scripts/lf_v11_joint.py -> analysis/lf_v11/joint.{json,txt}. S6 factorials on ext 128 (paired document bootstrap 10,000, token weighted).
bits: Ouro p2, p3, H; Huginn first-window P, later-window P, H. H fixed: q111<v> etc.; H refitted on the trace of its own P: r<bits><v> (waves r14, r26, rU).
B x P x H: the validation arms base, P, BH, R."""
import json, os, sys
import numpy as np
sys.argv = [sys.argv[0], "x"]
from lf_v11_agg import load, star  # noqa
T, J, IX = [], {}, {}


def ci(num, den, n=10000):
    k = len(num); IX.setdefault(k, np.random.default_rng(0).integers(0, k, (n, k))); v = num[IX[k]].sum(1) / den[IX[k]].sum(1); return [float(num.sum() / den.sum()), *map(float, np.percentile(v, [2.5, 97.5]))]


W = {"ouro14t": ("q14", "r14", "oht", "hf"), "ouro26t": ("q26", "r26", "oh", "hf"), "huginn": ("qU", "rU", "hcl", "hc")}
E = {"p2 | p3 on, H off  110-010": {"110": 1, "010": -1}, "p2 | p3 on, H on   111-011": {"111": 1, "011": -1}, "p2 | p3 off, H off 100-000": {"100": 1, "000": -1}, "p2 | p3 off, H on  101-001": {"101": 1, "001": -1},
     "p3 | p2 on, H on   111-101": {"111": 1, "101": -1}, "p3 | p2 on, H off  110-100": {"110": 1, "100": -1}, "H | both on        111-110": {"111": 1, "110": -1}, "H | only p3        011-010": {"011": 1, "010": -1}, "H | only p2        101-100": {"101": 1, "100": -1}, "H | none           001-000": {"001": 1, "000": -1},
     "p2 x H | p3 on": {"111": 1, "011": -1, "110": -1, "010": 1}, "p2 x H | p3 off": {"101": 1, "001": -1, "100": -1, "000": 1}, "P(both) x H": {"111": 1, "001": -1, "110": -1, "000": 1}, "p2 x p3 x H": {"111": 1, "011": -1, "110": -1, "010": 1, "101": -1, "001": 1, "100": 1, "000": -1}}
for m, (wq, wr, vq, vr) in W.items():
    for w, pre, vs, nm in ((wq, "q", vq, "H fixed"), (wr, "r", vr, "H refitted for every P")):
        X = {p: load([w], m, p) for p in ("nat", "sol")}
        if not all(X.values()): continue
        us = {p: sorted(set.intersection(*(set(o) for o in L.values()))) for p, L in X.items()}; Q = {p: {n: np.stack([o[u] for u in us[p]]) for n, o in L.items()} for p, L in X.items()}
        for v in vs:
            key = lambda b: f"q{b}" if b[2] == "0" else f"{pre}{b if pre == 'q' else b[:2]}{v}"  # noqa
            if key("111") not in Q["nat"]: continue
            T.append(f"\n## {m} {nm}, variant {v}, documents {({p: len(u) for p, u in us.items()})}   dNLL vs B, then effects: nat | sol"); R = J.setdefault(m, {}).setdefault(f"{nm}/{v}", {})
            for b in ("000", "100", "010", "110", "001", "101", "011", "111"):
                if key(b) in Q["nat"]: R[b] = {p: ci(Q[p][key(b)][:, 1] - Q[p]["base"][:, 1], Q[p]["base"][:, 0]) for p in Q}; T.append(f"  {b}  " + " | ".join(star(x) for x in R[b].values()))
            for e, c in E.items():
                if all(key(b) in Q["nat"] for b in c): R[e] = {p: ci(sum(s * Q[p][key(b)][:, 1] for b, s in c.items()), Q[p]["base"][:, 0]) for p in Q}; T.append(f"  {e:28s} " + " | ".join(star(x) for x in R[e].values()))
V = json.load(open("configs/lf_v11/waves/val.json"))["models"]; S = json.load(open("configs/lf_v11/freeze.json"))["models"]
for m, C in V.items():
    X = {p: load(["val"], m, p) for p in ("nat", "sol")}; r, P = S[m]["selected"]["R"]["pick"], C["roles"]["P"]; T.append(f"\n## {m} validation 128: B x (P, H)   P = {P}, R = {r}, V10 = v10"); R = J.setdefault(m, {}).setdefault("B x P x H", {}); Q = {p: {n: np.stack([L[n][u] for u in sorted(L["base"])]) for n in ("base", P, "BH", r, "v10", "off")} for p, L in X.items()}
    for e, c in {"P only": {P: 1, "base": -1}, "H only": {"BH": 1, "base": -1}, "both": {r: 1, "base": -1}, "interaction": {r: 1, P: -1, "BH": -1, "base": 1}, "both - V10": {r: 1, "v10": -1}}.items(): R[e] = {p: ci(sum(s * Q[p][n][:, 1] for n, s in c.items()), Q[p]["base"][:, 0]) for p in Q}; T.append(f"  {e:12s} " + " | ".join(star(x) for x in R[e].values()))
json.dump(J, open("analysis/lf_v11/joint.json", "w"), indent=1); open("analysis/lf_v11/joint.txt", "w").write("\n".join(T) + "\n"); print("\n".join(T))
