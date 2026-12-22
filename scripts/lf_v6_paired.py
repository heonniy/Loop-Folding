"""lf_v6 paired document-level comparison of two arms on the same docs: ratio of token-weighted mean KL (method / base) with a
paired bootstrap over documents (same resampled docs for both arms), and the fraction of resamples with ratio < 1.
pairs: 'model:panel:tagA/armA:tagB/armB' ; tags are store directory names (job names).
python scripts/lf_v6_paired.py --exp test --pairs 'huginn:sol:t_huginn_l2q8_sol/l2q8:t_huginn_r8_sol/jac' --out analysis/lf_v6/paired_test.json
"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--pairs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()


def load(model, panel, role, tag, arm):
    d = f"{a.raw}/lf_v6/{a.exp}/{model}/{panel}_{role}/{tag}"
    dn = sorted(glob.glob(f"{d}/done_*.json"), key=os.path.getmtime)  # newest finished store only (code pushes re-hash)
    assert dn, f"no finished store in {d}"
    ch = os.path.basename(dn[-1])[5:-5]
    S = {}
    for f in sorted(glob.glob(f"{d}/b*_{ch}.npz")):
        z = np.load(f, allow_pickle=True)
        n = list(z["arms"]).index(arm)
        for j, u in enumerate(z["uids"]):
            m = z["valid"][j]
            if m.any():
                S[str(u)] = (float(z["kl"][n, j][m].sum()), int(m.sum()))
    return S


rng = np.random.default_rng(0)
out = []
for p in a.pairs.split(";"):
    model, panel, A, Bb = p.split(":")
    role = "test" if a.exp == "test" else "dev"
    if "_" in panel:  # e.g. nat_long: explicit role
        panel, role = panel.split("_", 1)
    SA, SB = load(model, panel, role, *A.split("/")), load(model, panel, role, *Bb.split("/"))
    U = sorted(set(SA) & set(SB))
    xa = np.array([SA[u][0] for u in U]); xb = np.array([SB[u][0] for u in U]); n = np.array([SA[u][1] for u in U])
    r = xa.sum() / xb.sum()
    bs = []
    for _ in range(a.boot):
        i = rng.integers(0, len(U), len(U))
        bs.append(xa[i].sum() / xb[i].sum())
    bs = np.array(bs)
    row = dict(model=model, panel=panel, method=A, base=Bb, docs=len(U), kl_method=float(xa.sum() / n.sum()), kl_base=float(xb.sum() / n.sum()),
               ratio=float(r), ci=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], p_ratio_ge_1=float((bs >= 1).mean()))
    out.append(row)
    print(f"{model} {panel} {A:28s} vs {Bb:24s} docs={len(U)} KL {row['kl_method']:.3e} / {row['kl_base']:.3e} = {r:.3f} "
          f"[{row['ci'][0]:.3f}, {row['ci'][1]:.3f}] P(>=1)={row['p_ratio_ge_1']:.3f}")
json.dump(out, open(a.out, "w"), indent=1)
