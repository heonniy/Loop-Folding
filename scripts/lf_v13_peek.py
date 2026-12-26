"""partial per-document differences of an unfinished wave (monitoring only, no selection). python scripts/lf_v13_peek.py <wave> <model> [ref]"""
import glob, os, sys
import numpy as np
w, m = sys.argv[1:3]; ref = sys.argv[3] if len(sys.argv) > 3 else "N"
for p in ("nat", "sol"):
    A = {}
    for f in sorted(glob.glob(f"{os.environ['LF_RAW']}/lf_v13/{w}/{m}/{p}_*/*/b*.npz")):
        z = np.load(f)
        for i, n in enumerate(map(str, z["arms"])):
            for d, u in enumerate(map(str, z["uids"])): v = z["valid"][d]; A.setdefault(n.removesuffix("_own"), {})[u] = (z["nll"][i, d][v].sum(), v.sum(), z["kl"][i, d][v].sum())
    if ref not in A: continue
    print(p)
    for r in sorted(((sum(o[u][0] - A[ref][u][0] for u in c) / sum(o[u][1] for u in c), n, len(c), 1.96 * np.std([(o[u][0] - A[ref][u][0]) / o[u][1] for u in c]) / len(c) ** .5, sum(o[u][2] - A[ref][u][2] for u in c) / sum(o[u][1] for u in c)) for n, o in A.items() for c in [[u for u in o if u in A[ref]]] if c)): print(f"  {r[1]:14s} docs {r[2]:3d}  dNLL {r[0]:+.4f} +- {r[3]:.4f}  dKL {r[4]:+.4f}")
