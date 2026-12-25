"""distance table of scripts/lf_v10_dist.py: document means -> analysis/lf_v10/dist.txt. python scripts/lf_v10_dist_agg.py [folder]"""
import glob, os, sys
import numpy as np
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")); X = sys.argv[1] if len(sys.argv) > 1 else "dist"; O = []
for m in ("ouro14t", "ouro26t", "huginn"):
    for p in ("nat", "sol"):
        G = {}; U = set()
        for f in sorted(glob.glob(f"{RAW}/lf_v10/{X}/{m}/{p}/d*.npz")):
            z = np.load(f); U |= set(z["uid"])
            for k, s, c in zip(z["keys"], z["sum"], z["cnt"]):
                q = G.setdefault(tuple(k.split("\t")), [])
                q += [a / b for a, b in zip(s, c) if b > 0]
        if not G: continue
        O.append(f"\n## {m}/{p}  docs {len(U)}   cosine / size ratio / relative residual of the predicted displacement (mean over documents; SE of the cosine)")
        for w in ("first", "later"):
            K = sorted({int(k[2]) for k in G if k[1] == w})
            for t in ("y", "h*"):
                if not K: continue
                O.append(f"-- {w} window, target {t}\n{'':30s}" + "".join(f"{'k=' + str(k):>26s}" for k in K))
                for n in dict.fromkeys(k[0] for k in G):
                    r = [[np.array(G.get((n, w, str(k), t, s), [np.nan])) for s in ("cos", "rat", "res")] for k in K]
                    O.append(f"{n:30s}" + "".join(f"{q[0].mean():+8.3f}±{q[0].std(ddof=1) / len(q[0]) ** .5 if len(q[0]) > 1 else 0:.3f} {q[1].mean():5.2f} {q[2].mean():5.2f}" for q in r))
if X == "dist": open("analysis/lf_v10/dist.txt", "w").write("\n".join(O) + "\n")
print("\n".join(O))
