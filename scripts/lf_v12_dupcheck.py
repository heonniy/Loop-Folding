"""lf_v12: arms that were run in more than one batch composition (same documents, same definition). How far apart are the numbers, and is there a direction?
python scripts/lf_v12_dupcheck.py  -> analysis/lf_v12/dupcheck.json. Reads single arms only: no contrast between two methods is computed here."""
import glob, json, os
import numpy as np
from concurrent.futures import ProcessPoolExecutor as E
RAW = os.environ["LF_RAW"] + "/lf_v12"


def one(k):
    m, p = k; D = {}
    for w in ("test", "test2"):
        for f in sorted(glob.glob(f"{RAW}/{w}/{m}/{p}_test/*/b*.npz")):
            c = json.load(open(os.path.join(os.path.dirname(f), "config_" + f.rsplit("_", 1)[1][:-4] + ".json"))); df = {s.partition("=")[0]: s.partition("=")[2] for s in c["arms"].split(";")}; z = np.load(f); V, N, T, ar, us = z["valid"], z["nll"], z["nat_nll"], list(map(str, z["arms"])), list(map(str, z["uids"]))
            for d, u in enumerate(us):
                v = V[d]; D.setdefault(("Full", ""), {}).setdefault(u, []).append((v.sum(), T[d][v].astype(float).sum(), len(ar), tuple(us)))
                for i, n in enumerate(ar): D.setdefault((n[:-4], df[n]), {}).setdefault(u, []).append((v.sum(), N[i, d][v].astype(float).sum(), len(ar), tuple(us)))
    out = {}
    for (n, _), o in D.items():
        q = [(r[0][0], r[j][1] - r[0][1]) for r in o.values() for j in range(1, len(r))]; same = [r[j][1] - r[i][1] for r in o.values() for j in range(len(r)) for i in range(j) if r[i][3] == r[j][3]]
        if not q: continue
        t, x = map(np.array, zip(*q)); y = x / t; out[n] = dict(pairs=len(q), exact=float((x == 0).mean()), mean=float(x.sum() / t.sum()), se=float(y.std() / len(y) ** .5), sd_doc=float(y.std()), p99=float(np.percentile(abs(y), 99)), max=float(abs(y).max()), over=int((abs(y) >= 2e-3).sum()), docs_rebatched=sum(len({x[3] for x in r}) > 1 for r in o.values()), same_batch_pairs=len(same), same_batch_not_exact=int(np.count_nonzero(same)), arms_per_batch=sorted({r[2] for r in next(iter(o.values()))}))
    return m, p, out


if __name__ == "__main__":
    with E(6) as ex: R = list(ex.map(one, [(m, p) for m in ("ouro14t", "ouro26t", "huginn") for p in ("nat", "sol")]))
    json.dump([dict(model=m, panel=p, arms=o) for m, p, o in R], open("analysis/lf_v12/dupcheck.json", "w"), indent=1)
    for m, p, o in R:
        for n, q in o.items(): print(f"{m:8s} {p} {n:9s} pairs {q['pairs']:5d} exact {q['exact']:.2f} mean {q['mean']:+.5f} +- {q['se']:.5f} sd/doc {q['sd_doc']:.5f} p99 {q['p99']:.4f} max {q['max']:.4f} over {q['over']} | docs in two batch compositions {q['docs_rebatched']}, same-composition pairs {q['same_batch_pairs']} not exact {q['same_batch_not_exact']} arms/batch {q['arms_per_batch']}")
