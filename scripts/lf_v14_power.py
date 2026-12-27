"""lf_v14: documents needed on test for a true difference of .001 nat per token (paired, two-sided .05, power .8), from the per-family spread on extended dev or validation; written before the test split is opened.
python scripts/lf_v14_power.py <wave>:<model>:<arm> ..   -> analysis/lf_v14/power.json    n = ((1.960 + .842) sd / .001)^2;  detectable at 512 = 2.802 sd / sqrt(512)"""
import glob, json, os, sys
import numpy as np
out = {}
for t in sys.argv[1:]:
    w, m, a = t.split(":")
    for p in ("nat", "sol"):
        N = {a: {}, "B13": {}}      # arms of one wave may sit in different processes: joined per document
        for f in sorted(glob.glob(f"{os.environ['LF_RAW']}/lf_v14/{w}/{m}/{p}_*/*/b*.npz")):
            z = np.load(f); ar = [str(n).removesuffix("_own") for n in z["arms"]]
            for k in N:
                if k in ar:
                    for d, u in enumerate(map(str, z["uids"])): v = z["valid"][d]; N[k][u] = (float(z["nll"][ar.index(k), d][v].sum()), int(v.sum()))
        assert N[a] and set(N[a]) == set(N["B13"]), (t, p, len(N[a]), len(N["B13"])); D = {u: (N[a][u][0] - q[0], q[1]) for u, q in N["B13"].items()}
        x, n = (np.array(q, float) for q in zip(*D.values())); mu = x.sum() / n.sum(); s = float(np.std((x - mu * n) / n.mean(), ddof=1))      # linearised ratio of sums
        out[f"{m}|{p}|{a}|{w}"] = r = dict(docs=len(x), mean=round(float(mu), 5), sd=round(s, 5), need_for_001=int(np.ceil((2.802 * s / .001) ** 2)), detectable_512=round(2.802 * s / 512 ** .5, 5)); print(m, p, a, r)
f = "analysis/lf_v14/power.json"; o = json.load(open(f)) if os.path.exists(f) else {}; json.dump({**o, **out}, open(f, "w"), indent=1)
