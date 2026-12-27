"""lf_v14: documents needed on test for a true difference of .001 nat per token (paired, two-sided .05, power .8), from the per-family spread on extended dev or validation; written before the test split is opened.
python scripts/lf_v14_power.py <wave>:<model>:<arm> ..   -> analysis/lf_v14/power.json    n = ((1.960 + .842) sd / .001)^2;  detectable at 512 = 2.802 sd / sqrt(512)"""
import glob, json, os, sys
import numpy as np
out = {}
for t in sys.argv[1:]:
    w, m, a = t.split(":")
    for p in ("nat", "sol"):
        D = {}
        for f in sorted(glob.glob(f"{os.environ['LF_RAW']}/lf_v14/{w}/{m}/{p}_*/*/b*.npz")):
            z = np.load(f); ar = [str(n).removesuffix("_own") for n in z["arms"]]
            if a in ar and "B13" in ar:
                for d, u in enumerate(map(str, z["uids"])): v = z["valid"][d]; D[u] = (float((z["nll"][ar.index(a), d][v] - z["nll"][ar.index("B13"), d][v]).sum()), int(v.sum()))
        x, n = (np.array(q, float) for q in zip(*D.values())); mu = x.sum() / n.sum(); s = float(np.std((x - mu * n) / n.mean(), ddof=1))      # linearised ratio of sums
        out[f"{m}|{p}|{a}|{w}"] = r = dict(docs=len(x), mean=round(float(mu), 5), sd=round(s, 5), need_for_001=int(np.ceil((2.802 * s / .001) ** 2)), detectable_512=round(2.802 * s / 512 ** .5, 5)); print(m, p, a, r)
f = "analysis/lf_v14/power.json"; o = json.load(open(f)) if os.path.exists(f) else {}; json.dump({**o, **out}, open(f, "w"), indent=1)
