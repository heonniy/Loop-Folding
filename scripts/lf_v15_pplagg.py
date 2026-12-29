"""WikiText-2 (test, all windows): PPL and ratio to Full with a paired window bootstrap (10,000, seed 15).
python scripts/lf_v15_pplagg.py --out ../analysis/lf_v15/ppl.json"""
import argparse, glob, json, math, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=""); a = ap.parse_args(); R = {}; out = []
for f in sorted(glob.glob(f"{os.environ['LF_RAW']}/lf_v15/ppl/test/*/*.json")):
    d = json.load(open(f)); assert (d["model"], d["arm"]) not in R, f; R[(d["model"], d["arm"])] = d
for (m, n), d in R.items():
    F = R[(m, "full")]["rec"]; W = sorted(d["rec"]); assert set(W) == set(F) and len(W) == d["windows"]; x, y, k = (np.array(v, float) for v in ([d["rec"][w][0] for w in W], [F[w][0] for w in W], [d["rec"][w][2] for w in W]))
    rng = np.random.default_rng(15); q = np.concatenate([(lambda I: np.exp((x - y)[I].sum(1) / k[I].sum(1)))(rng.integers(0, len(W), (1000, len(W)))) for _ in range(10)]); dr = np.array([d["rec"][w][1] for w in W])
    out.append(dict(model=m, arm=n, arm_id=d["arm_id"], windows=len(W), tokens=int(k.sum()), ppl=math.exp(x.sum() / k.sum()), ratio=math.exp((x - y).sum() / k.sum()), ratio_ci=[float(v) for v in np.quantile(q, [.025, .975])], draft_ratio=math.exp((dr - y).sum() / k.sum())))
for o in out: print(o["model"], o["arm"], f"{o['ppl']:.3f} {o['ratio']:.4f} [{o['ratio_ci'][0]:.4f}, {o['ratio_ci'][1]:.4f}]")
if a.out: json.dump(out, open(a.out, "w"), indent=1)
