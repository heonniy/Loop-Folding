"""fixed-length timing of lf_v15: median TPOT over processes; ratios are taken inside each process and then the median (min, max) over processes.
python scripts/lf_v15_fixagg.py --out ../analysis/lf_v15/fixed.json"""
import argparse, glob, json, os, statistics as S
from collections import defaultdict
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="fix"); ap.add_argument("--out", default=""); a = ap.parse_args()
Z = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../configs/lf_v15/frozen.json"))); T = defaultdict(dict); out = []
for f in sorted(glob.glob(f"{os.environ['LF_RAW']}/lf_v15/{a.tag}/*.json")):
    for r in json.load(open(f)): T[(r["model"], r["ctx"], r["B"], r["arm"])][r["rep"]] = r
for (m, c, B, n), R in sorted(T.items()):
    t = lambda x: T.get((m, c, B, x), {}); seq = [s for s in Z["sequential"][m][str(B) if str(B) in Z["sequential"][m] else "8"]]
    def ratio(x):
        v = [R[k]["tpot"] / t(x)[k]["tpot"] for k in R if k in t(x)]; return [S.median(v), min(v), max(v)] if v else None
    o = dict(model=m, ctx=c, B=B, arm=n, reps=len(R), arm_ids=sorted({r["arm_id"] for r in R.values()}), tpot=S.median(r["tpot"] for r in R.values()), step=S.median(r["step_p50"] for r in R.values()), p95=S.median(r["step_p95"] for r in R.values()), miss=S.median(r["miss"] for r in R.values()), prefill=S.median(r["prefill"] for r in R.values()), peak=max(r["peak"] for r in R.values()), vs_full=ratio("full"), vs_seq={s: ratio(s) for s in seq if s != n})
    if n == Z["main"][m]: o["saving"] = 1 - max(x[0] for x in [o["vs_full"], *o["vs_seq"].values()] if x)
    out.append(o)
for m in Z["main"]:
    for c in (2048, 512):
        M = Z["main"][m]; row = [o for o in out if (o["model"], o["ctx"], o["arm"]) == (m, c, M)]
        print(m, M, "ctx", c, "| " + " | ".join(f"B{o['B']} {o['tpot']:.2f}ms /full {o['vs_full'][0]:.3f} " + " ".join(f"/{s} {v[0]:.3f}[{v[1]:.3f},{v[2]:.3f}]" for s, v in o["vs_seq"].items()) + f" save {100 * o['saving']:.1f}% miss {o['miss']:.3f} r{o['reps']}" for o in row))
if a.out: json.dump(out, open(a.out, "w"), indent=1)
