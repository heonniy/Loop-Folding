"""corrop-v2: deterministic candidate selection from an offline fit (cal vector metrics) -> rollout method list.

Rule (predeclared, cal only): within each family group keep the configuration with the lowest cal d-normalized
relative error sum(||A-T||^2/||d||^2)/sum(||T||^2/||d||^2); failed/inconsistent (consistency_rel > 1e-3) fits are excluded and listed.
Lag kernels: best cal 'lag' energy. Output: comma method list for scripts/corrop_window.py (profile ops prof=<name>,
optional magnitude-gated variants gate<tau>=<name>, hybrids bro_msec_prof=<name>_m4 / subsec_prof=<name>_m4, damped).

python scripts/corrop_select.py --fit results/corrop/C2/fit_huginn_c.json --base jac,aa2,bro_msec_0_m4 --gates 0.05,0.2
"""
import argparse
import json
import re

ap = argparse.ArgumentParser()
ap.add_argument("--fit", required=True)
ap.add_argument("--base", default="jac,aa2,bro_msec_0_m4,bro_msec_I_m4")
ap.add_argument("--gates", default="", help="taus for gated variants of the top-2 operators")
ap.add_argument("--hybrid", type=int, default=2, help="number of top operators also used as Broyden/subspace A0")
ap.add_argument("--damp", default="", help="beta for damped variants of the top operator")
ap.add_argument("--extra", default="")
ap.add_argument("--json_out", default="")
args = ap.parse_args()
R = json.load(open(args.fit))
GROUPS = [("scalar", r"^scalar_(shared|depth|clip)$"), ("magscalar", r"^magscalar$"), ("radtan", r"^radtan$"),
          ("diag", r"^(diag|diag_shared|block\d+)$"), ("geom", r"^(geom|geom_goal|binned\d+_geom)$"),
          ("binned", r"^binned\d+(_radtan)?$"),
          ("coarse", r"^coarse\d+$"), ("lowrank_shared", r"^lr\d+-l"), ("lowrank_pd", r"^lr\d+pd-"),
          ("lowrank_inpod", r"^lr\d+inpod-"), ("lowrank_rand", r"^lr\d+rand-")]
sel, excluded, ranking = {}, [], []
for name, f in R["families"].items():
    if "failed" in f:
        excluded.append((name, f["failed"]))
        continue
    if f.get("consistency_rel") is not None and f["consistency_rel"] > 1e-3:
        excluded.append((name, f"consistency {f['consistency_rel']:.2e}"))
        continue
    e = (f["eval"] or f["fit"])["all"]["energy_rel_d"]
    ranking.append((e, name))
    for g, pat in GROUPS:
        if re.search(pat, name) and (g not in sel or e < sel[g][0]):
            sel[g] = (e, name)
ranking.sort()
best_lag = None
for nm, lg in (R.get("lags") or {}).items():
    if "failed" in lg:
        continue
    e = (lg["eval"] or lg["fit"])["lag"]["energy_rel"]
    if best_lag is None or e < best_lag[0]:
        best_lag = (e, nm)
ops = [n for _, n in sorted(sel.values())]
meth = [m for m in args.base.split(",") if m] + [f"prof={n}" for n in ops]
top = [n for _, n in sorted(v for k, v in sel.items() if k != "lowrank_rand")][:max(2, args.hybrid)]
for t in [x for x in args.gates.split(",") if x]:
    meth += [f"gate{t}={n}" for n in top[:2]]
for n in top[:args.hybrid]:
    meth += [f"bro_msec_prof={n}_m4", f"subsec_prof={n}_m4"]
if args.damp:
    meth += [f"prof={top[0]}_b{b}" for b in args.damp.split(",")]
if best_lag:
    meth.append(f"lag={best_lag[1]}")
meth += [m for m in args.extra.split(",") if m]
out = {"methods": meth, "selected": {g: {"name": v[1], "cal_energy_rel_d": v[0]} for g, v in sel.items()},
       "best_lag": best_lag, "excluded": excluded, "ranking_top10": ranking[:10]}
if args.json_out:
    json.dump(out, open(args.json_out, "w"), indent=1)
print(",".join(meth))
