"""tables of lf_v13_resp. python scripts/lf_v13_resp_agg.py -> analysis/lf_v13/resp.{json,txt}   (medians over tokens for ratios and distances, means for cosines and NLL)"""
import glob, json, os
import numpy as np
RAW = os.environ["LF_RAW"]; J, T = {}, []
for m in ("ouro14t", "ouro26t", "huginn"):
    R = [(f.split("/")[-1][:3], r) for f in sorted(glob.glob(f"{RAW}/lf_v13/resp/{m}/*.json")) for r in json.load(open(f))["rows"]]
    for key in sorted({(r["si"], r["j"]) for _, r in R}):
        for p in ("nat", "sol"):
            Q = [r for q, r in R if q == p and (r["si"], r["j"]) == key]
            if not Q: continue
            c = lambda f: np.concatenate([np.asarray(f(r), float) for r in Q]); med, mean = lambda f: round(float(np.median(c(f))), 3), lambda f: round(float(c(f).mean()), 4)  # noqa
            n = len(Q[0]["ratio"]); o = dict(n=len(c(lambda r: r["noise"][0])), noise=med(lambda r: r["noise"][0]), ratio=[med(lambda r: r["ratio"][i]) for i in range(n)], cos_d=[mean(lambda r: r["cos_d"][i]) for i in range(n)], cos_prev=[mean(lambda r: r["cos_prev"][i]) for i in range(n - 1)], cos_orth=mean(lambda r: r["cos_orth"][0]), r2={g: med(lambda r: r["r2"][g]) for g in Q[0]["r2"]}, **{w: {g: med(lambda r: r[w][g]) for g in Q[0][w]} for w in ("size_d", "size_random")})
            if "dnll" in Q[0]: o["dnll"] = {g: mean(lambda r: r["dnll"][g]) for g in Q[0]["dnll"]}
            J[f"{m}|{key[0]}.{key[1]}|{p}"] = o; T.append(f"\n## {m} window {key[0]} lane {key[1]} {p} n={o['n']}  noise {o['noise']}  cos(T, orth d) {o['cos_orth']}\n |D_l|/|d| {o['ratio']}\n cos(D_l,d) {o['cos_d']}\n cos(D_l,D_l-1) {o['cos_prev']}\n T recovered (R2) {o['r2']}\n T(sd)/s, JVP relative error: real {o['size_d']} | random {o['size_random']}" + (f"\n dNLL vs y {o['dnll']}" if "dnll" in o else ""))
os.makedirs("analysis/lf_v13", exist_ok=True); json.dump(J, open("analysis/lf_v13/resp.json", "w"), indent=0); open("analysis/lf_v13/resp.txt", "w").write("\n".join(T)); print("\n".join(T))
