"""Figure 1 data: medians and problem-cluster 95 % intervals from the FP32 intervention rows (scripts/c1_probe.py, 200 problems per model, 8 positions each).
a: error after one loop / injected error, isotropic direction, middle depth;  b: copy-prediction error against an isotropic direction of the same norm;  c: 10 % isotropic injection, error of the last state against the loops left.
python scripts/lf_v15_fig1.py > ../analysis/lf_v15/fig1.csv"""
import glob, json, os
import numpy as np
RAW = os.environ["LF_RAW"]; rng = np.random.default_rng(15); print("panel,model,series,x,anchor,median,lo,hi,n,problems")


def med(d, B=1000):
    g = [np.asarray(v, float) for v in d.values()]; allv = np.concatenate(g); b = [np.median(np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(B)]; return f"{np.median(allv):.6g},{np.quantile(b, .025):.6g},{np.quantile(b, .975):.6g},{len(allv)},{len(g)}"


for m, D in (("ouro14t", 4), ("ouro26t", 4), ("huginn", 32), ("dory", 4)):
    S = {}
    for f in glob.glob(f"{RAW}/c1/probe_disc/{m}/rows_*.jsonl"):
        for ln in open(f):
            if '"pert"' not in ln: continue
            r = json.loads(ln); c, a = r["cond"], r["anchor"]
            if r["kind"] != "pert": continue
            if c.startswith("sweep_rand"):
                if a == D // 2: S.setdefault(("a", "isotropic", r["mag"], a), {}).setdefault(r["uid"], []).append(r["R_out"])
                if abs(r["mag"] - .1) < 1e-9: S.setdefault(("c", "isotropic 10%", D - a, a), {}).setdefault(r["uid"], []).append(r["gain_to_depth"][-1])
            elif c in ("pred_const_k1", "iso_match_const_k1") and a == D // 2: S.setdefault(("b", "copy error" if c[0] == "p" else "isotropic, same norm", 1, a), {}).setdefault(r["uid"], []).append(r["R_out"]); S.setdefault(("b_rel_in", "copy error" if c[0] == "p" else "isotropic, same norm", 1, a), {}).setdefault(r["uid"], []).append(r["rel_in"])
    for k in sorted(S, key=str): print(f"{k[0]},{m},\"{k[1]}\",{k[2]},{k[3]},{med(S[k])}", flush=True)
