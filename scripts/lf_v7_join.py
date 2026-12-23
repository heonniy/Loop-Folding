"""Join test quality with BF16 latency on arm_id (fails on any mismatch). python scripts/lf_v7_join.py -> analysis/lf_v7/joined.{json,txt}"""
import glob, json, os
import numpy as np
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")) + "/lf_v7"
Q = json.load(open("analysis/lf_v7/e1_test.json")); F = json.load(open("configs/lf_v7/freeze.json"))["models"]; J, T = {}, []
for m in F:
    ids, L = {}, {}
    for f in glob.glob(f"{RAW}/e1/{m}/*_test/test*/config_*.json"):
        c = json.load(open(f)); assert c["dtype"] == "bf16" and c["impl"] == "triton", f
        for n, i in c["arm_ids"].items(): assert ids.setdefault(n, i) == i, (f, n)
    for f in sorted(glob.glob(f"{RAW}/bench/{m}_*.json")) + sorted(glob.glob(f"{RAW}/bench/{m}X_*.json")):
        x = "X" in os.path.basename(f)
        for r in json.load(open(f)):
            n = r["item"]
            if n != "nat" and not r.get("oom"): assert r["arm_id"] == ids[n], ("quality and latency configs differ", m, n, r["arm_id"], ids.get(n))
            k = (n, r["ctx"], r["B"])
            if k in L and x: L[k]["ms_repeat"] = r.get("ms"); continue  # second session: kept only as a repeatability check
            L[k] = r
    miss = set(ids) - {k[0] for k in L}; assert not miss, (m, "no latency for", miss)
    q = {p: next(v for k, v in Q.items() if k.startswith(f"{m}/{p}/")) for p in ("nat", "sol")}
    for ctx in (2048, 512):
        T.append(f"\n## {m} ctx {ctx}: PPLx nat / sol, KL nat / sol, ms p50 (p95) by B, x vs seq at B1, tok/s B8, peak GB B8")
        for n in ["nat"] + list(ids):
            R = {b: L[n, ctx, b] for b in (1, 2, 4, 8, 16, 32) if (n, ctx, b) in L}; r1 = R[1]; s1 = L["seq", ctx, 1]["ms"]
            J.setdefault(m, {}).setdefault(n, {"arm_id": ids.get(n), "F_calls": r1.get("F_calls"), "lane_evals": r1.get("lane_evals"), "quality": {p: q[p].get(n) for p in q}, "latency": {}})["latency"][ctx] = R
            t = " ".join(f"B{b} " + ("OOM" if r.get("oom") else f"{r['ms']:.2f}({r['p95']:.2f})") + (f"~{r['ms_repeat']:.2f}" if r.get("ms_repeat") else "") for b, r in R.items())
            u = "native" if n == "nat" else f"{q['nat'][n]['ppl'][0]:.4f}/{q['sol'][n]['ppl'][0]:.4f} KL {q['nat'][n]['kl'][0]:.4f}/{q['sol'][n]['kl'][0]:.4f} F{r1['F_calls']}"
            T.append(f"{n:9s} {u:48s} {t} | {s1 / r1['ms']:.2f}x | {R[8]['tok_s']:.0f} | {R[8]['peak'] / 1e9:.1f}")
T.append("\n## huginn, paired test documents: slide vs sequential at the same calls (8, 16) and near the same B1 latency (12, 20)"); rng = np.random.default_rng(0)
for p in ("nat", "sol"):
    D = {}
    for f in glob.glob(f"{RAW}/e1/huginn/{p}_test/test*/b*.npz"):
        z = np.load(f)
        for i, n in enumerate(z["arms"]):
            for d, u in enumerate(z["uids"]):
                w = z["valid"][d]; D.setdefault(str(n), {})[str(u)] = ((z["nll"][i, d] - z["nat_nll"][d])[w].astype(float).sum(), z["kl"][i, d][w].astype(float).sum(), w.sum())
    for a, b in (("w8s4_mix", "mix8"), ("w4s2_mix", "mix16"), ("w8s4_mix", "mix12"), ("w8s4_mix", "mix12b"), ("w8s4", "last12"), ("w4s2_mix", "mix20"), ("w4s2", "last20")):
        U = sorted(D[a]); assert U == sorted(D[b]) and len(U) == 96
        A, B = (np.array([D[x][u] for u in U], float) for x in (a, b)); ix = rng.integers(0, len(U), (2000, len(U)))
        d, k = (A[ix, 0] - B[ix, 0]).sum(1) / A[ix, 2].sum(1), A[ix, 1].sum(1) / B[ix, 1].sum(1)
        T.append(f"{p} {a} vs {b}: dNLL {(A[:, 0] - B[:, 0]).sum() / A[:, 2].sum():+.4f} [{np.percentile(d, 2.5):+.4f},{np.percentile(d, 97.5):+.4f}] KLx {A[:, 1].sum() / B[:, 1].sum():.2f} [{np.percentile(k, 2.5):.2f},{np.percentile(k, 97.5):.2f}]")
json.dump(J, open("analysis/lf_v7/joined.json", "w"), indent=1); open("analysis/lf_v7/joined.txt", "w").write("\n".join(T) + "\n"); print("joined", {m: len(v) for m, v in J.items()})
