"""python scripts/lf_v9_fork_agg.py -> analysis/lf_v9/fork.{json,txt}. Paired document bootstrap (2000). Windows: the m corrected tokens, then the
cumulative dNLL over +1/+4/+16/+64 tokens after them (sum, all forks continue with the baseline policy). H x K interaction = 11 - 10 - 01 + 00."""
import glob, json, os
import numpy as np
RAW = os.environ["LF_RAW"]; out, txt = {}, []
for m in ("ouro14t", "ouro26t", "huginn"):
    for p in ("nat", "sol"):
        for n in (1, 32):
            fs = sorted(glob.glob(f"{RAW}/lf_v9/fork/{m}/{p}_dev/m{n}_*.npz"))
            if not fs: continue
            Z = [np.load(f) for f in fs]; arms = [str(a) for a in Z[0]["arms"]]; nl = np.concatenate([z["nll"] for z in Z], 1); uid = np.concatenate([z["uid"] for z in Z]); us = sorted(set(uid)); ix = {a: i for i, a in enumerate(arms)}
            eq = [float(z["eq"].max()) for z in Z if z["eq"].size]
            rng = np.random.default_rng(0); B = rng.integers(0, len(us), (2000, len(us)))
            W = {"cur": (0, n), **{f"+{k}": (n, n + k) for k in (1, 4, 16, 64)}}
            def ci(d):      # d: per fork point -> per-document mean -> CI
                v = np.array([np.nanmean(d[uid == u]) for u in us]); b = v[B].mean(1); return [float(v.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]
            R = {}; txt.append(f"\n## {m}/{p} m={n}: docs {len(us)}, fork points {len(uid)}" + (f", max rel error 11 vs oF2 {max(eq):.1e}" if eq else ""))
            for a in arms[1:] + ["HxK"] + (["HxK z=h2"] if "11z" in ix else ["KVxmem"]):
                row = {}
                for w, (s, e) in W.items():
                    if s == 0 and a.startswith("KV"): continue
                    f = lambda x: nl[ix[x], :, s:e].sum(1)  # noqa  (forks with a token past the end are NaN and dropped)
                    d = f(a) - f("00") if a in ix else f("11") - f("10") - f("01") + f("00") if a == "HxK" else f("11z") - f("10z") - f("01z") + f("00") if a == "HxK z=h2" else f("10") - f("KV10,mem00") - f("KV00,mem10") + f("00")
                    row[w] = ci(d)
                R[a] = row; txt.append(f"{a:12s} " + "  ".join(f"{w} {v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}]" for w, v in row.items()))
            out[f"{m}/{p}/m{n}"] = dict(docs=len(us), forks=len(uid), eq=max(eq) if eq else None, arms=R)
os.makedirs("analysis/lf_v9", exist_ok=True); json.dump(out, open("analysis/lf_v9/fork.json", "w"), indent=1); open("analysis/lf_v9/fork.txt", "w").write("\n".join(txt) + "\n"); print("\n".join(txt))
