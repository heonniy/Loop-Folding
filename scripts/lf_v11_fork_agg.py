"""python scripts/lf_v11_fork_agg.py -> analysis/lf_v11/fork.{json,txt}. Paired document bootstrap (10000). Bits: logits, all K V, mix, request memories (1 = candidate).
cur = the m intervened tokens; +k = cumulative dNLL over the k tokens after them (every branch continues with the baseline there). Fork points whose window runs past the end are dropped,
all branches of a row use the same points. inter = full pair - each alone. KVxmix (Huginn), KVxring where measured."""
import glob, json, os
import numpy as np
RAW = os.environ["LF_RAW"]; out, txt = {}, []
for d in sorted({q.rsplit("_s", 1)[0] for q in glob.glob(f"{RAW}/lf_v11/fork/*/*_ext/*_s*")}):      # shards <tag>_s<first document>
    m, p, tag = d.split("/")[-3:]
    if tag == "smoke": continue
    for n in (1, 32):
        Z = [np.load(f) for f in sorted(glob.glob(f"{d}_s*/m{n}_*.npz"))]
        if not Z: continue
        A = [str(a) for a in Z[0]["arms"]]; w0 = min(z["nll"].shape[2] for z in Z); nl = np.concatenate([z["nll"][:, :, :w0] for z in Z], 1); uid = np.concatenate([z["uid"] for z in Z]); us = sorted(set(uid)); ix = {a: i for i, a in enumerate(A)}; eq = max(float(z["eq"].max()) for z in Z)
        B = np.random.default_rng(0).integers(0, len(us), (10000, len(us)))
        def ci(x):
            v = np.array([np.nanmean(x[uid == u]) if np.isfinite(x[uid == u]).any() else np.nan for u in us]); b = np.nanmean(v[B], 1); return [float(np.nanmean(v)), *map(float, np.nanpercentile(b, [2.5, 97.5])), int(np.isfinite(v).sum())]
        I = {"KVxmix": ("0110", "0100", "0010"), "KVxring": ("0101", "0100", "0001"), "outxKV": ("1100", "1000", "0100")}; R = {}
        txt.append(f"\n## {m}/{p[:-4]} {tag} m={n} docs {len(us)} points {len(uid)}  max|candidate alone - full branch| {eq:.1e}\n   {Z[0]['base']}  ->  {Z[0]['cand']}")
        for a in A[1:] + [k for k, v in I.items() if all(q in ix for q in v)]:
            row = {}
            for w, (s, e) in {"cur": (0, n), **{f"+{k}": (n, n + k) for k in (1, 8, 32, 64)}}.items():
                f = lambda q: nl[ix[q], :, s:e].sum(1)  # noqa
                row[w] = ci(f(a) - f("0000") if a in ix else f(I[a][0]) - f(I[a][1]) - f(I[a][2]) + f("0000"))
            R[a] = row; txt.append(f"{a:8s} " + "  ".join(f"{w} {v[0]:+.4f}{'*' if v[1] * v[2] > 0 else ' '}[{v[1]:+.4f},{v[2]:+.4f}]" for w, v in row.items()))
        out[f"{m}/{p[:-4]}/{tag}/m{n}"] = dict(docs=len(us), points=len(uid), eq=eq, base=str(Z[0]["base"]), cand=str(Z[0]["cand"]), rows=R)
os.makedirs("analysis/lf_v11", exist_ok=True); json.dump(out, open("analysis/lf_v11/fork.json", "w"), indent=1); open("analysis/lf_v11/fork.txt", "w").write("\n".join(txt) + "\n"); print(len(txt), "lines")
