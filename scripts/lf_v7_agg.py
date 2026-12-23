"""lf_v7 aggregation (CPU). python scripts/lf_v7_agg.py [--exps e1,e2,e3,kv] [--role dev] -> analysis/lf_v7/<exp>_<role>.{json,txt}
PPL ratio = exp(token-mean dNLL vs native); 95% CI = paired document bootstrap (2000). 'vs' columns are paired against a control arm."""
import argparse, glob, json, os
import numpy as np
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
ap = argparse.ArgumentParser(); ap.add_argument("--exps", default="e1,e2,e3,kv"); ap.add_argument("--role", default="dev"); ap.add_argument("--e1dir", default="e1"); a = ap.parse_args()
MS, PS = ("ouro14t", "ouro26t", "huginn", "dory"), ("nat", "sol"); rng = np.random.default_rng(0)
os.makedirs("analysis/lf_v7", exist_ok=True)


def boot(num, den, f=lambda x: x):
    """ratio of sums over documents: num, den [docs]"""
    ix = rng.integers(0, len(num), (2000, len(num))); v = f(num[ix].sum(1) / den[ix].sum(1))
    return [float(f(num.sum() / den.sum())), *map(float, np.percentile(v, [2.5, 97.5]))]


def load(exp, m, p, tag):
    """-> {arm: {metric: [docs] sums}}, token counts; shards of one tag are concatenated"""
    out = {}
    for f in [g for t in tag.split("+") for g in sorted(glob.glob(f"{RAW}/lf_v7/{exp}/{m}/{p}_{a.role}/{t}/b*.npz"))]:
        z = np.load(f, allow_pickle=False); v = z["valid"]
        for i, n in enumerate(z["arms"]):
            o = out.setdefault(str(n), {})
            for d, u in enumerate(z["uids"]):
                w = v[d]
                r = dict(n=w.sum(), dnll=(z["nll"][i, d] - z["nat_nll"][d])[w].astype(float).sum(), nll=z["nll"][i, d][w].astype(float).sum(), kl=z["kl"][i, d][w].astype(float).sum(), agree=z["agree"][i, d][w].sum(),
                         bad=z["bad"][i, d][w].sum(), hid=z["hid"][i, d][w].astype(float).sum(0), perr=z["perr"][i, d][w].astype(float).sum(0))
                if "ccos" in z.files: r["ccos"], r["cerr"] = z["ccos"][i, d][w].astype(float).sum(0), z["cerr"][i, d][w].astype(float).sum(0)
                o.setdefault(str(u), r)
    k = max(map(len, out.values()), default=0)
    return {n: o for n, o in out.items() if len(o) == k}


def col(o, us, k): return np.array([o[u][k] for u in us], dtype=float)  # noqa


def table(exp, tags, ctrl):
    J, T = {}, []
    for m in MS:
        for p in PS:
            for tag in tags:
                L = load(exp, m, p, tag)
                if not L: continue
                us = sorted(set.intersection(*(set(o) for o in L.values()))); den = col(next(iter(L.values())), us, "n")
                T.append(f"\n## {m} {p} {tag}: docs {len(us)} tokens {int(den.sum())}")
                for n, o in L.items():
                    r = dict(ppl=boot(col(o, us, "dnll"), den, np.exp), dnll=float(col(o, us, "dnll").sum() / den.sum()), kl=boot(col(o, us, "kl"), den), top1=float(col(o, us, "agree").sum() / den.sum()), docs=len(us), tokens=int(den.sum()),
                             hid=(sum(o[u]["hid"] for u in us) / den.sum()).tolist(), perr=(sum(o[u]["perr"] for u in us) / den.sum()).tolist(), undefined=float(col(o, us, "bad").sum() / den.sum()))
                    if "ccos" in o[us[0]]: r["ccos"] = (sum(o[u]["ccos"] for u in us) / den.sum()).tolist(); r["cerr"] = (sum(o[u]["cerr"] for u in us) / den.sum()).tolist()
                    c = ctrl(n, L)
                    if c: r["ctrl"], r["vs"] = c, boot(col(o, us, "dnll") - col(L[c], us, "dnll"), den); r["kl_vs"] = boot(col(o, us, "kl"), col(L[c], us, "kl"))
                    J.setdefault(f"{m}/{p}/{tag}", {})[n] = r
                    T.append(f"{n:16s} PPLx {r['ppl'][0]:.4f} [{r['ppl'][1]:.4f},{r['ppl'][2]:.4f}] KL {r['kl'][0]:.2e} [{r['kl'][1]:.1e},{r['kl'][2]:.1e}] top1 {r['top1']:.3f} hD {r['hid'][-1]:.3f}"
                             + (f" | vs {c}: dNLL {r['vs'][0]:+.4f} [{r['vs'][1]:+.4f},{r['vs'][2]:+.4f}] KLx {r['kl_vs'][0]:.2f} [{r['kl_vs'][1]:.2f},{r['kl_vs'][2]:.2f}]" if c else ""))
    return J, T


def c1(n, L):
    if n.endswith("_cold"): return None
    for c in (n + "_cold" if n[0] != "w" else "", n.split("_")[0] if n[0] != "w" else "", n[:-1] + "j" if n.endswith("r") else "", "p03", {"w8s4": "last8", "w4s2": "last16", "w8s4_mix": "mix8", "w4s2_mix": "mix16", "w4s1": "seq"}.get(n, "")):  # same number of recurrent calls (w8s4 8, w4s2 16)
        if c in L and c != n: return c


def c2(n, L):
    h = n.rsplit("_", 1)[-1]; b = n[:-len(h) - 1]
    c = {"base": None, "seq": None}.get(b, (b.split("_")[0] + "_c_" + h) if "_" in b and not b.endswith("_c") else {"own": "base", "nat": "base_nat", "fork": "base"}.get(h))
    return c if c in L and c != n else None


def e3():
    J, T = {}, []
    for m in MS:
        for p in PS:
            fs = sorted(glob.glob(f"{RAW}/lf_v7/e3/{m}/{p}_{a.role}/rer_*.npz"))
            if not fs: continue
            Z = [np.load(f) for f in fs]; x = np.concatenate([z["x"] for z in Z]); K = [str(k) for k in Z[0]["kinds"]]; uid = np.concatenate([z["uid"] for z in Z]); D = x.shape[1] - 7
            T.append(f"\n## {m} {p}: docs {len(set(uid))} rows {len(x)}   e0 = |e|/|h|, rho(k) median [p90], dNLL mean, KL mean")
            for i in sorted(set(x[:, 1].astype(int))):
                for ki, k in enumerate(K):
                    s = x[(x[:, 1] == i) & (x[:, 2] == ki)]
                    if not len(s): continue
                    ks = [q for q in (1, 2, 4, 8, D - i) if q <= D - i]; ks = sorted({int(q) for q in ks})
                    r = dict(e0=float(np.median(s[:, 3])), dnll=float(s[:, 4].mean()), kl=float(s[:, 5].mean()), rho={q: [float(np.median(s[:, 6 + q])), float(np.percentile(s[:, 6 + q], 90))] for q in ks})
                    J.setdefault(f"{m}/{p}", {}).setdefault(str(i), {})[k] = r
                    T.append(f"i={i:2d} {k:8s} e0 {r['e0']:.3f} " + " ".join(f"rho{q} {v[0]:.3f}[{v[1]:.2f}]" for q, v in r["rho"].items()) + f" dNLL {r['dnll']:+.4f} KL {r['kl']:.2e}")
                A = {}
                for r_, u in zip(x, uid):
                    if int(r_[1]) == i: A.setdefault((u, r_[0]), {})[K[int(r_[2])]] = (r_[3], r_[5])
                for q, w in (("c1", "jac"), ("c1", "geo1"), ("c1", "lin1"), ("rnd0", "traj-")):
                    v = [((g[q][0] - g[w][0]) * (g[q][1] - g[w][1]) < 0) for g in A.values() if q in g and w in g and abs(g[q][0] / max(g[w][0], 1e-30) - 1) > 1e-3]
                    if v: J[f"{m}/{p}"][str(i)][f"inv_{q}_{w}"] = float(np.mean(v)); T.append(f"i={i:2d} rank inversion |e| vs KL {q}/{w}: {np.mean(v):.2f} (n={len(v)})")
    return J, T


def kv():
    J, T = {}, []
    for m in MS:
        for p in PS:
            for f in sorted(glob.glob(f"{RAW}/lf_v7/e2kv/{m}/{p}_{a.role}/*/kv_m*_*.npz")):
                if "/smoke/" in f: continue
                z = np.load(f); W = [str(w) for w in z["writes"]]; k = int(z["m"]); y = z["nll"].astype(float)[:, :, k:]; y = y[:-1] - y[:1]; uid = z["uid"]
                T.append(f"\n## {m} {p} {z['arm']} span {k}: forks {y.shape[1]}   dNLL per future token vs native write (mean over +1..+h)")
                for i, w in enumerate(W[:-1]):
                    r = {}
                    for h in (1, 4, 16, 64):
                        q = y[i, :, :h]; us = sorted(set(uid)); num = np.array([np.nansum(q[uid == u]) for u in us]); den = np.array([np.isfinite(q[uid == u]).sum() for u in us]).astype(float); ok = den > 0
                        r[h] = boot(num[ok], den[ok]); r[f"abs{h}"] = float(np.nanmean(np.abs(q)))
                    J.setdefault(f"{m}/{p}/{z['arm']}/m{k}", {})[w] = r
                    T.append(f"{w:8s} " + "  ".join(f"+{h} {r[h][0]:+.4f} [{r[h][1]:+.4f},{r[h][2]:+.4f}]" for h in (1, 4, 16, 64)) + f"  |d|64 {r['abs64']:.4f}")
    return J, T


for e in a.exps.split(","):
    J, T = {"e1": lambda: table(a.e1dir, ["e1", "e1A", "e1B", "test+testX"], c1), "d48": lambda: table("e1", ["e1+e1A+e1B+d48+d48C"], c1), "e2": lambda: table("e2", ["e2o", "e2f"], c2), "e3": e3, "kv": kv}[e]()
    json.dump(J, open(f"analysis/lf_v7/{e}_{a.role}.json", "w"), indent=1); open(f"analysis/lf_v7/{e}_{a.role}.txt", "w").write("\n".join(T) + "\n"); print(e, len(T), "lines")
