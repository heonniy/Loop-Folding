"""lf_v8 aggregation (CPU). python scripts/lf_v8_agg.py P,H,K,kvf,dg,C8,test -> analysis/lf_v8/<wave>.{json,txt}
PPL ratio = exp(token mean dNLL vs native). CI = paired document bootstrap (2000). 'vs' = paired dNLL against the declared control."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lf_v8_jobs import M, control  # noqa
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")) + "/lf_v8"; rng = np.random.default_rng(0); os.makedirs("analysis/lf_v8", exist_ok=True)
LOG = ("xerr", "yerr", "zerr", "pres", "pcos", "prat", "ierr", "rerr", "tcos", "trat", "tgain", "dcos")


def boot(num, den, f=lambda x: x):
    ix = rng.integers(0, len(num), (2000, len(num))); v = f(num[ix].sum(1) / den[ix].sum(1)); return [float(f(num.sum() / den.sum())), *map(float, np.percentile(v, [2.5, 97.5]))]


def load(exps, m, p, role, diag=False):
    """{arm: {uid: sums}}; an arm that occurs in several jobs must agree on shared documents (same arm_id)"""
    out, ids = {}, {}
    for f in sorted(g for e in exps for g in glob.glob(f"{RAW}/{e}/{m}/{p}_{role}/*/b*.npz")):
        c = json.load(open(os.path.join(os.path.dirname(f), "config_" + f.rsplit("_", 1)[1][:-4] + ".json"))); z = np.load(f, allow_pickle=False); q = {k: z[k] for k in z.files}
        for i, n in enumerate(map(str, q["arms"])):
            assert ids.setdefault(n, c["arm_ids"][n]) == c["arm_ids"][n], ("arm definition changed", n)
            o = out.setdefault(n, {})
            for d, u in enumerate(map(str, q["uids"])):
                w = q["valid"][d]; r = dict(n=float(w.sum()), dnll=(q["nll"][i, d] - q["nat_nll"][d])[w].astype(float).sum(), kl=q["kl"][i, d][w].astype(float).sum(), agree=float(q["agree"][i, d][w].sum()), bad=float(q["bad"][i, d][w].sum()), hid=q["hid"][i, d][w].astype(float).sum(0))
                if diag: r.update({k: q[k][i, d][w].astype(float).sum(0) for k in LOG}); r["table"] = c["table"][n]
                if u in o: assert abs(o[u]["dnll"] - r["dnll"]) < 1e-2 * max(1, r["n"]) * .05, ("same arm, different result", n, u)
                o.setdefault(u, r)
    return out


col = lambda o, us, k: np.array([o[u][k] for u in us], float)  # noqa


def table(w, role="dev"):
    J, T = {}, []
    for m in M:
        for p in ("nat", "sol"):
            L = load([w], m, p, role)
            if not L: continue
            k = max(map(len, L.values())); short = [n for n, o in L.items() if len(o) < k]; L = {n: o for n, o in L.items() if len(o) == k}; us = sorted(set.intersection(*(set(o) for o in L.values()))); den = col(next(iter(L.values())), us, "n")
            T.append(f"\n## {m} {p}: docs {len(us)} tokens {int(den.sum())}" + (f"  INCOMPLETE {short}" if short else ""))
            for n, o in sorted(L.items(), key=lambda x: (x[0].rsplit('_', 1)[1], )):
                r = dict(ppl=boot(col(o, us, "dnll"), den, np.exp), kl=boot(col(o, us, "kl"), den), top1=float(col(o, us, "agree").sum() / den.sum()), hD=float(sum(o[u]["hid"][-1] for u in us) / den.sum()), fallback=float(col(o, us, "bad").sum() / den.sum()), docs=len(us), tokens=int(den.sum()))
                c = control(n, L)
                if c and c[0] in L: r["ctrl"], r["kind"] = c; r["vs"] = boot(col(o, us, "dnll") - col(L[c[0]], us, "dnll"), den); r["klx"] = boot(col(o, us, "kl"), col(L[c[0]], us, "kl"))
                J.setdefault(f"{m}/{p}", {})[n] = r
                T.append(f"{n:12s} PPLx {r['ppl'][0]:.4f} [{r['ppl'][1]:.4f},{r['ppl'][2]:.4f}] KL {r['kl'][0]:.2e} top1 {r['top1']:.3f} hD {r['hD']:.3f}" + (f" | vs {r['ctrl']}: dNLL {r['vs'][0]:+.4f} [{r['vs'][1]:+.4f},{r['vs'][2]:+.4f}]{'*' if r['vs'][1] * r['vs'][2] > 0 else ' '} KLx {r['klx'][0]:.2f} [{r['klx'][1]:.2f},{r['klx'][2]:.2f}]" if "vs" in r else "") + (f" fb {r['fallback']:.3f}" if r["fallback"] else ""))
    return J, T


def dg():
    J, T = {}, []
    for m in M:
        for p in ("nat", "sol"):
            L = load(["dg"], m, p, "dev", True)
            for n, o in L.items():
                us = list(o); den = col(o, us, "n").sum(); tab = o[us[0]]["table"]; S = {k: sum(o[u][k] for u in us) / den for k in LOG}
                if n == next(iter(L)): T.append(f"\n## {m} {p}: docs {len(us)} tokens {int(den)}  (mean over tokens; lanes with a folded input)")
                if m == "huginn":  # group lanes: P by stage x horizon, H by stage x region
                    G = {}
                    for l, (si, i, cm, h) in enumerate(tab):
                        if tab[l][0] == 0 or (l and i == tab[l - 1][1] + 1 and False): continue
                        st = "early" if i <= 8 else ("mid" if i <= 20 else "late")
                        if h: G.setdefault(("P", st, f"h{h if h < 4 else '4+'}"), []).append(l)
                        if l and tab[l - 1][0] == si: G.setdefault(("H", st, "commit" if cm else "tail"), []).append(l)
                else: G = {("lane", f"d{i}", "commit"): [l] for l, (si, i, cm, h) in enumerate(tab) if l > 1}
                for g, ls in G.items():
                    r = {k: float(np.nanmean(S[k][ls])) for k in LOG}; J.setdefault(f"{m}/{p}", {}).setdefault(n, {})["/".join(g)] = r
                    T.append(f"{n:12s} {'/'.join(g):16s} P: cos {r['pcos']:+.3f} size {r['prat']:.2f} resid {r['pres']:.3f} xerr {r['xerr']:.3f} | out {r['yerr']:.3f}->{r['zerr']:.3f} | H: cos(A,T) {r['tcos']:+.3f} |A|/|T| {r['trat']:.2f} |T|/|d| {r['tgain']:.2f} cos(d,T) {r['dcos']:+.3f} input-err {r['ierr']:.3f} resp-err {r['rerr']:.3f}")
    return J, T


def kvf():
    J, T = {}, []
    for m in M:
        for p in ("nat", "sol"):
            for k in (1, 32):
                for s in (0, 1):
                    fs = sorted(glob.glob(f"{RAW}/kvf/{m}/{p}_dev/kv_m{k}_s{s}_*.npz"))
                    if not fs: continue
                    Z = [np.load(f) for f in fs]; W = [str(w) for w in Z[0]["writes"]]; y = np.concatenate([z["nll"] for z in Z], 1)[:, :, k:].astype(float); uid = np.concatenate([z["uid"] for z in Z]); us = sorted(set(uid))
                    T.append(f"\n## {m} {p} span {k} set {s}: forks {y.shape[1]} docs {len(us)} stale {Z[0]['stale'].tolist()}  dNLL per future token vs LATEST write (+1 / +4 / +16 / +64 cumulative means)")
                    for i, w in enumerate(W):
                        if w == "latest": continue
                        r = {}
                        for h in (1, 4, 16, 64):
                            q = y[i, :, :h] - y[W.index("latest"), :, :h]; num = np.array([np.nansum(q[uid == u]) for u in us]); den = np.array([np.isfinite(q[uid == u]).sum() for u in us], float); ok = den > 0; r[h] = boot(num[ok], den[ok])
                        J.setdefault(f"{m}/{p}/m{k}", {})[w] = r
                        T.append(f"{w[:26]:26s} " + "  ".join(f"+{h} {r[h][0]:+.4f} [{r[h][1]:+.4f},{r[h][2]:+.4f}]{'*' if r[h][1] * r[h][2] > 0 else ' '}" for h in (1, 4, 16, 64)))
    return J, T


if __name__ == "__main__":
    for e in sys.argv[1].split(","):
        J, T = {"kvf": kvf, "dg": dg}.get(e, lambda: table({"d48": "C8"}.get(e, e), "test" if e.startswith("test") else "dev"))()
        json.dump(J, open(f"analysis/lf_v8/{e}.json", "w"), indent=1); open(f"analysis/lf_v8/{e}.txt", "w").write("\n".join(T) + "\n"); print(e, len(T), "lines")
