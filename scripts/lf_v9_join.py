"""lf_v9 factorial effects + quality/latency join (CPU). python scripts/lf_v9_join.py <wave C8|test> <bench tag> -> analysis/lf_v9/join_<wave>.{json,txt}
Quality and latency are joined ONLY by arm_id. Every x arm is compared with base, with every sequential schedule in the same job, and the
time-matched sequential (largest number of calls whose measured p50 is <= the arm's p50, per batch size) is named explicitly."""
import glob, json, os, sys
import numpy as np
from lf_v9_agg import RAW, boot, col, load
from lf_v9_jobs import M
w, tag = sys.argv[1], sys.argv[2]; role = "test" if w.startswith("test") else "dev"; J, T = {}, []
SEQN = lambda n: n.split("_")[0] in ("p03", "p013", "seq") or n.startswith("t4s") or n.startswith(("mix8_", "mix12_", "mix13_", "mix16_", "mix20_"))  # noqa
fam = lambda n: "t4" if n.startswith("t4") else ""  # noqa
fb = lambda n: "t4base_own" if n.startswith("t4") else "base_own"  # noqa
bit = lambda n: "000" if n == "base_own" else n[1:4]  # P,H,K  # noqa
for m in M:
    B = {}
    for f in sorted(glob.glob(f"{RAW}/bench/{tag}_{m}.json") + glob.glob(f"{RAW}/bench/{tag}_r*_{m}.json")):   # independent processes: median
        for r in json.load(open(f)):
            if "ms" in r and "arm_id" in r: B.setdefault(r["arm_id"], {}).setdefault((r["B"], r["ctx"]), []).append(r)
    B = {i: {k: dict(p50=float(np.median([r["p50"] for r in q])), p95=float(np.median([r["p95"] for r in q])), lo=min(r["p50"] for r in q), hi=max(r["p50"] for r in q), runs=len(q), peak=max(r["peak"] for r in q)) for k, q in v.items()} for i, v in B.items()}
    for p in ("nat", "sol"):
        L = load([w], m, p, role)
        if not L: continue
        ids = {}
        for f in glob.glob(f"{RAW}/{w}/{m}/{p}_{role}/*/config_*.json"): ids.update(json.load(open(f))["arm_ids"])
        us = sorted(set.intersection(*(set(o) for o in L.values()))); den = col(L["base_own"], us, "n"); X = {n: col(o, us, "dnll") for n, o in L.items()}
        assert all(len(o) == len(us) for o in L.values()), "arms on different documents"
        T.append(f"\n## {m} {p} {role}: docs {len(us)} tokens {int(den.sum())}"); R = J.setdefault(f"{m}/{p}", {})
        sq = [n for n in X if SEQN(n)]; keys = sorted({k for v in B.values() for k in v})
        ms = lambda n, k: B.get(ids.get(n), {}).get(k, {}).get("p50")  # noqa
        for n in sorted(X, key=lambda n: (not SEQN(n), n)):
            r = dict(arm_id=ids[n], ppl=boot(X[n], den, np.exp), vs={c: boot(X[n] - X[c], den) for c in ([fb(n)] + [q for q in ("v8_own", "plain_own") if q in X and fam(n) == ""] + [q for q in sq if fam(q) == fam(n)] if n not in sq else []) if c != n}, ms={f"B{k[0]}/ctx{k[1]}": ms(n, k) for k in keys}, p95={f"B{k[0]}/ctx{k[1]}": B.get(ids[n], {}).get(k, {}).get("p95") for k in keys}, matched={}, bench={f"B{k[0]}/ctx{k[1]}": v for k, v in B.get(ids[n], {}).items()})
            for k in keys:
                t = ms(n, k); c = [q for q in sq if fam(q) == fam(n) and t and ms(q, k) and ms(q, k) <= t * 1.02]
                if n not in sq and c: r["matched"][f"B{k[0]}/ctx{k[1]}"] = max(c, key=lambda q: ms(q, k))
            R[n] = r; s = f"{n:11s} PPLx {r['ppl'][0]:.4f} [{r['ppl'][1]:.4f},{r['ppl'][2]:.4f}] ms " + " ".join(f"{k}:{v:.2f}" if v else f"{k}:-" for k, v in r["ms"].items())
            for c in [fb(n)] + [q for q in ("v8_own", "plain_own") if q in X] + [q for q in ("p03_own", "mix8_own", "seq_own", "t4s16_own") if q in sq] + sorted(set(r["matched"].values())):
                if c in r["vs"] and f" {c[:-4]}:" not in s: q = r["vs"][c]; s += f" | {c[:-4]}: {q[0]:+.4f} [{q[1]:+.4f},{q[2]:+.4f}]{'*' if q[1] * q[2] > 0 else ''}"
            T.append(s + (f" | matched {r['matched']}" if r["matched"] else ""))
        Y = {bit(n): X[n] for n in X if n == "base_own" or n[0] == "x"}
        if len(Y) == 8:   # factorial contrasts on the dNLL scale (negative = improvement / synergy)
            sg = lambda b, S: np.prod([1 if b["PHK".index(c)] == "1" else -1 for c in S])  # noqa
            for S in ("P", "H", "K", "PH", "PK", "HK", "PHK"):
                e = sum(sg(b, S) * y for b, y in Y.items()) / 4; q = boot(e, den); R["effect_" + S] = q; T.append(f"effect {S:4s} {q[0]:+.4f} [{q[1]:+.4f},{q[2]:+.4f}]{'*' if q[1] * q[2] > 0 else ''}")
json.dump(J, open(f"analysis/lf_v9/join_{w}.json", "w"), indent=1); open(f"analysis/lf_v9/join_{w}.txt", "w").write("\n".join(T) + "\n"); print("\n".join(T))
