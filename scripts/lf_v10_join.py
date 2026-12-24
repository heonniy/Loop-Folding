"""lf_v10 quality + latency join (CPU). python scripts/lf_v10_join.py <val|test> <bench tag> -> analysis/lf_v10/join_<wave>.{json,txt}
Joined only by the exact arm string. Paired document bootstrap 5000. Latency = median over independent processes, lo / hi = their range.
Sequential neighbours: matched = p50 within 2%; otherwise the slowest faster and the fastest slower sequential arm are both listed."""
import glob, json, sys
import numpy as np
from lf_v10_agg import RAW, _I, boot, col, load, star
from lf_v10_jobs import M, control
w, tag = sys.argv[1], sys.argv[2]; role = {"val": "validation", "test": "test"}[w]; J, T = {}, []
SEQ = lambda n: n in ("seq", "p03", "p013") or n.startswith("mix")  # noqa


def pval(num, den):   # two-sided bootstrap p of the ratio, never below 1 / 5000
    boot(num, den); ix = _I[len(num)]; v = num[ix].sum(1) / den[ix].sum(1); return float(max(2 * min((v >= 0).mean(), (v <= 0).mean()), 1 / len(v)))


for m in M:
    C = json.load(open(f"configs/lf_v10/{ {'val': 'val', 'test': 'freeze'}[w] }.json"))["models"][m]; A = C["arms"]; ms = {}; nat = {}
    for f in sorted(glob.glob(f"{RAW}/bench/{tag}_r*_{m}.json")):
        for r in json.load(open(f)):
            if "p50" not in r: continue
            k = f"B{r['B']}/ctx{r['ctx']}"
            if r["item"] == "nat": nat.setdefault(k, []).append(r); continue
            assert r.get("arm", A[r["item"]]).partition("=")[2] in ("", A[r["item"]]), r["item"]; ms.setdefault(r["item"], {}).setdefault(k, []).append(r)
    st = lambda q: dict(p50=float(np.median([r["p50"] for r in q])), p95=float(np.median([r["p95"] for r in q])), lo=min(r["p50"] for r in q), hi=max(r["p50"] for r in q), tok_s=float(np.median([r["tok_s"] for r in q])), peak=max(r.get("peak", 0) for r in q), state=max(r.get("state_bytes", 0) for r in q), runs=len(q))  # noqa
    ms = {n: {k: st(q) for k, q in v.items()} for n, v in ms.items()}; J[m] = dict(ms=ms, nat={k: st(q) for k, q in nat.items()}, near={}, q={}, effects={}, holm={})
    for n in ms:
        if SEQ(n): continue
        for k, v in ms[n].items():
            c = {s: ms[s][k]["p50"] for s in ms if SEQ(s) and k in ms[s]}; eq = [s for s in c if abs(c[s] / v["p50"] - 1) <= .02]; lo = [s for s in c if c[s] < v["p50"]]; hi = [s for s in c if c[s] >= v["p50"]]
            J[m]["near"].setdefault(n, {})[k] = dict(matched=eq, below=max(lo, key=c.get) if lo else None, above=min(hi, key=c.get) if hi else None)
    for p in ("nat", "sol"):
        L = {n[:-4]: o for n, o in load([w], m, p, role).items()}; us = sorted(set.intersection(*(set(o) for o in L.values()))); assert all(len(o) == len(us) for o in L.values()) and set(L) == set(A), (m, p)
        den = col(L["base"], us, "n"); X = {n: col(o, us, "dnll") for n, o in L.items()}; T.append(f"\n## {m} {p} {role}: docs {len(us)} tokens {int(den.sum())}"); Q = J[m]["q"][p] = {}; sq = [n for n in X if SEQ(n)]
        for n in sorted(X, key=lambda n: (not SEQ(n), n)):
            c = control(n + "_own", {k + "_own": 1 for k in X}); c = c[0][:-4] if c else None
            Q[n] = dict(ppl=boot(X[n], den, np.exp), vsB=boot(X[n] - X["base"], den), ctrl=c, vs=boot(X[n] - X[c], den) if c else None, seq={} if n in sq else {s: boot(X[n] - X[s], den) for s in sq}, v8=boot(X[n] - X["v8"], den), off=boot(X[n] - X["off"], den))
            t = ms.get(n, {}); T.append(f"{n:6s} PPLx {Q[n]['ppl'][0]:.4f} [{Q[n]['ppl'][1]:.4f},{Q[n]['ppl'][2]:.4f}] vs B {star(Q[n]['vsB'])}" + (f" vs {c} {star(Q[n]['vs'])}" if c and c != "base" else "") + " ms " + " ".join(f"{k}:{v['p50']:.2f}" for k, v in t.items()))
        Y = {("000" if n == "base" else n[1:]): X[n] for n in X if n == "base" or n[0] == "x"}
        assert len(Y) == 8; sg = lambda b, S: np.prod([1 if b["PHK".index(c)] == "1" else -1 for c in S])  # noqa
        for S in ("P", "H", "K", "PH", "PK", "HK", "PHK"):
            e = sum(sg(b, S) * y for b, y in Y.items()) / 4; J[m]["effects"].setdefault(S, {})[p] = boot(e, den); T.append(f"effect {S:4s} {star(J[m]['effects'][S][p])}")
        for b, ax in (("x100", "P"), ("x010", "H"), ("x001", "KV")): J[m]["holm"][f"{ax}/{p}"] = dict(p=pval(X[b] - X["base"], den) if np.abs(X[b] - X["base"]).max() else 1., d=Q[b]["vsB"][0])
        for k in ("C1-C0", "C2-C1"):
            for a, b in ((("kP", "cP"), ("kH", "cH"), ("kK", "cK"), ("kPHK", "cPHK")) if k == "C1-C0" else (("x100", "kP"), ("x010", "kH"), ("x001", "kK"), ("x111", "kPHK"))): J[m].setdefault(k, {}).setdefault(a, {})[p] = boot(X[a] - X[b], den); T.append(f"{k} {a}-{b} {star(J[m][k][a][p])}")
    H = J[m]["holm"]; go = True
    for i, k in enumerate(sorted(H, key=lambda k: H[k]["p"])): go = go and H[k]["p"] <= .05 / (6 - i); H[k]["rejected"] = bool(go)
    J[m]["axis_claim"] = {ax: all(H[f"{ax}/{p}"]["rejected"] and H[f"{ax}/{p}"]["d"] < 0 for p in ("nat", "sol")) for ax in ("P", "H", "KV")}; T.append(f"\n{m} Holm {H}\n{m} axis claims {J[m]['axis_claim']}\n{m} sequential neighbours " + json.dumps(J[m]["near"]))
json.dump(J, open(f"analysis/lf_v10/join_{w}.json", "w"), indent=1); open(f"analysis/lf_v10/join_{w}.txt", "w").write("\n".join(T) + "\n"); print("\n".join(T))
