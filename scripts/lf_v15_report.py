"""main tables of lf_v15 from graded runs: per checkpoint x task x batch, every arm against Full and against the strong sequential paths of configs/lf_v15/frozen.json.
time = sum of request times (submit to ids) over the same items; ratio CI = paired item bootstrap (10,000). p of the confirmatory test = the largest one-sided bootstrap p over its conditions, Holm over checkpoints x tasks.
python scripts/lf_v15_report.py --tag test --out ../analysis/lf_v15/main.json"""
import argparse, glob, json, os
from collections import defaultdict
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="test"); ap.add_argument("--out", default=""); ap.add_argument("--n", type=int, default=0); ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--tasks", default="math500,gpqa,humaneval"); a = ap.parse_args()
Z = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../configs/lf_v15/frozen.json"))); RAW = os.environ["LF_RAW"]; Q = defaultdict(lambda: defaultdict(list)); wall = defaultdict(float); ids = defaultdict(set); W = defaultdict(list)
for f in sorted(x for g in a.tag.split(",") for x in glob.glob(f"{RAW}/lf_v15/grade/{g}/*/*/*/*.json")):
    d = json.load(open(f)); W[(d["model"], d["task"], d["B"])].append((os.path.basename(f).split("_")[1], d))         # n0 = all items, n60 = the fixed stratified sample
core = lambda m, B: ["full"] + Z["sequential"][m][str(B) if str(B) in Z["sequential"][m] else "8"] + [Z["main"][m]]; TEST = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../configs/lf_v15/tasks.json")))["test"]  # noqa: E731
for (m, t, B), L in W.items():
    if B > 1:                                                                                                        # batches differ between the sample and the full set: never mix them; the full set counts once every core arm has finished it
        done = lambda n: len({r["uid"] for s, d in L if s == "n0" and d["arm"] == n and not d.get("rep") for r in d["rec"]}); full = all(done(n) == len(TEST[t]) for n in core(m, B)); L = [x for x in L if (x[0] == "n0") == (full or not any(s != "n0" for s, _ in L))]  # noqa: E731
    for _, d in L:
        k = (m, t, B, d["arm"]); wall[k] += d["wall"] if not d.get("rep") else 0; ids[k].add(d["arm_id"])
        for r in d["rec"]: Q[k][r["uid"]].append((d.get("rep") or 0, r))
rng = np.random.default_rng(15); rows, P = [], {}


def cmp(X, Y, us, margin=.85):
    """X against Y on items us"""
    c = lambda D, k: np.array([D[u][k] for u in us], float); tx, ty = c(X, "sec"), c(Y, "sec"); n = len(us); I = rng.integers(0, n, (a.boot, n)); rb = tx[I].sum(1) / ty[I].sum(1); da, dt = c(X, "ok") - c(Y, "ok"), c(X, "trunc") - c(Y, "trunc"); ab, tb = da[I].mean(1), dt[I].mean(1)  # noqa: E731
    p = lambda v: float((v.sum() + 1) / (a.boot + 1)); q = lambda v: [float(x) for x in np.quantile(v, [.025, .975])]  # noqa: E731
    return dict(n=n, ratio=float(tx.sum() / ty.sum()), ratio_ci=q(rb), ratio_u95=float(np.quantile(rb, .95)), dacc=float(100 * da.mean()), dacc_ci=[100 * x for x in q(ab)], dacc_l95=float(100 * np.quantile(ab, .05)), dtrunc=float(100 * dt.mean()), dtrunc_ci=[100 * x for x in q(tb)], dtrunc_u95=float(100 * np.quantile(tb, .95)), p_time=p(rb >= margin), p_acc=p(ab <= -.01), p_trunc=p(tb >= .01))


for m, A in Z["arms"].items():
    for t in a.tasks.split(","):
        for B in (1, 2, 4, 8, 16):
            G = {n: {u: v[0][1] for u, v in Q[(m, t, B, n)].items() if v[0][0] == 0} for n in A if (m, t, B, n) in Q}
            if "full" not in G: continue
            us = sorted(set.intersection(*(set(G[n]) for n in core(m, B) if n in G)))                        # items Full, the sequential paths and the main candidate have all finished
            if a.n: us = us[:a.n]
            if not us: continue
            seq = [s for s in Z["sequential"][m][str(B) if str(B) in Z["sequential"][m] else "8"] if s in G]; tot = {n: sum(G[n][u]["sec"] for u in us) for n in seq}; strong = min(seq, key=lambda s: tot[s]) if seq else None
            every = us
            for n, g in G.items():
                us = [u for u in every if u in g]                                                                    # an arm still running is compared on its own finished items
                if not us: continue
                mean = lambda k: float(np.mean([g[u][k] for u in us])); k = sum(g[u]["n"] for u in us); st = [(g[u].get("steps") or 0, g[u].get("miss") or 0) for u in us]  # noqa: E731
                r = dict(model=m, task=t, B=B, arm=n, arm_ids=sorted(ids[(m, t, B, n)]), n=len(us), acc=100 * mean("ok"), loose=100 * mean("loose"), trunc=100 * mean("trunc"), length=mean("n"), ttft=1e3 * mean("ttft"), e2e=mean("sec"), tpot=1e3 * sum(g[u]["sec"] - g[u]["ttft"] for u in us) / max(1, k - len(us)), wall=wall[(m, t, B, n)], miss=sum(x[1] for x in st) / max(1, sum(x[0] for x in st)), strong=strong)
                if n != "full": r["vs_full"] = cmp(g, G["full"], us)
                if n in Z["candidates"][m] and strong: r["vs_seq"] = {s: cmp(g, G[s], us) for s in seq}
                rows.append(r)
                if "vs_seq" in r:
                    vf, vs = r["vs_full"], r["vs_seq"].values(); sv = 1 - max([vf["ratio"]] + [v["ratio"] for v in vs]); r["saving"] = sv; r["point"] = dict(time15=sv >= .15, time20=sv >= .20, acc=vf["dacc"] >= -1, trunc=vf["dtrunc"] <= 1); r["p"] = max([vf["p_time"], vf["p_acc"], vf["p_trunc"]] + [v["p_time"] for v in vs])
                    if B == 1 and n == Z["main"][m]: P[(m, t)] = r
o = sorted(P.values(), key=lambda r: r["p"]); N, c = 4 * 3, 0.
for i, r in enumerate(o): c = max(c, min(1., (N - i) * r["p"])); r["p_holm"] = c
for r in rows:
    print(f"{r['model']:8s} {r['task']:9s} B{r['B']:<2d} {r['arm']:7s} n{r['n']} acc {r['acc']:.1f} trunc {r['trunc']:.1f} len {r['length']:.0f} TTFT {r['ttft']:.0f} TPOT {r['tpot']:.3f} E2E {r['e2e']:.2f}s" + (f" | full {r['vs_full']['ratio']:.3f} dAcc {r['vs_full']['dacc']:+.1f} dTr {r['vs_full']['dtrunc']:+.1f}" if "vs_full" in r else "") + (" | " + " ".join(f"{s} {v['ratio']:.3f} [{v['ratio_ci'][0]:.3f},{v['ratio_ci'][1]:.3f}]" for s, v in r["vs_seq"].items()) + f" | saving {100 * r['saving']:.1f}% {r['point']}" + (f" Holm p {r['p_holm']:.4f}" if "p_holm" in r else "") if "vs_seq" in r else ""))
LS = []                                                                                                              # LoopSpec: each method against the autoregressive run of its own engine, on the items all of them finished
for m in Z["main"]:
    for t in a.tasks.split(","):
        G = {n: {u: v[0][1] for u, v in g.items() if v[0][0] == 0} for (mm, tt, B, n), g in list(Q.items()) if (mm, tt, B) == (m, t, 1) and (n.startswith("LS") or n in ("full", Z["main"][m], "w013", "d013a"))}
        if "LSbase" not in G or "full" not in G: continue
        for sp in [n for n in G if n.startswith("LS") and n != "LSbase"]:
            H = {n: G[n] for n in G if not n.startswith("LS") or n in ("LSbase", sp)}; us = sorted(set.intersection(*(set(H[n]) for n in ("full", Z["main"][m], "LSbase", sp)))); H = {n: g for n, g in H.items() if set(us) <= set(g)}   # an arm still running is left out, it does not shrink the item set
            if not us: continue
            tpot = lambda g: 1e3 * sum(g[u]["sec"] for u in us) / sum(g[u]["n"] for u in us); r = dict(model=m, task=t, mode=sp, n=len(us), ms_per_token={n: tpot(g) for n, g in H.items()}, acc={n: 100 * float(np.mean([g[u]["ok"] for u in us])) for n, g in H.items()})  # noqa: E731
            r[sp + "/LSbase"] = cmp(H[sp], H["LSbase"], us); r["LSbase/full"] = cmp(H["LSbase"], H["full"], us)
            for n in H:
                if n != "full" and not n.startswith("LS"): r[n + "/full"] = cmp(H[n], H["full"], us); r[n + "/" + sp] = cmp(H[n], H[sp], us)
            LS.append(r); print(f"LoopSpec {m} {t} {sp} n{len(us)} " + " ".join(f"{k} {v['ratio']:.3f} [{v['ratio_ci'][0]:.3f},{v['ratio_ci'][1]:.3f}]" for k, v in r.items() if isinstance(v, dict) and "ratio" in v) + " | ms/token " + " ".join(f"{k} {v:.2f}" for k, v in r["ms_per_token"].items()))
if a.out: os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(dict(rows=rows, loopspec=LS), open(a.out, "w"), indent=1)
