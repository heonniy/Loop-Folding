"""development table and the frozen rule for the strong sequential path: three development tasks with equal weight, accuracy >= Full - 1 point, truncation <= Full + 1 point, the fastest one by fixed-length B1 / B8 time; no candidate = Full stays.
python scripts/lf_v15_select.py --tag dev --time fixdev"""
import argparse, glob, json, os, statistics as st
from collections import defaultdict
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="dev"); ap.add_argument("--time", default="fixdev"); ap.add_argument("--out", default=""); a = ap.parse_args(); RAW = os.environ["LF_RAW"]; Q = defaultdict(dict); TM = defaultdict(list)
for f in glob.glob(f"{RAW}/lf_v15/grade/{a.tag}/*/*/*/*.json"):
    d = json.load(open(f))
    for r in d["rec"]: Q[(d["model"], d["arm"], d["task"])][r["uid"]] = r
for f in glob.glob(f"{RAW}/lf_v15/{a.time}/*.json"):
    for r in json.load(open(f)): TM[(r["model"], r["arm"], r["B"], r["ctx"])].append(r["tpot"])
SEQ = lambda n: n[0] == "p" or n.startswith(("mix", "last", "first"))  # noqa: E731
out = {}
for m in ("ouro14t", "ouro26t", "huginn", "dory"):
    arms = sorted({k[1] for k in Q if k[0] == m}); tasks = [t for t in ("mathdev", "scidev", "codedev") if (m, "full", t) in Q]; res = {}
    for n in ["full"] + [x for x in arms if x != "full"]:
        row, ok = [], True
        for t in tasks:
            F, X = Q[(m, "full", t)], Q.get((m, n, t), {}); us = [u for u in F if u in X]
            if len(us) < len(F): ok = False
            if us: g = lambda D, k: 100 * sum(D[u][k] for u in us) / len(us); row.append((t, len(us), g(X, "ok"), g(X, "ok") - g(F, "ok"), g(X, "trunc") - g(F, "trunc"), g(X, "n") / g(F, "n")))  # noqa: E731
        if not row: continue
        da, dt = st.mean(r[3] for r in row), st.mean(r[4] for r in row); tm = {B: (st.median(v) if (v := TM.get((m, n, B, 2048))) else None) for B in (1, 8)}; res[n] = dict(complete=ok and len(row) == 3, dacc=da, dtrunc=dt, passed=da >= -1 and dt <= 1, tpot=tm, tasks=row)
        print(f"{m:8s} {n:8s} dAcc {da:+6.2f} dTrunc {dt:+6.2f} {'pass' if res[n]['passed'] else 'FAIL'}{'' if res[n]['complete'] else ' (incomplete)'} TPOT B1 {tm[1] and round(tm[1], 3)} B8 {tm[8] and round(tm[8], 3)} | " + " ".join(f"{t[:4]} n{k} {q:.1f} ({d:+.1f}, {e:+.1f}) len {l:.2f}" for t, k, q, d, e, l in row))
    pick = {B: min((n for n in res if SEQ(n) and res[n]["passed"] and res[n]["complete"] and res[n]["tpot"][B]), key=lambda n: res[n]["tpot"][B], default="full") for B in (1, 8)}; print(m, "selected sequential", pick); out[m] = dict(select=pick, rows=res)
if a.out: json.dump(out, open(a.out, "w"), indent=1)
