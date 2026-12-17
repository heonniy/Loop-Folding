"""Join the Phase 4 frozen test quality with isolated latency and mark Pareto points (PPL change vs ms/token) per model, batch, context.
python analysis/lf_v2_pareto.py [--raw $LF_RAW/lf_v2/bench2]  -> results/lf_v2/phase4/{bench,pareto}.json, prints the tables
Quality does not depend on the timed batch / context: it is the test2 value (teacher-forced, N=256, 128 documents)."""
import argparse
import glob
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "lf_v2", "phase4")
ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")) + "/lf_v2/bench2")
a = ap.parse_args()
F = json.load(open(os.path.join(R, "../../../configs/lf_v2/finalists/phase4.json")))
Q = {(r["model"], r["sched"], r["arm"]): r for r in json.load(open(f"{R}/test2.json")) if r.get("panel", "all") == "all"}
T = {(r["model"], r["arm"]): r for r in json.load(open(f"{R}/paths_test.json")) if r["kind"] == "path"} if os.path.exists(f"{R}/paths_test.json") else {}
PATH = {"ouro14t": {"nat1": "s0", "nat2": "s03", "nat3": "s023"}, "ouro26t": {"nat1": "s0", "nat2": "s03", "nat3": "s013"}, "dory": {"nat1": "s3", "nat2": "s13", "nat3": "s023"}}
rows = []
for f in sorted(glob.glob(f"{a.raw}/*.json")):
    g = os.path.basename(f)[:-5].split("_", 1)[1]
    rows += [{**r, "group": g} for r in json.load(open(f))["rows"]]
json.dump(rows, open(f"{R}/bench.json", "w"), indent=1)
out = []
for m in F:
    if m[0] == "_":
        continue
    for B, ctx in sorted({(r["B"], r["ctx"]) for r in rows if r["model"] == m and "ms_med" in r}):
        C, nat = [], {}
        for r in rows:
            if (r["model"], r["B"], r["ctx"]) == (m, B, ctx) and "ms_med" in r and r["item"] == "native":
                nat[r["group"]] = r["ms_med"]
        seen = set()
        for r in rows:
            if (r["model"], r["B"], r["ctx"]) != (m, B, ctx) or "ms_med" not in r or r["item"] in seen:
                continue
            it = r["item"]
            seen.add(it)
            if it == "native":
                q = {"kl": 0.0, "relppl": 1.0, "mm": 0.0}
            elif it.startswith("nat"):
                q = Q.get((m, f"s{32 - int(it[3:])}/1:1+", "stale")) if m == "huginn" else T.get((m, PATH[m][it]))
            else:
                sn, arm = it.rsplit("_", 1) if "_" in it else (it, "stale")
                q = Q.get((m, F[m]["scheds"][sn][0], arm))
            if q is None:
                print("no quality for", m, it)
                continue
            C.append({"model": m, "B": B, "ctx": ctx, "item": it, "ms": r["ms_med"], "p95": r["ms_p95"], "speedup": nat[r["group"]] / r["ms_med"], "ppl_pct": 100 * (q["relppl"] - 1), "kl": q["kl"], "top1": 100 * (1 - q["mm"]), "parity": r.get("kv_parity")})
        for c in C:  # dominated: some point at least as fast and lower KL
            c["pareto"] = not any(d["speedup"] >= c["speedup"] and d["kl"] < c["kl"] for d in C if d is not c)
        out += C
        print(f"\n## {m} B{B} ctx{ctx} native {min(nat.values()):.2f} ms")
        for c in sorted(C, key=lambda c: c["ms"]):
            print(f"  {'*' if c['pareto'] else ' '} {c['item']:14s} {c['ms']:6.2f} ms p95 {c['p95']:6.2f} x{c['speedup']:.2f}  PPL {c['ppl_pct']:+.2f}%  KL {c['kl']:.2e}  top-1 {c['top1']:.1f}%" + (f"  parity {c['parity']:.1e}" if c["parity"] is not None else ""))
json.dump(out, open(f"{R}/pareto.json", "w"), indent=1)
print("\n## fastest within a PPL budget")
for m in F:
    for B, ctx in sorted({(c["B"], c["ctx"]) for c in out if c["model"] == m}):
        s = []
        for lim in (1, 3, 5):
            ok = [c for c in out if (c["model"], c["B"], c["ctx"]) == (m, B, ctx) and c["ppl_pct"] <= lim]
            b = max(ok, key=lambda c: c["speedup"])
            s.append(f"<={lim}%: {b['item']} x{b['speedup']:.2f} ({b['ppl_pct']:+.2f}%)")
        print(f"{m:8s} B{B:<2d} ctx{ctx:<4d} " + " | ".join(s))
