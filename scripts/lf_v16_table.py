"""main table of V16 from saved runs (separate from the frozen grader; same grading function).  Every cell must be complete.
python scripts/lf_v16_table.py --tag main --role test --n 500 --models dory --out t_dory.json      (--ours NAME for dev arms; --partial prints what is there)
time = wall of all requests; TPOT = (request time - time to first token) / (tokens - 1), decode only; differences are paired by question, 10,000 bootstrap draws."""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); from transformers import AutoTokenizer
from loopfold import lf_v15_tasks as T; from loopfold.registry import MODELS
ap = argparse.ArgumentParser(); A = ap.add_argument
for k, d in (("tag", "main"), ("role", "test"), ("models", "ouro14t,ouro26t,huginn,dory"), ("ours", "ours"), ("out", "")): A("--" + k, default=d)
A("--n", type=int, default=500); A("--partial", action="store_true"); a = ap.parse_args(); RAW = os.environ["LF_RAW"]; I = T.load("math500" if a.role == "test" else "mathdev"); out = []
import math_verify  # noqa: E402,F401  (grading would silently fall back to string comparison without it)
assert T.grade_text(dict(kind="math", answer="\\sqrt{12}"), "so \\boxed{2\\sqrt{3}}")["status"] == "correct" and T.grade_text(dict(kind="math", answer="\\sqrt{12}"), "so \\boxed{3\\sqrt{2}}")["status"] == "incorrect"
ARMS = ["full_depth", "depth_reduction", "naive_parallel", a.ours]
for m in a.models.split(","):
    tok = AutoTokenizer.from_pretrained(MODELS[m].path(), trust_remote_code=True); Q = {}; ids = {}; dev = {}
    for f in sorted(glob.glob(f"{RAW}/lf_v16/gen/{a.tag}/{m}/{a.role}/*.json")):
        d = json.load(open(f))
        if d["arm"] not in ARMS: continue
        ids.setdefault(d["arm"], set()).add(d["arm_id"]); dev.setdefault(d["shard"], set()).add(d.get("device")); assert "error" not in (d["trace"] or {}), (f, d["trace"])
        for g in d["groups"]:
            assert len(g["rec"]) == 1; r = g["rec"][0]; s = T.grade_text(I[r["uid"]], tok.decode(r["tokens"], skip_special_tokens=True))["status"]; q = Q.setdefault(d["arm"], {}); assert r["uid"] not in q, (f, r["uid"], "twice")
            q[r["uid"]] = dict(ok=s == "correct" and r["reason"] != "len", bad=s == "invalid", trunc=r["reason"] == "len", n=len(r["tokens"]), wall=g["wall"], sec=r["sec"], ttft=r["ttft"], order=g["order"])
    assert all(len(v) == 1 for v in ids.values()), ids; assert all(len(v) == 1 for v in dev.values()), ("a shard ran on two devices", dev); u = sorted(set.intersection(*[set(Q.get(x, {})) for x in ARMS]))
    if not a.partial: assert all(len(Q[x]) == a.n for x in ARMS) and len(u) == a.n, {x: len(Q.get(x, {})) for x in ARMS}
    if not u: continue
    col = lambda x, k: np.array([float(Q[x][i][k]) for i in u]); ix = np.random.default_rng(16).integers(0, len(u), (10000, len(u)))
    def pair(x, y):          # x against y on the same questions
        w, v, c = col(x, "wall"), col(y, "wall"), 100 * (col(x, "ok") - col(y, "ok")); return dict(time=100 * (w.sum() / v.sum() - 1), time_ci=np.quantile(100 * (w[ix].sum(1) / v[ix].sum(1) - 1), [.025, .975]).tolist(), acc=c.mean(), acc_ci=np.quantile(c[ix].mean(1), [.025, .975]).tolist(), only_x=int((c > 0).sum()), only_y=int((c < 0).sum()))
    for x in ARMS:
        n, sec, tt = col(x, "n"), col(x, "sec"), col(x, "ttft"); k = n > 1
        r = dict(model=m, method="ours" if x == a.ours else x, n=len(u), acc=100 * col(x, "ok").mean(), invalid=int(col(x, "bad").sum()), trunc=100 * col(x, "trunc").mean(), tokens=n.mean(), wall=col(x, "wall").sum(), p50=np.median(sec), p95=np.quantile(sec, .95), ttft_ms=1e3 * np.median(tt), tpot_ms=1e3 * (sec - tt)[k].sum() / (n - 1)[k].sum(), order=np.bincount(col(x, "order").astype(int), minlength=4).tolist(), vs={y: pair(x, y) for y in ARMS if y != x and (y == "full_depth" or x == a.ours)})
        out.append(r); print(f"{m:8s} {r['method']:16s} n={r['n']} acc {r['acc']:.1f} invalid {r['invalid']} trunc {r['trunc']:.1f} tokens {r['tokens']:.0f} wall {r['wall']:.0f}s p50 {r['p50']:.1f} p95 {r['p95']:.1f} ttft {r['ttft_ms']:.0f}ms tpot {r['tpot_ms']:.2f}ms order {r['order']}" + "".join(f"\n{'':26s}vs {y}: time {p['time']:+.1f}% {[round(z, 1) for z in p['time_ci']]} acc {p['acc']:+.1f} {[round(z, 1) for z in p['acc_ci']]} ({p['only_x']} / {p['only_y']})" for y, p in r["vs"].items()), flush=True)
if a.out: json.dump(out, open(a.out, "w"), indent=1)
