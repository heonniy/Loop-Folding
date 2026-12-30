"""accuracy, length and time of V16 runs (fixed MATH grader), paired against Full.  python scripts/lf_v16_grade.py --tag dev0 [--role dev_b --out f.json]"""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); from transformers import AutoTokenizer
from loopfold import lf_v15_tasks as T; from loopfold.registry import MODELS
ap = argparse.ArgumentParser(); A = ap.add_argument
for k, d in (("tag", None), ("role", "dev_b"), ("models", "ouro14t,ouro26t,huginn,dory"), ("out", "")): A("--" + k, default=d)
a = ap.parse_args(); RAW = os.environ["LF_RAW"]; I = T.load("math500" if a.role == "test" else "mathdev"); res = []
assert T.grade_text(dict(kind="math", answer="7"), "so the answer is \\boxed{7}")["status"] == "correct" and T.grade_text(dict(kind="math", answer="7"), "so the answer is \\boxed{8}")["status"] != "correct" and T.grade_text(dict(kind="math", answer="7"), "")["status"] != "correct", "grader"
for m in a.models.split(","):
    F = {}
    for f in sorted(glob.glob(f"{RAW}/lf_v16/gen/{a.tag}/{m}/{a.role}/*.json")): d = json.load(open(f)); F.setdefault((d["arm"], d["B"], d["n"], d["rep"], d["arm_id"]), []).append(d)
    if not F: continue
    tok = AutoTokenizer.from_pretrained(MODELS[m].path(), trust_remote_code=True); Q = {}
    for key, ds in F.items():
        nm, B, n, rep, _ = key; k = max(int(d["shard"].split("/")[1]) for d in ds); ds = [d for d in ds if int(d["shard"].split("/")[1]) == k]
        q = {r["uid"]: dict(ok=r["reason"] != "len" and T.grade_text(I[r["uid"]], tok.decode(r["tokens"], skip_special_tokens=True))["status"] == "correct" , len=len(r["tokens"]), trunc=r["reason"] == "len", sec=r["sec"], ttft=r["ttft"]) for d in ds for g in d["groups"] for r in g["rec"]}; gw = {tuple(r["uid"] for r in g["rec"]): g["wall"] for d in ds for g in d["groups"]}; Q[(nm, B, n, rep, key[4])] = (q, gw, len(ds) == k)
    for (nm, B, n, rep, i), (q, gw, full) in Q.items():
        r = dict(model=m, arm=nm, B=B, rep=rep, id=i, n=len(q), complete=full, acc=100 * np.mean([x["ok"] for x in q.values()]), trunc=100 * np.mean([x["trunc"] for x in q.values()]), length=np.mean([x["len"] for x in q.values()]), wall=sum(gw.values()), p50=np.median([x["sec"] for x in q.values()]), p95=np.quantile([x["sec"] for x in q.values()], .95), ttft=1e3 * np.median([x["ttft"] for x in q.values()]), tpot=1e3 * sum(gw.values()) / sum(x["len"] for x in q.values()) * (1 if B == 1 else 1))
        ref = next((v for k_, v in Q.items() if k_[0] == "full_depth" and k_[1:4] == (B, n, rep)), None)
        if ref and nm != "full_depth":
            gs = [g for g in gw if g in ref[1]]; rng = np.random.default_rng(16); ix = rng.integers(0, len(gs), (10000, len(gs))); t, f = np.array([gw[g] for g in gs]), np.array([ref[1][g] for g in gs]); ac = np.array([sum(q[u]["ok"] - ref[0][u]["ok"] for u in g) for g in gs], float); c = np.array([len(g) for g in gs]); sv = 100 * (1 - t[ix].sum(1) / f[ix].sum(1)); da = 100 * ac[ix].sum(1) / c[ix].sum(1)
            r.update(pairs=int(c.sum()), save=100 * (1 - t.sum() / f.sum()), save_ci=np.quantile(sv, [.025, .975]).tolist(), dacc=100 * ac.sum() / c.sum(), dacc_ci=np.quantile(da, [.025, .975]).tolist())
        res.append(r); print(f"{m:8s} {nm:18s} B{B} n={r['n']:3d} acc {r['acc']:.1f} trunc {r['trunc']:.1f} len {r['length']:.0f} wall {r['wall']:.0f}s" + (f" | vs Full: time {-r['save']:+.1f}% {[round(-x, 1) for x in r['save_ci'][::-1]]} acc {r['dacc']:+.1f} {[round(x, 1) for x in r['dacc_ci']]}" if "save" in r else "") + ("" if full else "  (shards missing)"), flush=True)
if a.out: json.dump(res, open(a.out, "w"), indent=1)
