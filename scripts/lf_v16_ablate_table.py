"""P / H / K switched on and off, dev_b (128 questions), one model.  P+H+K is the development run whose settings equal the frozen ones; everything else comes from --tag abl.
python scripts/lf_v16_ablate_table.py --model ouro14t --out f.json     differences are paired by question, 10,000 bootstrap draws; TPOT = decode only"""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); from transformers import AutoTokenizer
from loopfold import lf_v15_tasks as T; from loopfold.registry import MODELS
import math_verify  # noqa: F401
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--model"); A("--out", default=""); a = ap.parse_args(); RAW = os.environ["LF_RAW"]; m = a.model; I = T.load("mathdev"); tok = AutoTokenizer.from_pretrained(MODELS[m].path(), trust_remote_code=True)
F = json.load(open("configs/lf_v16/frozen_arms.json"))[m]["ours"]; AB = json.load(open("configs/lf_v16/ablate.json"))[m]; Q, src = {}, {}
for f in sorted(glob.glob(f"{RAW}/lf_v16/gen/*/{m}/dev_b/*.json")):
    d = json.load(open(f)); n, tag = d["arm"], f.split("/gen/")[1].split("/")[0]
    if d["B"] != 1: continue
    if tag == "abl" and n in AB: assert d["cfg"] == AB[n], (f, "not the ablation settings")
    elif d["cfg"] == F: n = "ab_PHK"
    elif n in ("full_depth", "naive_parallel") and tag == "dev": pass
    else: continue
    if src.setdefault(n, (tag, d["arm_id"], d["arm"])) != (tag, d["arm_id"], d["arm"]): continue        # one run per arm: the first
    for g in d["groups"]:
        r = g["rec"][0]; q = Q.setdefault(n, {}); ok = T.grade_text(I[r["uid"]], tok.decode(r["tokens"], skip_special_tokens=True))["status"] == "correct" and r["reason"] != "len"
        assert r["uid"] not in q, (f, r["uid"], "twice"); q[r["uid"]] = (ok, len(r["tokens"]), r["sec"], r["ttft"], r["reason"] == "len")
N = ["full_depth", "naive_parallel"] + ["ab_" + x for x in ("none", "P", "H", "K", "PH", "PK", "HK", "PHK")]; bad = {x: len(Q.get(x, {})) for x in N if len(Q.get(x, {})) != 128}; assert not bad, bad
u = sorted(Q["ab_none"]); assert all(set(Q[x]) == set(u) for x in N); ix = np.random.default_rng(16).integers(0, 128, (10000, 128)); col = lambda x, k: np.array([float(Q[x][i][k]) for i in u]); out = []  # noqa: E731
for x in N:
    n = col(x, 1); r = dict(model=m, arm=x, acc=100 * col(x, 0).mean(), tokens=n.mean(), trunc=100 * col(x, 4).mean(), tpot_ms=1e3 * (col(x, 2) - col(x, 3)).sum() / (n - 1).sum(), src=src[x][0])
    for b in ("ab_none", "ab_PHK"): c = 100 * (col(x, 0) - col(b, 0)); r["vs_" + b[3:]] = [c.mean(), *np.quantile(c[ix].mean(1), [.025, .975]).tolist(), int((c > 0).sum()), int((c < 0).sum())]
    out.append(r); print(f"{m:8s} {x:15s} acc {r['acc']:.1f}  vs none {r['vs_none'][0]:+.1f} [{r['vs_none'][1]:.1f}, {r['vs_none'][2]:.1f}]  vs PHK {r['vs_PHK'][0]:+.1f} [{r['vs_PHK'][1]:.1f}, {r['vs_PHK'][2]:.1f}]  tokens {r['tokens']:.0f} trunc {r['trunc']:.1f} tpot {r['tpot_ms']:.2f} {r['src']}")
if a.out: json.dump(out, open(a.out, "w"), indent=1)
