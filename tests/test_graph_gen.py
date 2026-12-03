"""CUDA-graph decoding must reproduce eager decoding (same tokens; logits within bf16 noise)."""
import json, os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS
from loopfold.engine import Engine, load_native
from loopfold.generate import generate_greedy, stop_ids
from loopfold.data import load, build_prompt, stable_int
key, out = sys.argv[1], sys.argv[2]
spec = MODELS[key]
m, tok = load_native(spec)
items = load("gsmp")[:6] + load("mmlupro")[:2]
jobs = [(it["uid"], build_prompt(tok, it, spec.family)) for it in items]
stops = stop_ids(tok)
eng = Engine(spec, m, B=4, T=3072, D=spec.d_ref)
seed = (lambda k: stable_int(k)) if spec.family == "huginn" else None
import time
t0 = time.time(); a = generate_greedy(eng, jobs, spec.d_ref, 768, stops, seed_fn=seed); ta = time.time() - t0
t0 = time.time(); b = generate_greedy(eng, jobs, spec.d_ref, 768, stops, seed_fn=seed, graphs=True); tb = time.time() - t0
rows = []
for k, _ in jobs:
    x, y = a[k]["tokens"], b[k]["tokens"]
    n = min(len(x), len(y)); fd = next((j for j in range(n) if x[j] != y[j]), None)
    rows.append({"uid": k, "identical": x == y, "first_div": fd, "n": [len(x), len(y)]})
r = {"model": key, "eager_sec": ta, "graph_sec": tb, "rows": rows,
     "n_identical": sum(r["identical"] for r in rows), "n": len(rows)}
print(json.dumps(r)); json.dump(r, open(out, "w"), indent=1)
