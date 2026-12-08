"""E0-1 fixed-depth greedy generation + grading for one (model, depth) over selected datasets/splits.
Resumable: items already present in the output JSONL are skipped. Raw outputs stay under LF_RAW.

python scripts/run_gen.py --model ouro14t --depth 4 --sets smallmath:discovery,gsmp:discovery --max_new 4096 \
    --B 16 --T 6144 --tag pilot
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.engine import Engine, load_native  # noqa: E402
from loopfold.generate import generate_greedy, stop_ids  # noqa: E402
from loopfold.data import load, build_prompt, stable_int  # noqa: E402
from loopfold.grading import grade  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--depth", type=int, required=True)
ap.add_argument("--sets", required=True, help="ds:split[:limit],...")
ap.add_argument("--max_new", type=int, default=4096)
ap.add_argument("--B", type=int, default=16)
ap.add_argument("--T", type=int, default=6144)
ap.add_argument("--tag", default="pilot")
ap.add_argument("--kv_budget_gb", type=float, default=100.0)
ap.add_argument("--eager", action="store_true", help="disable CUDA-graph decode (validated identical)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--uids_file", default=None, help="restrict to these uids (one per line), e.g. cap-sensitivity subset")
ap.add_argument("--reverse", action="store_true", help="process this shard's queue from the end; skip uids "
                "finished by any other worker (checked at every refill)")
ap.add_argument("--shard", default="0/1", help="k/n: this process handles uids with stable_int(uid) % n == k")
ap.add_argument("--sdpa", default="default", choices=["default", "math", "efficient", "cudnn"])
ap.add_argument("--selection", default="", help="selection JSON with a top-level 'selection' {ds: {split: [uid]}} "
                "(default configs/selection.json; corrop-v3 fresh: configs/corrop_v3_splits/fresh_selection.json)")
args = ap.parse_args()
from loopfold.engine import set_sdpa  # noqa: E402
set_sdpa(args.sdpa)

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
sel = json.load(open(args.selection or os.path.join(os.path.dirname(__file__), "..", "configs", "selection.json")))["selection"]
model, tok = load_native(spec, depth=args.depth)
stops = stop_ids(tok)
out_dir = f"{RAW}/e01/{args.tag}/{args.model}/d{args.depth}"
os.makedirs(out_dir, exist_ok=True)
probe = Engine(spec, model, B=1, T=8, D=args.depth)
per_row = probe.kv_bytes_per_token(args.depth) * args.T
del probe
B = max(1, min(args.B, int(args.kv_budget_gb * 1e9 // per_row)))
print(f"KV per row {per_row / 1e9:.2f} GB -> B={B}", flush=True)
eng = Engine(spec, model, B=B, T=args.T, D=args.depth)

# one shared job queue over all requested sets (keeps the batch full; no per-set drain tail)
jobs, files, itemsets = [], {}, {}
for part in args.sets.split(","):
    f = part.split(":")
    ds, split = f[0], f[1]
    lim = int(f[2]) if len(f) > 2 else None
    items = {x["uid"]: x for x in load(ds)}
    itemsets[ds] = items
    uids = sel[ds][split]
    if args.uids_file:
        keep = {l.strip() for l in open(args.uids_file) if l.strip()}
        uids = [u for u in uids if u in keep]
    if lim:  # deterministic stratified-by-order thinning
        uids = uids[::max(1, len(uids) // lim)][:lim]
    k_sh, n_sh = map(int, args.shard.split("/"))
    path = f"{out_dir}/{ds}_{split}.jsonl" if n_sh == 1 else f"{out_dir}/{ds}_{split}.s{k_sh}of{n_sh}.jsonl"
    if args.reverse:
        path = path.replace(".jsonl", ".rev.jsonl")
    done = set()
    for pth in glob.glob(f"{out_dir}/{ds}_{split}*.jsonl"):  # any earlier (sharded or not) output counts as done
        done |= {json.loads(l)["uid"] for l in open(pth)}
    files[(ds, split)] = open(path, "a")
    todo = [u for u in uids if u not in done and stable_int(u) % n_sh == k_sh]
    for u in todo:
        jobs.append(((ds, split, u), build_prompt(tok, items[u], spec.family)))
    print(f"[{args.model} d{args.depth}] {ds}:{split} todo {len(todo)} done {len(done)}", flush=True)
t0 = time.time()


def on_done(key, r):
    ds, split, uid = key
    item = itemsets[ds][uid]
    text = tok.decode(r["tokens"], skip_special_tokens=False)
    g = grade(item, text, r["reason"])
    rec = {"uid": uid, "model": args.model, "hf_id": spec.hf_id, "revision": spec.revision, "depth": args.depth,
           "ds": ds, "split": split, "stratum": item["stratum"], "n_prompt": r["n_prompt"],
           "n_gen": len(r["tokens"]), "finish": r["reason"], "grade": g, "sec": round(r["sec"], 2),
           "max_new": args.max_new, "decoding": "greedy", "graphs": not args.eager, "cache": "per_loop_static_bf16",
           "seed": (args.seed + stable_int(uid)) if spec.family == "huginn" else None, "text": text,
           "gen_ids": r["tokens"]}
    fh = files[(ds, split)]
    fh.write(json.dumps(rec) + "\n")
    fh.flush()


_done_cache = {"t": 0.0, "set": set()}


def skip_fn(key):
    if not args.reverse:
        return False
    if time.time() - _done_cache["t"] > 30:
        dd = set()
        for pth in glob.glob(f"{out_dir}/*.jsonl"):
            dd |= {json.loads(l)["uid"] for l in open(pth)}
        _done_cache.update(t=time.time(), set=dd)
    return key[2] in _done_cache["set"]


if args.reverse:
    jobs = jobs[::-1]
if jobs:
    generate_greedy(eng, jobs, args.depth, args.max_new, stops,
                    seed_fn=(lambda k: args.seed + stable_int(k[2])) if spec.family == "huginn" else None,
                    on_done=on_done, log_every=500, graphs=not args.eager, skip_fn=skip_fn)
for fh in files.values():
    fh.close()
print(f"[{args.model} d{args.depth}] finished {len(jobs)} jobs in {time.time() - t0:.0f}s "
      f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
print("ALLDONE")
