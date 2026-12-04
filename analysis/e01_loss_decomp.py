"""E0-1 depth-loss decomposition and total work.

For each (model, split, short depth, ref depth): among problems strictly right at d_ref and strictly wrong at the short
depth, classify the short-depth outcome as truncated-loop (tail compression < 0.1), truncated-nonloop, or stopped-wrong;
also count the reverse discordants. Reports generated-token ratio and loop-step ratio (tokens x depth) short/ref.
Aggregates only.

python analysis/e01_loss_decomp.py --out results/category0/e01_loss_decomp.json
"""
import argparse
import collections
import glob
import json
import os
import zlib

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--out", required=True)
args = ap.parse_args()
CASES = [("ouro14t", "heldout", "heldout", 2, 4), ("ouro26t", "heldout", "heldout", 2, 4),
         ("ouro14t", "pilot", "discovery", 2, 4), ("ouro26t", "pilot", "discovery", 2, 4),
         ("huginn", "heldout", "heldout", 8, 32), ("huginn", "heldout", "heldout", 16, 32),
         ("dory", "heldout", "heldout", 1, 4), ("dory", "heldout", "heldout", 2, 4)]


def load(m, tag, split, d):
    out = collections.defaultdict(dict)
    for f in glob.glob(f"{args.raw}/e01/{tag}/{m}/d{d}/*_{split}*.jsonl"):
        for l in open(f):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if r["split"] == split:
                out[r["ds"]][r["uid"]] = r
    return out


def ok(r):
    return bool(r["grade"]["correct"]) and r["finish"] == "stop"


def loop_like(r):
    s = r["text"][-4000:].encode()
    return len(zlib.compress(s)) / max(len(s), 1) < 0.1


rows = []
for m, tag, split, ds_, dr in CASES:
    S, F = load(m, tag, split, ds_), load(m, tag, split, dr)
    tot = collections.Counter()
    for ds in sorted(F):
        U = [u for u in F[ds] if u in S[ds]]
        c = collections.Counter(n=len(U))
        for u in U:
            a, b = F[ds][u], S[ds][u]
            c["tok_short"] += b["n_gen"]
            c["tok_ref"] += a["n_gen"]
            if ok(a) and not ok(b):
                c["short_trunc_loop" if b["finish"] != "stop" and loop_like(b) else
                  "short_trunc_nonloop" if b["finish"] != "stop" else "short_stop_wrong"] += 1
            if ok(b) and not ok(a):
                c["rev_ref_trunc" if a["finish"] != "stop" else "rev_ref_stop_wrong"] += 1
        tot.update(c)
        rows.append({"model": m, "split": split, "short": ds_, "ref": dr, "ds": ds, **c})
    if tot["n"]:
        tot = dict(tot)
        tot["token_ratio"] = tot["tok_short"] / tot["tok_ref"]
        tot["loopstep_ratio"] = tot["token_ratio"] * ds_ / dr
        rows.append({"model": m, "split": split, "short": ds_, "ref": dr, "ds": "ALL", **tot})
        print(m, split, f"d{ds_}/d{dr}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in tot.items()
                                          if not k.startswith("tok_")})
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump({"rows": rows}, open(args.out, "w"), indent=1)
