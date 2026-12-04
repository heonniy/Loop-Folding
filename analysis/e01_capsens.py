"""E0-1 cap sensitivity (Ouro-1.4B, discovery MATH500/MMLU-Pro).

Items where d2 or d4 hit the 8192 cap in the pilot were regenerated at 16384 (tag `capsens`). All other items ended
before 8192 at both depths, so the 16384 accuracy of the full set is estimated by substituting the capsens records
for those items. Note: the capsens d2 run is a different bf16 batch-shape noise realization (not the same trajectory
continued), so this is a distribution-level estimate. Writes aggregates only.

python analysis/e01_capsens.py --out results/category0/e01_capsens.json
"""
import argparse
import glob
import json
import os
import random
import zlib

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--model", default="ouro14t")
ap.add_argument("--uids", default=os.path.join(os.path.dirname(__file__), "..", "configs", "uids", "capsens_ouro14t.txt"))
ap.add_argument("--out", required=True)
ap.add_argument("--nboot", type=int, default=4000)
args = ap.parse_args()
uids = set(l.strip() for l in open(args.uids) if l.strip())


def load(tag, d, ds):
    out = {}
    for f in glob.glob(f"{args.raw}/e01/{tag}/{args.model}/d{d}/{ds}_discovery*.jsonl"):
        for l in open(f):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            out[r["uid"]] = r
    return out


def ok(r):
    return int(bool(r["grade"]["correct"]) and r["finish"] == "stop")


def loop_like(r):  # tail compression ratio < 0.1 => repetitive loop
    s = r["text"][-4000:].encode()
    return len(zlib.compress(s)) / max(len(s), 1) < 0.1


def ci(diffs):
    rng = random.Random(0)
    m = len(diffs)
    s = sorted(100 * sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(args.nboot))
    return [s[int(.025 * args.nboot)], s[int(.975 * args.nboot) - 1]]


res = {"model": args.model, "rows": []}
for ds in ("math500", "mmlupro"):
    P2, P4, C2, C4 = (load("pilot", 2, ds), load("pilot", 4, ds), load("capsens", 2, ds), load("capsens", 4, ds))
    U = [u for u in P4 if u in P2]
    sub = [u for u in U if u in uids]
    missing = [u for u in sub if u not in C2 or u not in C4]
    row = {"ds": ds, "n": len(U), "n_regenerated": len(sub), "n_missing": len(missing)}
    for cap, S2, S4 in (("8192", P2, P4), ("16384", C2, C4)):
        g2 = {u: (S2 if u in uids else P2)[u] for u in U}
        g4 = {u: (S4 if u in uids else P4)[u] for u in U}
        diffs = [ok(g4[u]) - ok(g2[u]) for u in U]
        row[cap] = {"acc_d4": 100 * sum(ok(g4[u]) for u in U) / len(U), "acc_d2": 100 * sum(ok(g2[u]) for u in U) / len(U),
                    "loss_pp": 100 * sum(diffs) / len(U), "loss_ci95": ci(diffs),
                    "trunc_d2": 100 * sum(g2[u]["finish"] != "stop" for u in U) / len(U),
                    "trunc_d4": 100 * sum(g4[u]["finish"] != "stop" for u in U) / len(U)}
    tr2 = [C2[u] for u in sub if u in C2 and C2[u]["finish"] != "stop"]
    row["16384_d2_truncated_loop_frac"] = sum(map(loop_like, tr2)) / max(len(tr2), 1)
    res["rows"].append(row)
    print(ds, json.dumps(row))
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(res, open(args.out, "w"), indent=1)
