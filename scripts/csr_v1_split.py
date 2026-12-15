"""csr-v1 CSR0: freeze FRESH document groups for CSR V1 confirmation, continuing the frozen policy-v1 pool order.

The policy-v1 candidate pools (identical construction and seed, reproduced below) are deterministic orderings of one
document per family/near-duplicate group. policy-v1 consumed the first 160 nat and 210 gsm groups (fit/dev/cal/test/ar);
this script asserts that prefix reproduces configs/policy_v1_splits/docs.json EXACTLY and assigns the following,
never-used groups to csr_v1 dev/test. Operator fitting reuses policy-v1 fit+dev documents (exposed; fit only).
Original policy-v1 description:

  nat  (HotpotQA distractor-validation Wikipedia contexts; WikiText-103 unavailable offline -> documented fallback):
       groups = union of examples sharing any article title; one example per group; roles fit/dev/cal/test.
  gsm  (GSM8K train, rows never selected by Cat0..corrop-v5): pool = gsm8ktr rows not in any earlier selection whose
       char-5gram Jaccard >= 0.6 neighbourhood (vs every used GSM8K-derived row incl. GSM-P/GSM-Symbolic/v5 rows and
       within the pool) touches no used row; one row per near-duplicate group; roles fit/dev/cal/test/ar. Used by the
       'sol' (reference solution) and 'gen' (native continuation) panels on IDENTICAL problems.
  m500 (MATH-500, exposed by Cat0/C1F): reference-solution domain-transfer panel only (dev/test), labelled exposed.
python scripts/policy_v1_split.py --freeze
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.data import load, stable_int, user_content  # noqa: E402
from loopfold.c1f import UnionFind, near_duplicate_pairs  # noqa: E402
from loopfold import policy_v1_docs as PD  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--freeze", action="store_true")
ap.add_argument("--seed", type=int, default=202612101)
args = ap.parse_args()
OUT = f"{ROOT}/configs/csr_v1/splits/docs.json"
PV1 = json.load(open(f"{ROOT}/configs/policy_v1_splits/docs.json"))
SIZES = {"nat": {"dev": 16, "test": 48}, "gsm": {"dev": 16, "test": 48}}
PV1_SIZES = {"nat": {"fit": 32, "dev": 32, "cal": 32, "test": 64}, "gsm": {"fit": 32, "dev": 32, "cal": 32, "test": 64, "ar": 50}}
rng = random.Random(args.seed)
meta, roles, pool_info = {}, {}, {}

# ------------------------------------------------------------------ nat
H = PD.hotpot_docs()
uf = UnionFind()
first_by_title = {}
for did, d in H.items():
    uf.find(did)
    for t in d["titles"]:
        if t in first_by_title:
            uf.union(did, first_by_title[t])
        else:
            first_by_title[t] = did
groups = {}
for did in sorted(H):
    groups.setdefault(uf.find(did), []).append(did)
cands = []
for g, mem in groups.items():
    long = [m for m in mem if len(H[m]["text"]) >= 2600]  # ~600 tokens: prefix 256 + span 256 with margin
    if long:
        cands.append(sorted(long, key=lambda m: stable_int(f"{args.seed}|{m}"))[0])
cands.sort(key=lambda m: stable_int(f"{args.seed}|nat|{m}"))
pool_info["nat"] = {"examples": len(H), "title_groups": len(groups), "eligible_groups": len(cands)}
prev = [u for r_ in PV1_SIZES["nat"] for u in PV1["roles"]["nat"][r_]]
assert cands[:len(prev)] == prev, "policy-v1 nat pool prefix not reproduced"
i = len(prev)
roles["nat"] = {}
for role, n in SIZES["nat"].items():
    roles["nat"][role] = cands[i:i + n]
    i += n
    for m in roles["nat"][role]:
        meta[m] = {"panel": "nat", "ds": "hotpot", "group": "hp:" + PD.sha(uf.find(m)), "text_sha": PD.sha(H[m]["text"])}

# ------------------------------------------------------------------ gsm
used = set()
for sf in ["configs/selection.json", "configs/corrop_v3_splits/fresh_selection.json",
           "configs/corrop_v4_splits/fresh_selection.json", "configs/corrop_v5_splits/fresh_selection.json"]:
    p = f"{ROOT}/{sf}"
    if os.path.exists(p):
        for ds, sp in json.load(open(p))["selection"].items():
            if not isinstance(sp, dict):
                continue
            for s, us in sp.items():
                if isinstance(us, list):
                    used.update(us)
G = {it["uid"]: it for it in load("gsm8ktr")}
texts = {u: it["question"] for u, it in G.items()}
for ds in ("gsmp", "gsmsym"):
    try:
        for it in load(ds):
            texts[it["uid"]] = it["question"]
            used.add(it["uid"])  # GSM8K TEST derived -> any near-duplicate train row is excluded
    except Exception as e:  # noqa: BLE001
        print("warn", ds, e)
pairs = near_duplicate_pairs(texts, thr=0.6)
uf2 = UnionFind()
for u in texts:
    uf2.find(u)
for a, b, _ in pairs:
    uf2.union(a, b)
bad = {uf2.find(u) for u in used if u in texts}
fresh = {}
for u in G:
    if u in used:
        continue
    r = uf2.find(u)
    if r in bad:
        continue
    fresh.setdefault(r, []).append(u)
gc = [sorted(v, key=lambda u: stable_int(f"{args.seed}|{u}"))[0] for v in fresh.values()]
gc.sort(key=lambda u: stable_int(f"{args.seed}|gsm|{u}"))
pool_info["gsm"] = {"train_rows": len(G), "used_uids": len(used), "near_dup_pairs": len(pairs), "fresh_groups": len(gc)}
prev = [u for r_ in PV1_SIZES["gsm"] for u in PV1["roles"]["gsm"][r_]]
assert gc[:len(prev)] == prev, "policy-v1 gsm pool prefix not reproduced"
i = len(prev)
roles["gsm"] = {}
for role, n in SIZES["gsm"].items():
    roles["gsm"][role] = gc[i:i + n]
    i += n
    for u in roles["gsm"][role]:
        meta[u] = {"panel": "sol+gen", "ds": "gsm8ktr", "group": "gsm:" + PD.sha(uf2.find(u)),
                   "text_sha": PD.sha(user_content(G[u]))}

allids = [u for p in roles.values() for r_ in p.values() for u in r_]
assert len(allids) == len(set(allids))
pv1_all = {u for p in PV1["roles"].values() for r_ in p.values() for u in r_}
assert not (set(allids) & pv1_all), "overlap with policy-v1 roles"
out = {"protocol": "csr-v1", "continues": {"split": "configs/policy_v1_splits/docs.json",
       "roles_sha256": PV1["roles_sha256"], "offsets": {"nat": 160, "gsm": 210}}, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seed": args.seed,
       "sources": {"hotpot": ["hotpotqa/hotpot_qa:distractor/validation", PD.HOTPOT_REV, PD.file_sha(PD.HOTPOT)],
                   "gsm8ktr": ["openai/gsm8k:main/train", "740312add88f781978c0658806c59bc2815b9866"],
                   },
       "licenses": {"hotpot": "CC BY-SA 4.0", "gsm8ktr": "MIT", "math500": "MIT (MATH: MIT)"},
       "fallback_note": "WikiText-103/WikiText-2/C4 not available offline; no new data acquisition authorised -> "
                        "HotpotQA Wikipedia contexts are the natural-prose panel (raw-text protocol).",
       "rule": "fresh family/group-level roles; whole groups to one role; GSM8K train rows exclude every earlier "
               "selection and any char-5gram Jaccard>=0.6 group touching a used or GSM8K-test-derived row; MATH-500 exposed",
       "pool": pool_info, "roles": roles, "meta": meta,
       "roles_sha256": hashlib.sha256(json.dumps(roles, sort_keys=True).encode()).hexdigest()}
print(json.dumps({p: {r_: len(v) for r_, v in x.items()} for p, x in roles.items()}), json.dumps(pool_info))
if args.freeze:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    assert not os.path.exists(OUT), "split already frozen"
    json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
    print("frozen", OUT, out["roles_sha256"][:16])
