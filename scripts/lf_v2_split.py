"""lf_v2: freeze fresh document roles for Phase 1 (continues the policy-v1 -> csr-v1 pool order; whole family groups).

Reuses scripts/csr_v1_split.py's deterministic pool construction (executed unchanged, without --freeze) and asserts that
the first 160+64 nat / 210+64 gsm groups are exactly the policy-v1 and csr-v1 documents; lf_v2 takes the groups after
them. 'long' = nat documents with enough text for 256 prompt + >= 1024 contiguous scored tokens (checked again with
each tokenizer at run time; shorter ones are reported, never padded with repeated text).
python scripts/lf_v2_split.py --freeze
"""
import argparse
import hashlib
import json
import os
import runpy
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--freeze", action="store_true")
args = ap.parse_args()
OUT = f"{ROOT}/configs/lf_v2/splits/docs.json"
sys.argv = ["csr_v1_split.py"]
g = runpy.run_path(f"{ROOT}/scripts/csr_v1_split.py")
cands, gc, H, PD = g["cands"], g["gc"], g["H"], g["PD"]
CSR = json.load(open(f"{ROOT}/configs/csr_v1/splits/docs.json"))
assert g["roles"] == CSR["roles"], "csr-v1 roles not reproduced"
SIZES = {"fit": 96, "dev": 48, "cal": 32, "test": 128}
roles, meta = {"nat": {}, "gsm": {}}, {}
i, j = 160 + 64, 210 + 64
for r, n in SIZES.items():
    roles["nat"][r], roles["gsm"][r] = cands[i:i + n], gc[j:j + n]
    i, j = i + n, j + n
rest = [m for m in cands[i:] if len(H[m]["text"]) >= 7600]
roles["nat"]["longdev"], roles["nat"]["long"] = rest[:16], rest[16:80]
for m in [u for v in roles["nat"].values() for u in v]:
    meta[m] = {"panel": "nat", "group": "hp:" + PD.sha(g["uf"].find(m)), "text_sha": PD.sha(H[m]["text"])}
for u in [u for v in roles["gsm"].values() for u in v]:
    meta[u] = {"panel": "sol", "group": "gsm:" + PD.sha(g["uf2"].find(u)), "text_sha": PD.sha(g["user_content"](g["G"][u]))}
ids = [u for p in roles.values() for v in p.values() for u in v]
assert len(ids) == len(set(ids)) and len({meta[u]["group"] for u in ids}) == len(ids)
PV1 = json.load(open(f"{ROOT}/configs/policy_v1_splits/docs.json"))
old = {u for S in (PV1, CSR) for p in S["roles"].values() for v in p.values() for u in v}
assert not old & set(ids)
out = {"protocol": "lf-v2", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seed": g["args"].seed,
       "continues": {"split": "configs/csr_v1/splits/docs.json", "roles_sha256": CSR["roles_sha256"]},
       "sources": CSR["sources"], "licenses": CSR["licenses"], "roles": roles, "meta": meta,
       "roles_sha256": hashlib.sha256(json.dumps(roles, sort_keys=True).encode()).hexdigest()}
print({p: {r: len(v) for r, v in x.items()} for p, x in roles.items()})
if args.freeze:
    assert not os.path.exists(OUT), "split already frozen"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
    print("frozen", out["roles_sha256"][:16])
