"""lf_v3: freeze fresh document roles (continues the policy-v1 -> csr-v1 -> lf-v2 pool order; whole family groups).

Re-runs scripts/csr_v1_split.py's deterministic pool construction unchanged (no --freeze), asserts that the csr-v1 and
lf-v2 roles are reproduced, and takes the next groups. Every lf-v2 document (all roles, including long/longdev) is
excluded. 'long' = nat documents with enough text for 256 prompt + >= 1024 contiguous scored tokens (re-checked with each
tokenizer at run time; short ones are reported, never padded).
python scripts/lf_v3_split.py --freeze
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
OUT = f"{ROOT}/configs/lf_v3/splits/docs.json"
sys.argv = ["csr_v1_split.py"]
g = runpy.run_path(f"{ROOT}/scripts/csr_v1_split.py")
cands, gc, H, PD = g["cands"], g["gc"], g["H"], g["PD"]
CSR = json.load(open(f"{ROOT}/configs/csr_v1/splits/docs.json"))
V2 = json.load(open(f"{ROOT}/configs/lf_v2/splits/docs.json"))
assert g["roles"] == CSR["roles"], "csr-v1 roles not reproduced"
i, j = 160 + 64, 210 + 64
for r, n in {"fit": 96, "dev": 48, "cal": 32, "test": 128}.items():
    assert V2["roles"]["nat"][r] == cands[i:i + n] and V2["roles"]["gsm"][r] == gc[j:j + n], f"lf-v2 role {r} not reproduced"
    i, j = i + n, j + n
used = {u for S in (CSR, V2) for p in S["roles"].values() for v in p.values() for u in v}
SIZES = {"fit": 96, "dev": 48, "cal": 32, "test": 64}
nat = [m for m in cands[i:] if m not in used]
gsm = [u for u in gc[j:] if u not in used]
print("pool after lf-v2: nat", len(nat), "gsm", len(gsm))
roles, meta = {"nat": {}, "gsm": {}}, {}
i = j = 0
for r, n in SIZES.items():
    roles["nat"][r], roles["gsm"][r] = nat[i:i + n], gsm[j:j + n]
    assert len(roles["nat"][r]) == n and len(roles["gsm"][r]) == n, f"pool too small for {r}"
    i, j = i + n, j + n
rest = [m for m in nat[i:] if len(H[m]["text"]) >= 7600]
roles["nat"]["long"] = rest[:32]
print("long candidates", len(rest))
for m in [u for v in roles["nat"].values() for u in v]:
    meta[m] = {"panel": "nat", "group": "hp:" + PD.sha(g["uf"].find(m)), "text_sha": PD.sha(H[m]["text"])}
for u in [u for v in roles["gsm"].values() for u in v]:
    meta[u] = {"panel": "sol", "group": "gsm:" + PD.sha(g["uf2"].find(u)), "text_sha": PD.sha(g["user_content"](g["G"][u]))}
ids = [u for p in roles.values() for v in p.values() for u in v]
assert len(ids) == len(set(ids)) and len({meta[u]["group"] for u in ids}) == len(ids)
PV1 = json.load(open(f"{ROOT}/configs/policy_v1_splits/docs.json"))
old = {u for S in (PV1, CSR, V2) for p in S["roles"].values() for v in p.values() for u in v}
oldg = {S["meta"][u]["group"] for S in (CSR, V2) for u in S["meta"]}
assert not old & set(ids) and not oldg & {meta[u]["group"] for u in ids}, "overlap with an earlier split"
out = {"protocol": "lf-v3", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seed": g["args"].seed,
       "continues": {"split": "configs/lf_v2/splits/docs.json", "roles_sha256": V2["roles_sha256"]},
       "sources": CSR["sources"], "licenses": CSR["licenses"], "roles": roles, "meta": meta,
       "roles_sha256": hashlib.sha256(json.dumps(roles, sort_keys=True).encode()).hexdigest()}
print({p: {r: len(v) for r, v in x.items()} for p, x in roles.items()})
if args.freeze:
    assert not os.path.exists(OUT), "split already frozen"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
    print("frozen", out["roles_sha256"][:16])
