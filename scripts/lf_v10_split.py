"""lf_v10: freeze fresh document roles, disjoint by document AND family group from every earlier split (policy-v1, csr-v1,
lf-v2 .. lf-v9). Re-runs scripts/csr_v1_split.py's deterministic pool construction unchanged and takes never-used groups in
pool order.

roles  nat  validation / test       one HotpotQA context per title group (prompt 256 + scored 256)
       gsm  validation / test       GSM8K-train reference solutions ('sol' panel), one row per near-duplicate group
       long  list of 'long:<id1>+<id2>+...' composites: >= 5 never-used nat groups concatenated (blank line between)
             so the prompt reaches 2048 tokens with a natural-text continuation (the last member is the scored text).
             The members are disjoint from every other role. Built from pool order only (no model in the loop).
python scripts/lf_v10_split.py [--freeze]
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
ap.add_argument("--n_long", type=int, default=12)
ap.add_argument("--long_members", type=int, default=6)
args = ap.parse_args()
OUT = f"{ROOT}/configs/lf_v10/splits/docs.json"
sys.argv = ["csr_v1_split.py"]
g = runpy.run_path(f"{ROOT}/scripts/csr_v1_split.py")
cands, gc, H, PD = g["cands"], g["gc"], g["H"], g["PD"]
OLD = [json.load(open(f"{ROOT}/{p}")) for p in ("configs/policy_v1_splits/docs.json", "configs/csr_v1/splits/docs.json",
                                                "configs/lf_v2/splits/docs.json", "configs/lf_v3/splits/docs.json",
                                                "configs/lf_v4/splits/docs.json", "configs/lf_v5/splits/docs.json",
                                                "configs/lf_v6/splits/docs.json", "configs/lf_v7/splits/docs.json", "configs/lf_v8/splits/docs.json", "configs/lf_v9/splits/docs.json")]
used = {u for S in OLD for p in S["roles"].values() for v in p.values() for u in v}
grp_nat = lambda m: "hp:" + PD.sha(g["uf"].find(m))  # noqa: E731
grp_gsm = lambda u: "gsm:" + PD.sha(g["uf2"].find(u))  # noqa: E731
oldg = {S["meta"][u]["group"] for S in OLD if "meta" in S for u in S["meta"]}
oldg |= {grp_nat(u) for u in used if u in H} | {grp_gsm(u) for u in used if u in g["G"]}
nat = [m for m in cands if m not in used and grp_nat(m) not in oldg]
gsm = [u for u in gc if u not in used and grp_gsm(u) not in oldg]
print("never-used pool: nat", len(nat), "gsm", len(gsm))
SIZES = {"validation": 48, "test": 96}
roles, meta = {"nat": {}, "gsm": {}}, {}
i = j = 0
for r, n in SIZES.items():
    roles["nat"][r], roles["gsm"][r] = nat[i:i + n], gsm[j:j + n]
    assert len(roles["nat"][r]) == n and len(roles["gsm"][r]) == n, f"pool too small for {r}"
    i, j = i + n, j + n
rest = nat[i:]
L = args.long_members
need = args.n_long * L
assert len(rest) >= need, f"long pool too small: {len(rest)} < {need}"
roles["nat"]["long"] = ["long:" + "+".join(rest[k * L:(k + 1) * L]) for k in range(args.n_long)]
for r, v in roles["nat"].items():
    for m in v:
        mem = m[5:].split("+") if m.startswith("long:") else [m]
        for x in mem:
            meta[x] = {"panel": "nat", "role": r, "group": grp_nat(x), "text_sha": PD.sha(H[x]["text"])}
for r, v in roles["gsm"].items():
    for u in v:
        meta[u] = {"panel": "sol", "role": r, "group": grp_gsm(u), "text_sha": PD.sha(g["user_content"](g["G"][u]))}
ids = list(meta)
assert len({meta[u]["group"] for u in ids}) == len(ids), "two documents share a family group"
assert not used & set(ids) and not oldg & {meta[u]["group"] for u in ids}, "overlap with an earlier split"
out = {"protocol": "lf-v10", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seed": g["args"].seed,
       "excludes": ["policy_v1", "csr_v1", "lf_v2", "lf_v3", "lf_v4", "lf_v5", "lf_v6", "lf_v7", "lf_v8", "lf_v9"], "sources": OLD[1]["sources"], "licenses": OLD[1]["licenses"],
       "roles": roles, "meta": meta, "roles_sha256": hashlib.sha256(json.dumps(roles, sort_keys=True).encode()).hexdigest()}
print({p: {r: len(v) for r, v in x.items()} for p, x in roles.items()}, "remaining nat", len(rest) - need, "gsm", len(gsm) - j)
if args.freeze:
    assert not os.path.exists(OUT), "split already frozen"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
    print("frozen", out["roles_sha256"][:16])
