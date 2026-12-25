"""lf_v11 document roles, frozen before any model run (docs/LF_V11_PREDICT_CORRECT.md section 6).
dev / ext / validation / test: never used by any earlier split, one document per family group, disjoint groups (nat: HotpotQA contexts, sol: GSM8K-train solutions).
fit / cal: sol = never-used groups; nat = groups EXPOSED by earlier versions (the never-used nat pool holds 581 groups, all of it goes to the four roles above).
  They only carry coefficients, normalisation, shrinkage. V10's audit documents (lf_v7 dev) are excluded, so no fitted number touches the audit.
long: composites of 6 exposed nat documents (prefix 2048), exploratory context-length check, labelled as concatenated.
Pool construction = scripts/csr_v1_split.py, unchanged and in its order. python scripts/lf_v11_split.py [--freeze]"""
import argparse, glob, hashlib, json, os, runpy, sys, time
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); ap = argparse.ArgumentParser(); ap.add_argument("--freeze", action="store_true"); args = ap.parse_args(); OUT = f"{ROOT}/configs/lf_v11/splits/docs.json"
sys.argv = ["csr_v1_split.py"]; g = runpy.run_path(f"{ROOT}/scripts/csr_v1_split.py"); cands, gc, H, PD = g["cands"], g["gc"], g["H"], g["PD"]
VS = ["csr_v1"] + [f"lf_v{i}" for i in range(2, 11)]; OLD = [json.load(open(f"{ROOT}/configs/policy_v1_splits/docs.json"))] + [json.load(open(f"{ROOT}/configs/{v}/splits/docs.json")) for v in VS]
flat = lambda u: u[5:].split("+") if u.startswith("long:") else [u]  # noqa
used = {x for S in OLD for p in S["roles"].values() for v in p.values() for u in v for x in flat(u)}
gn = lambda m: "hp:" + PD.sha(g["uf"].find(m)); gg = lambda u: "gsm:" + PD.sha(g["uf2"].find(u))  # noqa
oldg = {S["meta"][u]["group"] for S in OLD if "meta" in S for u in S["meta"]} | {gn(u) for u in used if u in H} | {gg(u) for u in used if u in g["G"]}
nat = [m for m in cands if m not in used and gn(m) not in oldg]; gsm = [u for u in gc if u not in used and gg(u) not in oldg]; new = {"dev": 64, "ext": 128, "validation": 128, "test": 256}; fit = {"fit": 768, "cal": 128}
audit = {x for u in json.load(open(f"{ROOT}/configs/lf_v7/splits/docs.json"))["roles"]["nat"]["dev"] for x in flat(u)}; ag = {gn(u) for u in audit}
exp = [m for m in cands if gn(m) in oldg and gn(m) not in ag]; assert not set(exp) & set(nat)
roles, meta = {"nat": {}, "gsm": {}}, {}; i = j = 0
for r, n in new.items(): roles["nat"][r], roles["gsm"][r] = nat[i:i + n], gsm[j:j + n]; i += n; j += n
for r, n in fit.items(): roles["gsm"][r] = gsm[j:j + n]; j += n
i = 0
for r, n in fit.items(): roles["nat"][r] = exp[i:i + n]; i += n
roles["nat"]["long"] = ["long:" + "+".join(exp[i + 6 * k:i + 6 * k + 6]) for k in range(32)]
want = {**new, **fit}; assert all(len(roles[p][r]) == n for p in roles for r, n in want.items()), {p: {r: len(v) for r, v in x.items()} for p, x in roles.items()}
tx = {}
for p, x in roles.items():
    for r, v in x.items():
        for u in v:
            for m in flat(u): assert m not in meta, m; t = H[m]["text"] if p == "nat" else g["user_content"](g["G"][m]); meta[m] = {"panel": "nat" if p == "nat" else "sol", "role": r, "group": gn(m) if p == "nat" else gg(m), "text_sha": PD.sha(t), "exposed": m in used or (p == "nat" and gn(m) in oldg)}; tx[m] = t
ids = list(meta); assert len({meta[u]["group"] for u in ids}) == len(ids) and len({meta[u]["text_sha"] for u in ids}) == len(ids), "shared family or text"
assert not any(meta[u]["exposed"] for u in ids if meta[u]["role"] in new), "an evaluation document was exposed before"
# near duplicates between evaluation roles and fit / cal: word 8-gram containment (nat; sol groups are already closed under char 5-gram Jaccard >= .6)
sh = {u: {hash(tuple(w[k:k + 8])) for w in [tx[u].split()] for k in range(max(1, len(w) - 7))} for u in ids if meta[u]["panel"] == "nat"}; own = {}
for u in sh:
    if meta[u]["role"] not in new:
        for s in sh[u]: own.setdefault(s, u)
hit = {u: sum(s in own for s in sh[u]) / len(sh[u]) for u in sh if meta[u]["role"] in new}; print("max 8-gram containment of an evaluation document in fit / cal / long:", round(max(hit.values()), 4)); assert max(hit.values()) < .3
out = {"protocol": "lf-v11", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "excludes": ["policy_v1"] + VS, "sources": OLD[1]["sources"], "licenses": OLD[1]["licenses"], "note": __doc__, "max_containment": max(hit.values()), "roles": roles, "meta": meta, "roles_sha256": hashlib.sha256(json.dumps(roles, sort_keys=True).encode()).hexdigest()}
print({p: {r: len(v) for r, v in x.items()} for p, x in roles.items()}, "never-used left: nat", len(nat) - sum(new.values()), "gsm", len(gsm) - j, "exposed nat", len(exp))
if args.freeze: assert not os.path.exists(OUT), "already frozen"; json.dump(out, open(OUT, "w"), indent=1, sort_keys=True); print("frozen", out["roles_sha256"][:16])
