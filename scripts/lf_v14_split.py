"""lf_v14 document roles, frozen before any lf_v14 model run on them (docs/LF_V14_JOINT_CORRECTION.md section S6).
nat: HotpotQA distractor TRAIN part 1 (new file, never read before).  A selected document shares NO article title with any other selected document, any document of an earlier version (every lf_v13 role incl. its reserve) or the validation part; word 8-gram containment in all of those < .3.
sol: MATH TRAIN: the 1,314 families that lf_v13 kept as reserve (never seen by any model run; its rule 'only for re-validation after a defect' is released here because no defect needs them: lf_v13 is closed, and this plan names them as the source). 146 of them stay in reserve.
fresh roles: dev, ext (extended dev), validation, test (800 ordered documents; how many are used is fixed from the dev variance BEFORE the split is opened), long, reserve.
re-used calibration roles (exposed to lf_v13 fits, marked as such): fit, act, cal of lf_v13, both panels. lf_v13's own fit / act / cal never appear in dev .. test.
long: nat 48 composites of 6 documents; sol 48 fresh target problems behind worked problems of the lf_v13 act role (context only, never scored).   python scripts/lf_v14_split.py [--freeze]"""
import argparse, hashlib, json, os, random, sys, time
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/src"); ap = argparse.ArgumentParser(); ap.add_argument("--freeze", action="store_true"); args = ap.parse_args(); OUT = f"{ROOT}/configs/lf_v14/splits/docs.json"
from loopfold import lf_v12_docs as L12, lf_v13_docs as L13, lf_v14_docs as L14, policy_v1_docs as PD  # noqa
flat = lambda u: u.partition(":")[2].split("+") if u.startswith("long") else [u]  # noqa
V13 = json.load(open(f"{ROOT}/configs/lf_v13/splits/docs.json")); OLD = [json.load(open(f"{ROOT}/configs/policy_v1_splits/docs.json"))] + [json.load(open(f"{ROOT}/configs/{v}/splits/docs.json")) for v in ["csr_v1"] + [f"lf_v{i}" for i in range(2, 14)] + ["lf_v12/x"]]; used = {x for S in OLD for p in S["roles"].values() for v in p.values() for u in v for x in flat(u)}
N = {"dev": 64, "ext": 128, "validation": 128, "test": 800}
T0, T, H = L12.train_docs(), L14.train1_docs(), PD.hotpot_docs(); assert not set(T0) & set(T); seen = {t for d in H.values() for t in d["titles"]} | {t for u in used if u in T0 for t in T0[u]["titles"]}; sh = lambda t: {hash(tuple(w[k:k + 8])) for w in [t.split()] for k in range(max(1, len(w) - 7))}; ref = set()  # noqa
for d in [*H.values(), *(T0[u] for u in used if u in T0)]: ref |= sh(d["text"])
order = sorted(T); random.Random(202612281).shuffle(order); nat, cont, raw = [], [], 0
for u in order:
    d = T[u]
    if len(d["text"]) < 2600 or any(t in seen for t in d["titles"]): continue
    raw += 1; s = sh(d["text"]); c = len(s & ref) / len(s)
    if c >= .3: continue
    nat.append(u); cont.append(c); seen |= set(d["titles"]); ref |= s
M = L13.math_train(); sol = list(V13["roles"]["gsm"]["reserve"]); random.Random(202612282).shuffle(sol); assert len(sol) == len({V13["meta"][u]["group"] for u in sol}) == len({PD.sha(M[u]["solution"]) for u in sol})
roles, i = {"nat": {}, "gsm": {}}, 0
for r, n in N.items(): roles["nat"][r], roles["gsm"][r] = nat[i:i + n], sol[i:i + n]; assert len(roles["nat"][r]) == len(roles["gsm"][r]) == n, (r, len(nat), len(sol)); i += n
assert len(nat) >= i + 288 + 100, len(nat); roles["nat"]["long"] = ["long:" + "+".join(nat[i + 6 * k:i + 6 * k + 6]) for k in range(48)]; act = V13["roles"]["gsm"]["act"]; j, q = i, 0; roles["gsm"]["long"] = []
while len(roles["gsm"]["long"]) < 48:      # targets with a solution long enough to score
    u = sol[j]; j += 1
    if len(M[u]["solution"].split()) >= 60: roles["gsm"]["long"].append("longsol:" + "+".join(act[(q + k) % len(act)] for k in range(18)) + "+" + u); q += 10
skipped = [u for u in sol[i:j] if u not in {flat(x)[-1] for x in roles["gsm"]["long"]}]; roles["nat"]["reserve"], roles["gsm"]["reserve"] = nat[i + 288:], skipped + sol[j:]; meta = {}
for p, x in roles.items():
    for r, v in x.items():
        for u in v:
            for m in (flat(u) if p == "nat" else flat(u)[-1:]): assert m not in meta and (p == "gsm" or m not in used), m; t = T[m]["text"] if p == "nat" else M[m]["question"] + "\n" + M[m]["solution"]; meta[m] = {"panel": "nat" if p == "nat" else "sol", "role": r, "group": ("ht:" + PD.sha(m)) if p == "nat" else V13["meta"][m]["group"], "text_sha": PD.sha(t)}
for p in roles:
    for r in ("fit", "act", "cal"): roles[p][r] = V13["roles"][p][r]; [meta.__setitem__(u, dict(V13["meta"][u], role=r + " (re-used from lf_v13)")) for u in roles[p][r]]
assert len({q["group"] for q in meta.values()}) == len(meta) == len({q["text_sha"] for q in meta.values()})
out = {"protocol": "lf-v14", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "sources": L14.SRC, "licenses": V13["licenses"], "note": __doc__, "max_containment_nat": max(cont), "roles": roles, "meta": meta, "roles_sha256": hashlib.sha256(json.dumps(roles, sort_keys=True).encode()).hexdigest()}
print({p: {r: len(v) for r, v in x.items()} for p, x in roles.items()}, "title-disjoint", raw, "kept", len(nat), "containment", round(max(cont), 3))
if args.freeze: assert not os.path.exists(OUT), "already frozen"; json.dump(out, open(OUT, "w"), indent=1, sort_keys=True); print("frozen", out["roles_sha256"][:16])
