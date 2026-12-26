"""lf_v13 document roles, frozen before any lf_v13 model run on them (docs/LF_V13_RECOVERY_AWARE_CORRECTOR.md section 7).
nat: HotpotQA distractor TRAIN part 0. A selected document shares NO article title with any other selected document, any document used by an earlier version (fitx of lf_v12 included) or the validation part; word 8-gram containment in all of those < .3.
sol: MATH TRAIN reference solutions: a REPLACEMENT panel (GSM8K train is exhausted). Family = near-duplicate group (char 5-gram Jaccard >= .6 of the problem text, over MATH train + MATH-500 + every GSM8K-train / GSM-Platinum / SmallMath problem); one problem per family, families
  touching any of the other sets are dropped; no two selected problems share an identical solution. Excluded before selection: Asymptote figures (code, not text), solutions under 40 words.
roles: fit (H coefficients; never seen by P), act (tokens with measured action losses, S4 / S5), cal, dev, ext, validation, test, long (nat, 6 contexts each), reserve (untouched; only for re-validation after a defect).
python scripts/lf_v13_split.py [--freeze]"""
import argparse, collections, hashlib, json, os, random, sys, time
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/src"); ap = argparse.ArgumentParser(); ap.add_argument("--freeze", action="store_true"); args = ap.parse_args(); OUT = f"{ROOT}/configs/lf_v13/splits/docs.json"
from loopfold import lf_v12_docs as L12, lf_v13_docs as L13, policy_v1_docs as PD  # noqa
from loopfold.c1f import UnionFind, near_duplicate_pairs  # noqa
from loopfold.data import load  # noqa
N = {"dev": 64, "ext": 128, "validation": 128, "test": 512, "cal": 128, "fit": 1024, "act": 512}; flat = lambda u: u[5:].split("+") if u.startswith("long:") else [u]  # noqa
OLD = [json.load(open(f"{ROOT}/configs/policy_v1_splits/docs.json"))] + [json.load(open(f"{ROOT}/configs/{v}/splits/docs.json")) for v in ["csr_v1"] + [f"lf_v{i}" for i in range(2, 13)] + ["lf_v12/x"]]; used = {x for S in OLD for p in S["roles"].values() for v in p.values() for u in v for x in flat(u)}
# nat
T, H = L12.train_docs(), PD.hotpot_docs(); seen = {t for d in H.values() for t in d["titles"]} | {t for u in used if u in T for t in T[u]["titles"]}; sh = lambda t: {hash(tuple(w[k:k + 8])) for w in [t.split()] for k in range(max(1, len(w) - 7))}; ref = set()  # noqa
for d in [*H.values(), *(T[u] for u in used if u in T)]: ref |= sh(d["text"])
order = sorted(T); random.Random(202612271).shuffle(order); nat, cont = [], []
for u in order:
    d = T[u]
    if u in used or len(d["text"]) < 2600 or any(t in seen for t in d["titles"]): continue
    s = sh(d["text"]); c = len(s & ref) / len(s)
    if c >= .3: continue
    nat.append(u); cont.append(c); seen |= set(d["titles"]); ref |= s
# sol
M = L13.math_train(); tx = {u: r["question"] for u, r in M.items()}; oth = {}
for ds in ("math500", "gsm8ktr", "gsmp", "smallmath"): oth.update({it["uid"]: it["question"] for it in load(ds)})
uf = UnionFind(); [uf.find(u) for u in [*tx, *oth]]; pairs = near_duplicate_pairs({**tx, **oth}, thr=.6); [uf.union(a, b) for a, b, _ in pairs]; bad = {uf.find(u) for u in oth}; fam = collections.defaultdict(list); why = collections.Counter()
for u in sorted(tx):
    r = M[u]; w = "other set" if uf.find(u) in bad else "asy" if "[asy]" in r["question"] + r["solution"] else "short" if len(r["solution"].split()) < 40 else "ok"; why[w] += 1
    if w == "ok": fam[uf.find(u)].append(u)
sol = sorted(random.Random(202612272).choice(v) for v in fam.values()); random.Random(202612273).shuffle(sol); ss, keep = set(), []
for u in sol:
    q = PD.sha(M[u]["solution"])
    if q not in ss: ss.add(q); keep.append(u)
sol = keep; roles, i = {"nat": {}, "gsm": {}}, 0
for r, n in N.items(): roles["nat"][r], roles["gsm"][r] = nat[i:i + n], sol[i:i + n]; assert len(roles["nat"][r]) == len(roles["gsm"][r]) == n, (r, len(nat), len(sol)); i += n
roles["nat"]["long"] = ["long:" + "+".join(nat[i + 6 * k:i + 6 * k + 6]) for k in range(48)]; roles["nat"]["reserve"], roles["gsm"]["reserve"] = nat[i + 288:], sol[i:]; assert len(nat) > i + 288; meta = {}
for p, x in roles.items():
    for r, v in x.items():
        for u in v:
            for m in flat(u): assert m not in meta and m not in used, m; t = T[m]["text"] if p == "nat" else M[m]["question"] + "\n" + M[m]["solution"]; meta[m] = {"panel": "nat" if p == "nat" else "sol", "role": r, "group": ("ht:" + PD.sha(m)) if p == "nat" else "mt:" + PD.sha(uf.find(m)), "text_sha": PD.sha(t), **({} if p == "nat" else {"subject": M[m]["meta"]["subject"], "level": M[m]["level"]})}
assert len({q["group"] for q in meta.values()}) == len(meta) == len({q["text_sha"] for q in meta.values()})
out = {"protocol": "lf-v13", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "sources": {"nat": L12.SRC, "sol": L13.SRC}, "licenses": {"hotpot": "CC BY-SA 4.0", "mathtr": "MIT (repository card)"}, "note": __doc__, "max_containment_nat": max(cont), "sol_filter": dict(why), "sol_families": len(fam), "roles": roles, "meta": meta, "roles_sha256": hashlib.sha256(json.dumps(roles, sort_keys=True).encode()).hexdigest()}
print({p: {r: len(v) for r, v in x.items()} for p, x in roles.items()}, "containment", round(max(cont), 3), dict(why), "families", len(fam), "pairs", len(pairs))
if args.freeze: assert not os.path.exists(OUT), "already frozen"; json.dump(out, open(OUT, "w"), indent=1, sort_keys=True); print("frozen", out["roles_sha256"][:16])
