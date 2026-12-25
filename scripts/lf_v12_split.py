"""lf_v12 document roles, frozen before any lf_v12 model run (docs/LF_V12_TRAJECTORY_CORRECTION.md section 7).
dev / ext / validation / test: never used before.  nat = contexts of HotpotQA distractor TRAIN (part 0, the revision and rendering of all earlier versions, which used the validation part);
  sol = never-used GSM8K-train groups.   fit / cal = the lf_v11 roles (exposed; they only carry coefficients).
nat family rule: 45k train examples chain into one connected component through shared articles, so 'connected component' cannot be the family. Used instead, which gives the same guarantee for what is selected:
  a selected document shares NO article title with any other selected document nor with ANY document of the validation part (all earlier versions). Word 8-gram containment in every such document < .3.
long: 48 composites of 6 further train contexts under the same rule (prefix 512 / 2048).      python scripts/lf_v12_split.py [--freeze]"""
import argparse, hashlib, json, os, random, runpy, sys, time
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); ap = argparse.ArgumentParser(); ap.add_argument("--freeze", action="store_true"); args = ap.parse_args(); OUT = f"{ROOT}/configs/lf_v12/splits/docs.json"
sys.path.insert(0, f"{ROOT}/src"); sys.argv = ["csr_v1_split.py"]; g = runpy.run_path(f"{ROOT}/scripts/csr_v1_split.py"); PD, H = g["PD"], g["H"]; from loopfold import lf_v12_docs as LD  # noqa
N = {"dev": 64, "ext": 128, "validation": 128, "test": 512}; V11 = json.load(open(f"{ROOT}/configs/lf_v11/splits/docs.json"))
VS = ["csr_v1"] + [f"lf_v{i}" for i in range(2, 12)]; OLD = [json.load(open(f"{ROOT}/configs/policy_v1_splits/docs.json"))] + [json.load(open(f"{ROOT}/configs/{v}/splits/docs.json")) for v in VS]
flat = lambda u: u[5:].split("+") if u.startswith("long:") else [u]  # noqa
used = {x for S in OLD for p in S["roles"].values() for v in p.values() for u in v for x in flat(u)}; gg = lambda u: "gsm:" + PD.sha(g["uf2"].find(u))  # noqa
oldg = {S["meta"][u]["group"] for S in OLD if "meta" in S for u in S["meta"]} | {gg(u) for u in used if u in g["G"]}; gsm = [u for u in g["gc"] if u not in used and gg(u) not in oldg]
T = LD.train_docs(); seen = {t for d in H.values() for t in d["titles"]}; sh = lambda t: {hash(tuple(w[k:k + 8])) for w in [t.split()] for k in range(max(1, len(w) - 7))}; ref = set()  # noqa
for d in H.values(): ref |= sh(d["text"])
order = sorted(T); random.Random(202612261).shuffle(order); nat, cont, need = [], [], sum(N.values()) + 48 * 6
for u in order:
    d = T[u]
    if len(d["text"]) < 2600 or any(t in seen for t in d["titles"]): continue
    s = sh(d["text"]); c = len(s & ref) / len(s)
    if c >= .3: continue
    nat.append(u); cont.append(c); seen |= set(d["titles"]); ref |= s
    if len(nat) == need: break
assert len(nat) == need, len(nat); roles, i = {"nat": {}, "gsm": {}}, 0
for r, n in N.items(): roles["nat"][r], roles["gsm"][r] = nat[i:i + n], gsm[i:i + n]; i += n
roles["nat"]["long"] = ["long:" + "+".join(nat[i + 6 * k:i + 6 * k + 6]) for k in range(48)]
for p in roles:
    for r in ("fit", "cal"): roles[p][r] = V11["roles"][p][r]
meta = {}
for p, x in roles.items():
    for r, v in x.items():
        for u in v:
            for m in flat(u): assert m not in meta, m; t = (T[m] if m in T else H[m])["text"] if p == "nat" else g["user_content"](g["G"][m]); meta[m] = {"panel": "nat" if p == "nat" else "sol", "role": r, "group": ("ht:" + PD.sha(m) if m in T else V11["meta"][m]["group"]) if p == "nat" else gg(m), "text_sha": PD.sha(t), "exposed": r in ("fit", "cal")}
assert len({q["group"] for q in meta.values()}) == len(meta) == len({q["text_sha"] for q in meta.values()}) and not {u for u, q in meta.items() if not q["exposed"]} & used
out = {"protocol": "lf-v12", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "excludes": ["policy_v1"] + VS, "sources": {**(OLD[1]["sources"] if isinstance(OLD[1]["sources"], dict) else {"v1": OLD[1]["sources"]}), "nat_v12": LD.SRC}, "licenses": OLD[1]["licenses"], "note": __doc__, "max_containment": max(cont), "roles": roles, "meta": meta, "roles_sha256": hashlib.sha256(json.dumps(roles, sort_keys=True).encode()).hexdigest()}
print({p: {r: len(v) for r, v in x.items()} for p, x in roles.items()}, "max containment", round(max(cont), 4), "gsm left", len(gsm) - sum(N.values()))
if args.freeze: assert not os.path.exists(OUT), "already frozen"; json.dump(out, open(OUT, "w"), indent=1, sort_keys=True); print("frozen", out["roles_sha256"][:16])
