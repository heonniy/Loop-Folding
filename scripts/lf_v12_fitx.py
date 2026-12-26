"""Extra calibration documents ('fitx'), separate from the frozen lf_v12 split and never evaluated on. python scripts/lf_v12_fitx.py [--freeze]
nat: HotpotQA TRAIN part 0; a document shares NO article title with dev / ext / validation / test / long / cal of lf_v12 nor with the validation part, 8-gram containment in the evaluated documents < .3 (fitx documents may share articles with each other).
sol: every remaining never-used GSM8K-train group."""
import argparse, hashlib, json, os, random, runpy, sys, time
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); ap = argparse.ArgumentParser(); ap.add_argument("--freeze", action="store_true"); ap.add_argument("--n", type=int, default=4096); args = ap.parse_args(); OUT = f"{ROOT}/configs/lf_v12/x/splits/docs.json"
sys.path.insert(0, f"{ROOT}/src"); sys.argv = ["csr_v1_split.py"]; g = runpy.run_path(f"{ROOT}/scripts/csr_v1_split.py"); PD, H = g["PD"], g["H"]; from loopfold import lf_v12_docs as LD  # noqa
VS = ["csr_v1"] + [f"lf_v{i}" for i in range(2, 13)]; OLD = [json.load(open(f"{ROOT}/configs/policy_v1_splits/docs.json"))] + [json.load(open(f"{ROOT}/configs/{v}/splits/docs.json")) for v in VS]; V12 = OLD[-1]
flat = lambda u: u[5:].split("+") if u.startswith("long:") else [u]  # noqa
used = {x for S in OLD for p in S["roles"].values() for v in p.values() for u in v for x in flat(u)}; gg = lambda u: "gsm:" + PD.sha(g["uf2"].find(u))  # noqa
oldg = {S["meta"][u]["group"] for S in OLD if "meta" in S for u in S["meta"]} | {gg(u) for u in used if u in g["G"]}; gsm = [u for u in g["gc"] if u not in used and gg(u) not in oldg]
T = LD.train_docs(); ev = [x for r, v in V12["roles"]["nat"].items() if r != "fit" for u in v for x in flat(u)]; seen = {t for d in H.values() for t in d["titles"]} | {t for u in ev if u in T for t in T[u]["titles"]}
sh = lambda t: {hash(tuple(w[k:k + 8])) for w in [t.split()] for k in range(max(1, len(w) - 7))}; ref = set()  # noqa
for d in [T[u] if u in T else H[u] for u in ev]: ref |= sh(d["text"])
order = sorted(T); random.Random(202612262).shuffle(order); nat, cont = [], []
for u in order:
    d = T[u]
    if u in used or len(d["text"]) < 2600 or any(t in seen for t in d["titles"]): continue
    s = sh(d["text"]); c = len(s & ref) / len(s)
    if c >= .3: continue
    nat.append(u); cont.append(c)
    if len(nat) == args.n: break
roles = {"nat": {"fitx": nat}, "gsm": {"fitx": gsm}}; allr = {x for p in V12["roles"].values() for v in p.values() for u in v for x in flat(u)}; assert not allr & (set(nat) | set(gsm)) and len(set(nat)) == len(nat)
print({p: len(x["fitx"]) for p, x in roles.items()}, "max containment", round(max(cont), 4))
if args.freeze:
    assert not os.path.exists(OUT); os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump({"protocol": "lf-v12-fitx", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "note": __doc__, "sources": {"nat": LD.SRC, "sol": "GSM8K train (MIT)"}, "roles": roles, "roles_sha256": hashlib.sha256(json.dumps(roles, sort_keys=True).encode()).hexdigest()}, open(OUT, "w"), indent=1); print("frozen")
