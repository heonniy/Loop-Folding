"""frozen document roles of lf_v15 (ids and hashes only): cal (coefficient fits), dev_a (screening), dev_b (confirmation) from sets separate from the three evaluation sets, with exact and 8-gram overlap checks.
evaluation order = one fixed shuffle (seed 15), so that any prefix is the same for every model and method."""
import glob, hashlib, json, os, random, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT + "/src")
from loopfold import lf_v15_tasks as T
used = set()
for f in glob.glob(f"{ROOT}/configs/lf_v1[1-4]/splits/docs.json"):
    for q in json.load(open(f))["roles"].values():
        for v in q.values():
            for u in v: used |= set(u.split(":", 1)[-1].split("+"))
tests = {k: T.load(k) for k in ("math500", "humaneval")}
if os.path.exists(f"{T.D15}/gpqa_diamond.csv"): tests["gpqa"] = T.load("gpqa")
G = [(u, T.grams(i["question"])) for k in tests.values() for u, i in k.items()]; inv = {}
for u, g in G:
    for x in g: inv.setdefault(x, set()).add(u)
out, rep = {"dev": {}, "test": {}}, {}
for ds, n in (("mathdev", (192, 64, 128)), ("scidev", (192, 64, 128)), ("codedev", (192, 64, 128))):
    its = T.load(ds); bad = 0; keep = []
    for u in sorted(its):
        if u in used: continue
        g = T.grams(its[u]["question"]); hit = {}
        for x in g:
            for t in inv.get(x, ()): hit[t] = hit.get(t, 0) + 1
        if any(h >= max(3, .2 * len(g)) for h in hit.values()): bad += 1; continue
        keep.append(u)
    random.Random(f"15|{ds}").shuffle(keep); a, b, c = n; out["dev"][ds] = dict(cal=keep[:a], dev_a=keep[a:a + b], dev_b=keep[a + b:a + b + c]); rep[ds] = dict(available=len(keep), dropped_overlap=bad, dropped_used_before=len(set(its) & used))
for k, v in tests.items():
    o = sorted(v); random.Random(f"15|{k}").shuffle(o); out["test"][k] = o
out["report"] = rep; out["sha256"] = hashlib.sha256(json.dumps([out["dev"], out["test"]]).encode()).hexdigest(); out["question_sha"] = {k: hashlib.sha256("|".join(hashlib.sha256(T.norm(v[u]["question"]).encode()).hexdigest() for u in out["test"][k]).encode()).hexdigest()[:16] for k, v in tests.items()}
os.makedirs(f"{ROOT}/configs/lf_v15", exist_ok=True); json.dump(out, open(f"{ROOT}/configs/lf_v15/tasks.json", "w"), indent=0); print(rep, {k: len(v) for k, v in out["test"].items()})
