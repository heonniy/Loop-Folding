"""C1F frozen-split integrity (run on the host after scripts/c1f_freeze.py; reads only configs/c1f/*.json and the
frozen Cat0 selection). Checks: role sizes, group-disjointness across roles (incl. cross-dataset groups), discovery vs
heldout provenance, nested-subset prefix property, LODO target exclusion, position validity, manifest hashes, and
determinism (re-freeze into a temp dir must give identical roles/positions).
python tests/test_c1f_split.py [--refreeze]   (env LF_PY_KVP / LF_PY_LF: interpreters of the kvp / lf envs)
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(__file__), "..")
SEL = json.load(open(f"{ROOT}/configs/selection.json"))["selection"]
DISC = {u for d in SEL.values() for u in d["discovery"]}
HOLD = {u for d in SEL.values() for u in d["heldout"]}
ok = True


def check(cond, msg):
    global ok
    if not cond:
        ok = False
        print("FAIL", msg)


files = sorted(glob.glob(f"{ROOT}/configs/c1f/split_*.json"))
files = [f for f in files if not f.endswith("split_manifest.json")]
for f in files:
    s = json.load(open(f))
    m, R = s["model"], s["roles"]
    g = s["group"]
    for role, n in (("fit", 200), ("cal", 100), ("test", 200), ("policy", 100)):
        check(len(R[role]) == n, f"{m} {role} size {len(R[role])} != {n}")
        check(len(set(R[role])) == len(R[role]), f"{m} {role} duplicates")
    owner = {}
    for role, us in R.items():
        for u in us:
            check(owner.setdefault(g[u], role) == role, f"{m} group {g[u]} in {owner[g[u]]} and {role}")
    check(all(u in DISC for u in R["fit"] + R["cal"]), f"{m} fit/cal must be discovery")
    check(all(u in HOLD for u in R["test"] + R["policy"]), f"{m} test/policy must be heldout")
    for seed, sub in s["nested_fit"].items():
        sizes = sorted(sub, key=int)
        for a, b in zip(sizes, sizes[1:]):
            check(sub[b][:int(a)] == sub[a], f"{m} nested seed {seed} {a}->{b} not a prefix")
        check(all(u in R["fit"] for u in sub[sizes[-1]]), f"{m} nested outside fit")
    for tgt, fo in s["lodo"].items():
        tg = {g[u] for u in R["test"] if s["meta"][u]["ds"] == tgt}
        check(not any(s["meta"][u]["ds"] == tgt for u in fo["fit"] + fo["cal"]), f"{m} lodo {tgt} leaks target ds")
        check(not ({g[u] for u in fo["fit"] + fo["cal"]} & tg), f"{m} lodo {tgt} shares groups with target test")
    for u, p in s["positions"].items():
        lo, hi = p["P"], p["P"] + p["G"] - 2
        check(all(lo <= t <= hi for t in p["pos"]), f"{m} {u} position outside generation")
        check(len(p["pos"]) == len(set(p["pos"])) and 1 <= len(p["pos"]) <= 8, f"{m} {u} positions")
    print(f"{m}: roles {[len(R[r]) for r in ('fit', 'cal', 'test', 'policy')]} groups {len(set(g.values()))} "
          f"cross-dataset pairs {len(s['grouping']['cross_dataset_pairs'])} massive {s['massive_coords']['coords']}")
man = f"{ROOT}/configs/c1f/split_manifest.json"
if os.path.exists(man):
    M = json.load(open(man))
    for f in files:
        s = json.load(open(f))
        h = hashlib.sha256(json.dumps(s["roles"], sort_keys=True).encode()).hexdigest()
        check(M["models"][s["model"]]["sha256"] == h, f"{s['model']} manifest hash mismatch")
if "--refreeze" in sys.argv:
    d = tempfile.mkdtemp()
    for f in files:
        s = json.load(open(f))
        env = "lf" if s["model"] == "dory" else "kvp"
        py = os.environ.get(f"LF_PY_{env.upper()}", sys.executable)  # interpreter of the model's env
        subprocess.run([py, f"{ROOT}/scripts/c1f_freeze.py", "--model", s["model"], "--outdir", d], check=True,
                       capture_output=True)
        s2 = json.load(open(f"{d}/split_{s['model']}.json"))
        check(s2["roles"] == s["roles"] and s2["positions"] == s["positions"], f"{s['model']} re-freeze differs")
        print(f"{s['model']}: re-freeze identical = {s2['roles'] == s['roles'] and s2['positions'] == s['positions']}")
print("ALL PASSED" if ok else "FAILURES")
sys.exit(0 if ok else 1)
