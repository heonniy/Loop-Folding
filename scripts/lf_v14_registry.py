"""configs/lf_v14/registry.json: sha256 of everything the test depends on, taken on the machine that runs it, before the test split is opened.   python scripts/lf_v14_registry.py [--check]"""
import glob, hashlib, json, os, re, sys, time
RAW = os.environ["LF_RAW"]; W = [json.load(open(f"configs/lf_v14/waves/{w}.json"))["models"] for w in ("test", "test2", "lg512", "lg2048")]; B = json.load(open("configs/lf_v14/bench.json"))["models"]
h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa
code = sorted(set(glob.glob("src/loopfold/*.py") + glob.glob("scripts/lf_v14_*.py") + glob.glob("tests/lf_v14_*.py") + ["scripts/lf_v7_roll.py", "scripts/lf_v14_submit.sh"])); conf = [f"configs/lf_v14/{x}" for x in ("splits/docs.json", "freeze.json", "controls.json", "bench.json", "waves/val.json", "waves/test.json", "waves/test2.json", "waves/lg512.json", "waves/lg2048.json")] + ["analysis/lf_v14/val_select.json", "analysis/lf_v14/power.json"]
arms = {m: {k: v for d in [x[m].get("arms", x[m]) for x in W + [B]] for k, v in d.items()} for m in W[0]}; keys = {m: sorted({t for v in a.values() for q in re.findall(r"(?:cal|md|fl|nx|ne|kq|rt|bm|hm)=([^:|~&@/]*)", v) for t in [q.split("+")[0]] if t}) for m, a in arms.items()}
coef = {f"{v}/{m}/{k}.pt": h(p) for m, ks in keys.items() for k in ks for v in ("lf_v11", "lf_v12", "lf_v13", "lf_v14") for p in [f"{RAW}/{v}/coef/{m}/{k}.pt"] if os.path.exists(p)}
now = dict(files={f: h(f) for f in code + conf if f != "scripts/lf_v14_registry.py"}, coef=coef, keys=keys, arms=arms); F = "configs/lf_v14/registry.json"
if "--check" in sys.argv:
    o = json.load(open(F)); bad = [k for s in ("files", "coef") for k in {**o[s], **now[s]} if o[s].get(k) != now[s].get(k)]; print("changed since the freeze:", bad)
else:
    miss = {m: [k for k in ks if not any(c.endswith(f"/{m}/{k}.pt") for c in coef)] for m, ks in keys.items()}; json.dump(dict(frozen_at=time.strftime("%F %T"), stage="before any model evaluation on the test split", sampling="deterministic teacher forcing, no sampling; Huginn s0 seed = stable_int('pv1seed|' + document id) mod 2^31; bootstrap / sign-flip seeds are in lf_v14_verdict.py", **now), open(F, "w"), indent=1); print(len(now["files"]), "files", len(coef), "coefficient files; keys without a file:", miss)
