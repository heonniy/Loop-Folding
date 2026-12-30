"""python scripts/lf_v16_freeze.py --pick pick.json      (on the server, before MATH-500 is opened)
pick.json: {"profiles": {family: allowed overrides}, "arms": {model: ours}}.  Writes configs/lf_v16/frozen.json (same schema as plan.json) and frozen_detail.json (arms, coefficient and source hashes, versions).  Refuses to run once a test file exists."""
import argparse, glob, hashlib, json, os, platform, subprocess, sys
ap = argparse.ArgumentParser(); ap.add_argument("--pick"); a = ap.parse_args(); R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); RAW = os.environ["LF_RAW"]; sys.path.insert(0, R + "/scripts"); import lf_v16_check as K  # noqa: E401,E402
assert not glob.glob(f"{RAW}/lf_v16/gen/*/*/test/*.json"), "MATH-500 has been opened"; p = json.load(open(a.pick)); P = json.load(open(R + "/configs/lf_v16/plan.json")); ok = {"memory", "topk", "kv_rule"}; user = {("huginn", "hidden_gain"): 1.0}      # user: changes to the plan that the user approved before the freeze (12-30)
for f, o in p["profiles"].items(): assert all(k in ok or user.get((f, k)) == v for k, v in o.items()), o; P["profiles"][f].update(o)
K.matrix(P); sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
for m, c in p["arms"].items():
    q = P["profiles"][P["models"][m]]; assert c["wins"] == q["windows"] and c["P"]["M"] == q["memory"] and c["P"]["k"] == q["topk"] and c["P"]["lam"] == q["ridge"] and c["H"] and c["K"], m
co = {m: {f"{k}.pt": sha(f"{RAW}/lf_v16/coef/{m}/{k}.pt") for k in sorted({c["P"]["int"], c["H"]["key"], *[r[1] for r in c["K"].values() if r[0] == "ridge"]})} for m, c in p["arms"].items()}
json.dump(P, open(R + "/configs/lf_v16/frozen.json", "w"), indent=1)
src = {f: sha(f"{R}/{f}") for f in ["configs/lf_v16/frozen.json", "configs/lf_v15/tasks.json", *["scripts/" + x for x in ("lf_v16_gen.py", "lf_v16_grade.py", "lf_v16_observe.py", "lf_v16_check.py", "lf_v7_roll.py")], *[os.path.relpath(x, R) for x in glob.glob(R + "/src/loopfold/**/*.py", recursive=True)]]}
sys.path.insert(0, R + "/src"); from loopfold import lf_v15_tasks as T  # noqa: E402
data = dict(math500=hashlib.sha256(json.dumps(T.load("math500"), sort_keys=True, ensure_ascii=False).encode()).hexdigest())
env = {k: subprocess.run([os.environ[v], "-c", "import torch,transformers,platform;print(torch.__version__,transformers.__version__,platform.python_version())"], capture_output=True, text=True).stdout.split() for k, v in (("ouro_huginn", "LF_PY_KVP"), ("dory", "LF_PY_LF"))}
import torch, transformers  # noqa: E401,E402
json.dump(dict(data=data, env=env, arms={m: {"ours": c} for m, c in p["arms"].items()}, coef=co, source=dict(sorted(src.items())), gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__, python=platform.python_version(), seed="v15|<id>"), open(R + "/configs/lf_v16/frozen_detail.json", "w"), indent=1); json.dump({m: {"ours": c} for m, c in p["arms"].items()}, open(R + "/configs/lf_v16/frozen_arms.json", "w"), indent=1); print("FROZEN", {m: len(v) for m, v in co.items()}, len(src), "source files")
