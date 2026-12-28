"""writes configs/lf_v15/frozen.json: arms, rules and the hashes of everything the main evaluation reads. Run on the machine that holds the coefficients, before any test output is graded.
python scripts/lf_v15_freeze.py --sel <output of lf_v15_select.py --out>"""
import argparse, hashlib, json, os
from lf_v7_roll import ROOT
from loopfold.registry import MODELS
ap = argparse.ArgumentParser(); ap.add_argument("--sel"); a = ap.parse_args(); C = json.load(open(ROOT + "/configs/lf_v15/arms.json"))["models"]; S = json.load(open(a.sel)); sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
DES = dict(ouro14t="p013", ouro26t="p013", huginn="mix20", dory="p03"); CAND = dict(ouro14t=["w0123", "w013", "d013a"], ouro26t=["w0123", "w013", "d013a"], huginn=["i10", "w3"], dory=["v03a", "d03a"]); MAIN = dict(ouro14t="w0123", ouro26t="w0123", huginn="i10", dory="v03a")
seq = {m: {b: list(dict.fromkeys([DES[m]] + ([S[m]["select"][b]] if S[m]["select"][b] != "full" else []))) for b in ("1", "8")} for m in DES}
arms = {m: list(dict.fromkeys(["full"] + sum(seq[m].values(), []) + CAND[m])) for m in DES}
X = dict(ouro14t=["p012", "p03", "f013", "v013a"], ouro26t=["p012", "p023", "p03", "f013", "v013a"], huginn=["first16", "mix13", "w3", "i10", "g12", "e13", "R0"], dory=["p013", "p023", "d013a", "f03"]); X = {m: [n for n in v if n not in arms[m]] for m, v in X.items()}
coef = {}
for m in arms:
    for n in arms[m] + X[m]:
        for k in (C[m][n].get("P", "copy"), C[m][n].get("H", "0")):
            f = f"{os.environ['LF_RAW']}/lf_v15/coef/{m}/{k}.pt"
            if os.path.exists(f): coef[f"{m}/{k}"] = sha(f)
F = ["src/loopfold/lf_v15_fold.py", "src/loopfold/lf_v15_engine.py", "src/loopfold/kernels/lf_v15_kernels.py", "src/loopfold/lf_v15_tasks.py", "scripts/lf_v15_gen.py", "scripts/lf_v15_grade.py", "scripts/lf_v15_ppl.py", "scripts/lf_v15_fixed.py", "scripts/lf_v15_report.py", "scripts/lf_v15_jobs.py", "configs/lf_v15/tasks.json", "configs/lf_v15/arms.json"]
rules = dict(main="checkpoint x data set, B = 1 free generation, sum of request times over all items; saving = 1 - max(ratio to Full, ratio to every path in `sequential`); 15 % and 20 % before rounding",
             quality="accuracy or pass@1 >= Full - 1 point, truncation <= Full + 1 point, WikiText-2 PPL ratio <= 1.02", test="paired item bootstrap 10,000, seed 15; p = largest one-sided p of the cell's conditions, Holm over 4 x 3 cells",
             sequential="designated path of the plan + the fastest path that passed development (three tasks, equal weight); none passed = Full", choice="main candidate = the fastest fold whose development quality passes; a verified fold is judged by its own path at 192 items per task: w013 follows p013, which failed on both Ouro models, so w0123 (the Full path) is the main one. Huginn w3 failed at 192 items and stays as a secondary row",
             after="no candidate is changed after this file is committed",
             verified="w0123, w013, v03a, v013a repeat exact lanes and take back a wrong draft (speculative decoding inside the loop); d013a, d03a never take a token back")
out = dict(arms=arms, sequential=seq, candidates=CAND, main=MAIN, ppl_extra=X, fix_extra={}, tasks=["math500", "humaneval"], pending=["gpqa: file not received; the same arms run when it arrives"], rules=rules, select={m: S[m]["select"] for m in S}, revisions={m: getattr(MODELS[m], "revision", None) for m in arms}, coef_sha256=coef, sha256={f: sha(f"{ROOT}/{f}") for f in F})
json.dump(out, open(ROOT + "/configs/lf_v15/frozen.json", "w"), indent=1); print(json.dumps({k: out[k] for k in ("arms", "sequential", "main", "ppl_extra", "coef_sha256", "revisions")}, indent=1))
