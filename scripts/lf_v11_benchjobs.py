"""python scripts/lf_v11_benchjobs.py <config json with models -> {arms}> <tag> <Bs> <ctxs> <seeds, e.g. 0-4> [ids,..] : exclusive timing jobs for the scheduler; one process per model x seed x B, arm order shuffled by the seed.
Every process also times the original engine (nat = Full) and the arms of the config named seq / p03 / p013 / mix* when present."""
import json, os, random, sys
c, tag, Bs, cx, sd = sys.argv[1:6]; ids = sys.argv[6].split(",") if len(sys.argv) > 6 else None; C = json.load(open(c))["models"]; F = json.load(open("configs/lf_v10/freeze.json"))["models"]; J = []; a, b = map(int, sd.split("-")); PY = "$LF_PY_KVP"
for m, q in C.items():
    A = dict(q.get("arms", q)); A.pop("base", None); A = {k: v for k, v in A.items() if ids is None or k in ids}; A["base"] = F[m]["arms"]["base"]
    for s in range(a, b + 1):
        for B in Bs.split(","):
            L = [f"{k}={v}" for k, v in A.items()] + ["nat"]; random.Random(f"{s}|{B}").shuffle(L); t = ";".join(L)
            J.append(dict(name=f"{tag}_r{s}_{m}_b{B}", solo=True, mem=130, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} {PY} scripts/lf_v11_bench.py --model {m} --Bs {B} --ctxs {cx} --arms '{t}' --out $LF_RAW/lf_v11/bench/{tag}_r{s}_{m}_b{B}.json"))
random.Random(0).shuffle(J); open(f"configs/lf_v11/bench_{tag}.jobs", "w").write("\n".join(map(json.dumps, J)) + "\n"); os.makedirs(os.environ["LF_RAW"] + "/lf_v11/bench", exist_ok=True); print(len(J), "jobs")
