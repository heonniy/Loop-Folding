"""configs/lf_v12/registry.json: every registered wave (role, documents, question, what would falsify it, arms) and the hashes of the frozen files.   python scripts/lf_v12_registry.py"""
import glob, hashlib, json, os
W = {}
for f in sorted(glob.glob("configs/lf_v12/waves/*.json")):
    c = json.load(open(f)); W[os.path.basename(f)[:-5]] = dict(role=c["role"], n_docs=c["n_docs"], question=c.get("question"), falsify=c.get("falsify"), arms={m: list(A.get("arms", A)) for m, A in c["models"].items()})
fz = ["configs/lf_v12/freeze.json", "configs/lf_v12/bench.json", "configs/lf_v12/splits/docs.json"] + [f"configs/lf_v12/waves/{w}.json" for w in ("val", "test", "test2", "lg512", "lg2048")] + [f"scripts/lf_v12_{s}.py" for s in ("select", "testset", "verdict", "extra", "roll", "long", "agg", "bench")] + ["src/loopfold/lf_v12_rig.py"]
json.dump(dict(frozen={f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in fz}, waves=W), open("configs/lf_v12/registry.json", "w"), indent=1); print(len(W), "waves", len(fz), "frozen files")
