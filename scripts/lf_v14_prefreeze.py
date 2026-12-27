"""before the freeze commit: (1) smoke of every test / test2 string on 8 dev documents (waves/smk6.json), (2) graph and causal gates of the frozen picks, the R and 5-lane picks (gate9.jobs).   python scripts/lf_v14_prefreeze.py"""
import json, os
T, T2 = [json.load(open(f"configs/lf_v14/waves/{w}.json"))["models"] for w in ("test", "test2")]; PY = os.environ.get("LF_PY_KVP", "python")
json.dump(dict(role="dev", n_docs=8, chunk=dict(ouro14t=6, ouro26t=5, huginn=3), models={m: dict(arms={**{k: v for k, v in q["arms"].items() if k not in ("N", "N_P", "seq", "p013", "mix13", "mix20", "K1", "K2", "yy", "yz")}, **T2[m]["arms"]}) for m, q in T.items()}), open("configs/lf_v14/waves/smk6.json", "w"), indent=1)
J = []
for m, q in T.items():
    for k in dict.fromkeys(x for x in (q["pick"], q["r_pick"], q["pick5"]) if x):
        for part in ("graph --sub 0/1", "causal"):
            J.append(dict(name=f"gate9_{m}_{part.split()[0]}_{k}", mem=75 if m == "huginn" else 40, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} tests/lf_v14_checks.py --model {m} --part {part} --arms '{q['arms'][k]}'"))
open("configs/lf_v14/gate9.jobs", "w").write("\n".join(map(json.dumps, J)) + "\n"); print(len(J), [j["name"] for j in J])
