"""configs/lf_v14/freeze.json (picks) + configs/lf_v14/controls.json -> waves/test.json, test2.json, lg512.json, lg2048.json and bench.json, written once and committed before the test split is opened.   python scripts/lf_v14_testset.py
test   512 documents per panel, own history: base, N, N_P (H off), the lf_v12 S pick, Full on the same engine (seq), the sequential alternatives, the primary arm.
test2  the first 256 of them: the controls of controls.json (paired with N and the pick of test on the same documents;
       state dependence, structure, map, transfer of the corrected middle state, L2 instead of KL, correct-token fit, sign, other token, predictor x corrector cells). Controls are descriptive.
long   nat, 48 composites, the same 128 scored tokens after 512 / 2048 tokens of prefix.      bench  every arm that carries a quality-time claim; off (no P, no H) and N_P give the time of the backbone, of P and of H by difference."""
import json, os
Z = json.load(open("configs/lf_v14/freeze.json"))["models"]; C = json.load(open("configs/lf_v14/controls.json")); R = json.load(open("configs/lf_v14/waves/rp.json"))["models"]; W, W2, L, B = {}, {}, {}, {}
for m, z in Z.items():
    ref = R[m].get("arms", R[m]); pick = {z["pick"]: z["arms"][z["pick"]]}; assert ref["N"] == z["arms"]["N"] and not set(C.get(m, {})) & (set(ref) | set(pick)), m; W[m] = dict(arms={**ref, **pick}, pick=z["pick"]); W2[m] = dict(arms=C[m]); L[m] = {**ref, **pick}; B[m] = dict(arms={**ref, **pick, "off": "w8s4||||mix0.5" if m == "huginn" else "O13||||", **{k: v for k, v in C.get(m, {}).items() if k == "c_x"}})
CH = dict(ouro14t=13, ouro26t=7, huginn=6)
def put(f, o): assert not os.path.exists(f), "frozen already"; json.dump(o, open(f, "w"), indent=1)  # noqa
put("configs/lf_v14/waves/test.json", dict(role="test", n_docs=512, question=__doc__, falsify="see lf_v14_verdict.py", chunk=CH, shard=dict(ouro14t=64, ouro26t=32, huginn=16), bd=dict(ouro14t=8, ouro26t=8, huginn=4), models=W))
put("configs/lf_v14/waves/test2.json", dict(role="test", n_docs=256, question=__doc__, falsify="descriptive", chunk=dict(ouro14t=11, ouro26t=5, huginn=6), shard=dict(ouro14t=64, ouro26t=32, huginn=16), bd=dict(ouro14t=8, ouro26t=8, huginn=4), models=W2))
for k in (512, 2048): put(f"configs/lf_v14/waves/lg{k}.json", dict(role="long", n_docs=48, panels=["nat"], P=2048, N=128, script="lf_v14_long.py", env="LF_KEEP=512 " if k == 512 else "", chunk=dict(ouro14t=4, ouro26t=2, huginn=2), bd=dict(ouro14t=4, ouro26t=4, huginn=2), shard=dict(ouro14t=24, ouro26t=16, huginn=16), question=__doc__, models=L))
put("configs/lf_v14/bench.json", dict(models=B)); print({m: (list(q["arms"]), list(W2[m]["arms"])) for m, q in W.items()})
