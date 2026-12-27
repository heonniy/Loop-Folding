"""configs/lf_v14/freeze.json (picks) + configs/lf_v14/controls.json -> waves/test.json, test2.json, lg512.json, lg2048.json and bench.json, written once and committed before the test split is opened.
python scripts/lf_v14_testset.py --n 800
test   n documents per panel (n fixed here from analysis/lf_v14/power.json), own history: base (lf_v9), N, N_P (H off), B13, Full on the same engine (seq), the sequential alternatives, the primary arm, its one-element
       reversions and the best single improvement (controls.json -> full), the 5-lane choice, the R choice with its everywhere-corrected partner, and on Ouro the fixed chained K1 K2 yy yz of S1 (secondary tests).
test2  the first 256 of them: controls.json -> first (shuffled / constant / delayed selection, objective, sign, other token ..). Descriptive.
long   both panels, 48 composites, the same 128 scored tokens after 512 / 2048 tokens of prefix.      bench  every arm that carries a quality-time claim; off (no P, no H, no K) and N_P give the parts by difference."""
import json, sys
n = int(sys.argv[sys.argv.index("--n") + 1]); assert 512 <= n <= 800; json.load(open("analysis/lf_v14/power.json"))
Z = json.load(open("configs/lf_v14/freeze.json"))["models"]; C = json.load(open("configs/lf_v14/controls.json")); R = json.load(open("configs/lf_v13/waves/test.json"))["models"]; S1 = json.load(open("configs/lf_v14/waves/s1.json"))["models"]; W, W2, L, B = {}, {}, {}, {}
for m, z in Z.items():
    ref = {k: v for k, v in R[m]["arms"].items() if k in ("N", "N_P", "seq", "p013", "mix13", "mix20")}; ref["B13"] = R[m]["arms"][R[m]["pick"]]; assert ref["N"] == z["arms"]["N"] and ref["B13"] == z["arms"]["B13"], m
    fr = {q: z["arms"][q] for q in (z["pick"], z["pick5"], z["r_pick"], z["r_partner"]) if q}; aux = {k: S1[m]["arms"][k] for k in ("K1", "K2", "yy", "yz")} if m != "huginn" else {}; full, first = C[m]["full"], C[m]["first"]
    A = {}
    for d in (ref, fr, full, aux):
        for k, v in d.items(): assert A.get(k, v) == v, (m, k, "two definitions"); A[k] = v
    assert not set(first) & set(A), m; W[m] = dict(arms=A, pick=z["pick"], pick5=z["pick5"], r_pick=z["r_pick"], r_partner=z["r_partner"], roles=C[m].get("roles", {})); W2[m] = dict(arms=first); L[m] = {**ref, **fr, **full}
    B[m] = dict(arms={**ref, **fr, **full, "off": "w8s4||||mix0.5" if m == "huginn" else "O13||||"})
def put(f, o): assert not __import__("os").path.exists(f), "frozen already"; json.dump(o, open(f, "w"), indent=1)  # noqa
SH, BD = dict(ouro14t=32, ouro26t=32, huginn=16), dict(ouro14t=32, ouro26t=16, huginn=8); CH = dict(ouro14t=3, ouro26t=3, huginn=4)      # larger batches, fewer arms per process: 1.8x / 1.3x faster at the same memory
put("configs/lf_v14/waves/test.json", dict(role="test", n_docs=n, question=__doc__, falsify="see lf_v14_verdict.py", chunk=CH, shard=SH, bd=BD, models=W))
put("configs/lf_v14/waves/test2.json", dict(role="test", n_docs=256, question=__doc__, falsify="descriptive", chunk=CH, shard=SH, bd=BD, models=W2))
for k in (512, 2048): put(f"configs/lf_v14/waves/lg{k}.json", dict(role="long", n_docs=48, P=2048, N=128, script="lf_v14_long.py", env="LF_KEEP=512 " if k == 512 else "", chunk=dict(ouro14t=4, ouro26t=2, huginn=2), bd=dict(ouro14t=4, ouro26t=4, huginn=2), shard=dict(ouro14t=24, ouro26t=16, huginn=16), question=__doc__, models=L))
put("configs/lf_v14/bench.json", dict(models=B)); print({m: (list(q["arms"]), list(W2[m]["arms"])) for m, q in W.items()})
