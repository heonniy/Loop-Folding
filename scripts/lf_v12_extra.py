"""configs/lf_v12/freeze.json + waves/test{,2}.json -> the long-context waves (lg512, lg2048) and the timing config, fixed together with the test waves.   python scripts/lf_v12_extra.py
long: nat, 48 composites, the same 128 scored tokens after 512 / 2048 tokens of prefix. S, I, N, N_P, V11 R / E, Full on this engine, sequential alternatives.
timing: every arm that carries a quality-time claim: S, I, C, N, N_P, R11, E11, seq, sequential alternatives, off, delayed bank 3 (Ouro)."""
import json
A, B = (json.load(open(f"configs/lf_v12/waves/{w}.json")) for w in ("test", "test2")); L, T = {}, {}
for m, M in A["map"].items():
    X = {**A["models"][m], **B["models"][m]}; alt = [n for n in ("p03", "p013", "mix8", "mix13", "mix20", "mix32") if n in X]; f = lambda ns: {n: X[n] for n in dict.fromkeys(ns) if n in X}  # noqa
    L[m] = f([M["S"], M["I"], "N", "N_P", "R11", "E11", "seq"] + alt); T[m] = dict(arms=f([M["S"], M["I"], M["C"], "N", "N_P", "R11", "E11", "seq"] + alt + ["off", "S_dxk", "R11_dxk", "E11_dxk"]))
for k in (512, 2048):
    json.dump(dict(role="long", n_docs=48, panels=["nat"], P=2048, N=128, script="lf_v12_long.py", env="LF_KEEP=512 " if k == 512 else "", chunk=dict(ouro14t=4, ouro26t=2, huginn=2), bd=dict(ouro14t=4, ouro26t=4, huginn=2), shard=dict(ouro14t=24, ouro26t=16, huginn=16), question=__doc__, falsify="S not below R11", models=L), open(f"configs/lf_v12/waves/lg{k}.json", "w"), indent=1)
json.dump(dict(models=T), open("configs/lf_v12/bench.json", "w"), indent=1); print({m: (len(L[m]), len(T[m]["arms"])) for m in L})
