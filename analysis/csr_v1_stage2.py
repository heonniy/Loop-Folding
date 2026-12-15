"""csr-v1 stage-2 finalist freeze + job generator (pre-declared selection rules; never reads test outcomes).

Budget deviation (recorded in RUN_STATUS_CSR_V1.md): the closed-loop dev pilot was dropped; finalists are chosen on the
policy-v1 DEV documents' LOCAL normalized residual (energy-weighted aggregate, results/csr_v1/CSR1/csr1_fits.json).

Per model, three arms answer the architecture question, each at the level (L1 global | L2 depth-binned) with the lower
dev aggregate residual:
  common     = best of {C1 [d, cu], C16 [d, b16]}          (model-agnostic state basis)
  structural = best of {S1 [d, S], Sx [S], H1 [d, W_h d]}   (architecture-derived direction only)
  combined   = CS [d, S, b16]
plus controls A1 [d] (scalar) and R1 [d, R] (rank-matched random direction), and ONE model-specific constraint variant
(Huginn: structural ~l0.5 damping; Ouro: combined ~ret weighted-sphere retraction; Dory: none).
Fresh-test window jobs reuse the c2 ctl positions (same docs, npos, pos_seed) so every arm is paired with Jacobi.
CSR4 own-cache replay compares Jacobi / prior frozen / structural / combined / common at identical static W/K/S.
"""
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
FITS = json.load(open(f"{ROOT}/results/csr_v1/CSR1/csr1_fits.json"))
FAM = {"huginn": "huginn", "ouro14t": "ouro", "ouro26t": "ouro", "dory": "dory"}
PY = {"huginn": "$LF_PY_KVP", "ouro14t": "$LF_PY_KVP", "ouro26t": "$LF_PY_KVP", "dory": "$LF_PY_LF"}
PROF = "$LF_RAW/csr_v1/profiles/{m}_csr.pt"
GRID = {"huginn": "0:8,16:8,0:16", "d4": "0:4,0:3,0:2,1:3,1:2,2:2,3:1"}
PRIOR = {"huginn": "v4:w5it1_off_T_c0.75~l0.25", "ouro14t": "v3:ret_a_lin_urxp", "ouro26t": "v3:ret_a_lin_urxp",
         "dory": "v3:rw_lin_urxp"}
PPROF = {"huginn": "$LF_RAW/corrop/v5/profiles/huginn_w5it1.pt,$LF_RAW/corrop/v4/profiles/huginn_whd_dev.pt,"
                   "$LF_RAW/corrop/v3/profiles/huginn_b.pt",
         "ouro14t": "$LF_RAW/corrop/v3/profiles/ouro14t_dagb.pt", "ouro26t": "$LF_RAW/corrop/v3/profiles/ouro26t_b.pt",
         "dory": "$LF_RAW/corrop/v3/profiles/dory_b.pt"}
ITEMS = {"huginn": "w8K3=8:3+;w8K2=8:2+;w4K2=4:2+", "ouro14t": "s13_12=1:1/3:2;s13_11=1:1/3:1;w4K2=4:2",
         "ouro26t": "s13_12=1:1/3:2;s13_11=1:1/3:1;w4K2=4:2", "dory": "w4K2=4:2;w4K1=4:1;s13_11=1:1/3:1"}


def best(m, arms):
    f = FITS["models"][m]["fits"]
    c = [(f[f"{a}_{lv}"]["dev"]["agg"], f"{a}_{lv}") for a in arms for lv in ("L1", "L2")
         if f"{a}_{lv}" in f and f[f"{a}_{lv}"].get("dev")]
    return min(c) if c else (None, None)


FIN, J = {}, []
for m in FITS["models"]:
    sel = {"common": best(m, ["C1", "C16"]), "structural": best(m, ["S1", "Sx"] + (["H1"] if m == "huginn" else [])),
           "combined": best(m, ["CS"]), "scalar": best(m, ["A1"]), "random_ctl": best(m, ["R1"])}
    meth = {k: f"v3:csr_{v[1]}" for k, v in sel.items() if v[1]}
    if FAM[m] == "huginn" and "structural" in meth:
        meth["structural_damped"] = meth["structural"] + "~l0.5"
    if FAM[m] == "ouro" and "combined" in meth:
        meth["combined_ret"] = meth["combined"] + "~ret"
    FIN[m] = {"arms": meth, "dev_agg_resid": {k: v[0] for k, v in sel.items()}, "prior": PRIOR[m]}
    g = "huginn" if m == "huginn" else "d4"
    drv = "8:3" if m == "huginn" else "2:1"
    nsh, nd = (4, 16) if m == "huginn" else (2, 24)
    rec = meth.get("structural" if m == "huginn" else "combined", "")
    for ds, pn in (("nat", "nat"), ("gsm", "sol")):
        for s in range(nsh):
            J.append({"name": f"c2fit_{m}_{ds}_s{s}", "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {PY[m]} scripts/csr_v1_window.py "
                      f"--model {m} --docset {ds} --panel {pn} --role test --split csr --n_docs {nd} --npos 4 --grid {GRID[g]} "
                      f"--src nat --drv {drv} --methods '{','.join(meth.values())}' --profile {PROF.format(m=m)} --pairs jac "
                      f"--kx 4 --pcont 1 --rec_methods '{rec}' --rec_k 1,2 --pos_seed csr1 --exp c2 --tag fit --shard {s}/{nsh}"})
    rm = ",".join(x for x in ["jac", PRIOR[m], meth.get("structural"), meth.get("combined"), meth.get("common")] if x)
    nsh4 = 4 if m == "huginn" else 2
    for ds, pn in (("nat", "nat"), ("gsm", "sol")):
        for s in range(nsh4):
            J.append({"name": f"r4_{m}_{ds}_s{s}", "cmd": f"CUDA_VISIBLE_DEVICES={{GPU}} {PY[m]} scripts/policy_v1_replay.py "
                      f"--model {m} --docset {ds} --panel {pn} --role test --split csr --ns csr_v1 --n_docs 16 --N 128 "
                      f"--items '{ITEMS[m]}' --methods '{rm}' --policies full --dtype bf16 "
                      f"--profile {PROF.format(m=m)},{PPROF[m]} --exp r4 --tag main --shard {s}/{nsh4}"})
os.makedirs(f"{ROOT}/configs/csr_v1/jobs", exist_ok=True)
open(f"{ROOT}/configs/csr_v1/jobs/wave3_final.jobs", "w").write("".join(json.dumps(j) + "\n" for j in J))
json.dump({"rule": __doc__, "fits_source": "results/csr_v1/CSR1/csr1_fits.json", "finalists": FIN},
          open(f"{ROOT}/configs/csr_v1/finalists.json", "w"), indent=1)
print(len(J), json.dumps(FIN, indent=1))
