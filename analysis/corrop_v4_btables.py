"""Markdown tables from corrop_v4_obs_report JSONs (B1 oracle / deployable / G6, B2 probes, G5 downstream).

python analysis/corrop_v4_btables.py results/corrop_v4/B/b1_pilot_policydev.json [more.json ...]
"""
import json
import sys

LATE = "late_small_m (i>=16, 1e-3<=m<0.1)"
STRATA = ["all", LATE, "1e-2<=m<0.1", "0.1<=m<1", "m>=1", "depth 0-7", "depth 8-15", "depth 16-23", "depth 24-31"]
SHORT = {"all": "all", LATE: "late small-m", "1e-2<=m<0.1": "m .01-.1", "0.1<=m<1": "m .1-1", "m>=1": "m>=1",
         "depth 0-7": "d0-7", "depth 8-15": "d8-15", "depth 16-23": "d16-23", "depth 24-31": "d24-31"}
OR = ["G0", "G1_alone", "G2_alone", "G3_alone", "G4_alone", "G0+G1", "G0+G2", "G0+G3", "G0+G4", "G0+G5a_coda_prev",
      "G0+G5b_lm_sketch", "G0+R", "all_nonrandom"]


def f(v, k="mean"):
    return "-" if v is None else f"{v[k]:.3f}"


for path in sys.argv[1:]:
    r = json.load(open(path))
    print(f"\n### {path}  (pairs {r['n_pairs']}, problems {r['n_problems']})\n")
    st = [s for s in STRATA if s in r["oracle_energy"]]
    print("Oracle explained energy of T (mean of per-pair projection onto the span; offline oracle, NOT deployable)\n")
    print("| span | " + " | ".join(SHORT[s] for s in st) + " |")
    print("|---|" + "---|" * len(st))
    for g in OR:
        if g in r["oracle_energy"]["all"]:
            print(f"| {g} | " + " | ".join(f(r["oracle_energy"][s].get(g)) for s in st) + " |")
    print("\nDeployable fixed-coefficient families: 2-fold group-heldout relative vector error (Jacobi = 1)\n")
    print("| family | " + " | ".join(SHORT[s] for s in st) + " |")
    print("|---|" + "---|" * len(st))
    for fam, v in r["deployable"].items():
        print(f"| {fam} | " + " | ".join(f(v.get(s, {}).get("heldout_rel_err")) for s in st) + " |")
    print("\nSingle-vector oracle energy (all pairs / late small-m)\n")
    sv = r["single_vector_energy"]
    top = sorted(sv["all"], key=lambda k: -sv["all"][k]["mean"])[:10]
    print("| vector | all | late small-m |\n|---|---|---|")
    for k in top:
        print(f"| {k} | {f(sv['all'][k])} | {f(sv.get(LATE, {}).get(k))} |")
    if r.get("g6"):
        print("\nG6 shared low-rank: T-basis energy / reduced-rank (d+Whd) heldout error\n")
        print("| depth band | r16 E | r64 E | r256 E | RRR(d+Whd) r16 | r64 | r256 |\n|---|---|---|---|---|---|---|")
        for band, v in r["g6"].items():
            print(f"| {band} | {f(v.get('T_basis_r16_energy'))} | {f(v.get('T_basis_r64_energy'))} | "
                  f"{f(v.get('T_basis_r256_energy'))} | {f(v.get('rrr_d+Whd_r16_heldout_rel_err'))} | "
                  f"{f(v.get('rrr_d+Whd_r64_heldout_rel_err'))} | {f(v.get('rrr_d+Whd_r256_heldout_rel_err'))} |")
    if r.get("b2"):
        print("\nB2 frozen-nonlinearity / JVP probes (relative error of the linear prediction of T, median)\n")
        print("| regime | frozen all | free norm | free attn-softmax | free SiLU gate | FD lin_err | cos(Whd,T) | cos(d,T) |")
        print("|---|---|---|---|---|---|---|---|")
        for reg, v in r["b2"].items():
            print(f"| {reg} | {f(v.get('frz_all'), 'median')} | {f(v.get('free_norm'), 'median')} | "
                  f"{f(v.get('free_attn'), 'median')} | {f(v.get('free_gate'), 'median')} | "
                  f"{f(v.get('lin_err'), 'median')} | {f(v.get('cos_Whd_T'), 'median')} | {f(v.get('cos_d_T'), 'median')} |")
        for reg, v in r["b2"].items():
            if "branch_mean" in v:
                print(f"\nbranch norms relative to ||T|| ({reg}): " + "; ".join(
                    f"{b} attn {x['attn_rel']:.3f} mlp {x['mlp_rel']:.3f} cos {x['cos_attn_mlp']:.3f}"
                    for b, x in v["branch_mean"].items()))
    if r.get("g5"):
        print("\nG5 downstream (remaining depths + coda + head) Fisher sensitivity\n")
        print("| regime | E(d,u,Whd) | E(G0+G2) | residual/T sensitivity (median) |\n|---|---|---|---|")
        for reg, v in r["g5"].items():
            print(f"| {reg} | {f(v.get('E_duWhd'))} | {f(v.get('E_G0G2'))} | "
                  f"{f(v.get('residual_over_T_sensitivity'), 'median')} |")
