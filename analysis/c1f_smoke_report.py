"""F0 smoke report: completeness, numerical floors, sanity of F1/F4/F7 records, cost measurements and projections
for the Phase A mechanism tier. Smoke numbers (8 problems x 2 positions) are NOT findings.

python analysis/c1f_smoke_report.py --tag smoke --out results/category1f/F0/smoke_summary.json
"""
import argparse
import glob
import json
import os
import statistics as stt
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.c1f import UidStore  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="smoke")
ap.add_argument("--split", default="fit")
ap.add_argument("--exp", default="f1-f4-f7")
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--out", required=True)
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(__file__), "..")
PLAN = json.load(open(f"{ROOT}/configs/c1f_plan.json"))


def med(x):
    x = [v for v in x if v is not None]
    return round(stt.median(x), 6) if x else None


def mx(x):
    x = [v for v in x if v is not None]
    return max(x) if x else None


rep = {"tag": args.tag, "note": "smoke tier (8 problems x 2 positions); sanity and cost only, not evidence",
       "models": {}}
for root in sorted(glob.glob(f"{args.raw}/c1f/c1f-v1/{args.split}/*/{args.exp}_{args.tag}")):
    model = root.split("/")[-2]
    cfgs = sorted(glob.glob(f"{root}/config_*.json"), key=os.path.getmtime)
    cfg = json.load(open(cfgs[-1]))
    store = UidStore(root, cfgs[-1].split("config_")[1][:-5])
    markers = [json.load(open(f)) for f in glob.glob(f"{root}/done/*.json")]
    uids = [m["uid"] for m in markers]
    val = store.validate(uids)
    rows = [r for u in val["complete"] for r in store.load_rows(u)]
    pos = [r for r in rows if r["exp"] == "pos"]
    f1 = [r for r in rows if r["exp"] == "f1"]
    f4 = [r for r in rows if r["exp"] == "f4"]
    f7 = [r for r in rows if r["exp"] == "f7"]
    npos = len(pos)
    sec = [m["sec"] for m in markers]
    rbytes = [os.path.getsize(store.paths(m["uid"])[0]) for m in markers]
    vbytes = [os.path.getsize(store.paths(m["uid"])[1]) for m in markers if m.get("vec_sha256")]
    D = PLAN["models"][model]["D"]
    mech = PLAN["tiers"]["mechanism"]
    per_pos_sec = sum(sec) / max(1, npos)
    r = {"config": cfg, "complete": len(val["complete"]), "corrupt": len(val["corrupt"]), "rows": len(rows),
         "positions": npos,
         "floors": {"zero_ctrl_rel_max": mx([max(p["zero_ctrl_rel"]) for p in pos]),
                    "f1_oracle_final_kl_max": mx([x["fin_kl"] for x in f1 if x["variant"] == "truth"]),
                    "f1_oracle_final_rel_err_max": mx([x["final_rel_err"] for x in f1 if x["variant"] == "truth"]),
                    "f1_oracle_agree_min": min([x["fin_agree"] for x in f1 if x["variant"] == "truth"], default=None),
                    "f1_identity_max": mx([x["identity"] for x in f1]),
                    # older rows lack identity_scaled: derive it exactly from mag_ratio (=||dhat||/||d||)
                    "f1_identity_scaled_max": mx([x.get("identity_scaled", None if x["identity"] is None or
                                                        x.get("mag_ratio") is None else
                                                        x["identity"] / (1 + x["mag_ratio"] ** 2)) for x in f1]),
                    "f4_zero_fin_kl_max": mx([abs(x["fin_kl"]) for x in f4 if x["cond"] == "zero"]),
                    "f4_zero_fin_kl_native_max": mx([x["fin_kl_native"] for x in f4 if x["cond"] == "zero"]),
                    "f7_zero_kl_max": mx([abs(x["kl"]) for x in f7 if x["cond"] == "zero"]),
                    "f4_negative_kl_rows": sum(1 for x in f4 if x["fin_kl"] < 0),
                    "f7_negative_kl_rows": sum(1 for x in f7 if x["kl"] < 0),
                    "f4_min_kl": min([x["fin_kl"] for x in f4], default=None),
                    "krylov_adjoint_rel_err_max": mx([x["krylov"]["adjoint_rel_err"] for x in f4 if x.get("krylov")])},
         "cost": {"sec_per_problem_median": med(sec), "sec_per_position": round(per_pos_sec, 2),
                  "peak_alloc_gb_max": mx([m.get("peak_alloc_gb") for m in markers]),
                  "rows_MB_per_position": round(sum(rbytes) / 1e6 / max(1, npos), 3),
                  "vec_MB_per_position": round(sum(vbytes) / 1e6 / max(1, npos), 3),
                  "projection_mechanism_tier": {
                      "problems": mech["profile_problems"], "positions": mech["positions"],
                      "gpu_hours": round(per_pos_sec * mech["profile_problems"] * mech["positions"] / 3600, 1),
                      "rows_GB": round(sum(rbytes) / 1e9 / max(1, npos) * mech["profile_problems"] * mech["positions"], 2),
                      "vectors_GB_if_all_saved": round(sum(vbytes) / 1e9 / max(1, npos) * mech["profile_problems"] *
                                                       mech["positions"], 1),
                      "caveat": "smoke positions are not length-matched to the full tier; Krylov only at the smoke "
                                "anchors; the reduced magnitude panel was used"}},
         "sanity": {}}
    # F1: median relative error by predictor at k=1 (variant est), middle anchor
    mid = sorted({x["anchor"] for x in f1})[len({x["anchor"] for x in f1}) // 2] if f1 else None
    r["sanity"]["f1_mid_anchor"] = mid
    r["sanity"]["f1_rel_err_k1_est"] = {p: med([x["rel_err"] for x in f1 if x["anchor"] == mid and x["horizon"] == 1
                                               and x["predictor"] == p and x["variant"] in ("est", "truth")])
                                       for p in sorted({x["predictor"] for x in f1})}
    r["sanity"]["f1_fin_agree_k1_est"] = {p: med([float(x["fin_agree"]) for x in f1 if x["anchor"] == mid and
                                                 x["horizon"] == 1 and x["predictor"] == p and x["variant"] == "est"])
                                          for p in sorted({x["predictor"] for x in f1})}
    a4 = sorted({x["anchor"] for x in f4})
    m4 = a4[len(a4) // 2] if a4 else None
    r["sanity"]["f4_mid_anchor"] = m4
    r["sanity"]["f4_gain_mag0.01"] = {c: med([x["gain"] for x in f4 if x["anchor"] == m4 and x["cond"] == c and
                                              abs(x["mag"] - 0.01) < 1e-9])
                                      for c in sorted({x["cond"] for x in f4 if x["cond"] != "zero"})}
    r["sanity"]["krylov_sigma"] = [(x["krylov"]["sigma_hi"], x["krylov"]["sigma_lo"]) for x in f4
                                   if x.get("krylov") and x["cond"] == "kry_hi" and abs(x["mag"] - 0.01) < 1e-9][:8]
    r["sanity"]["f7_kl_mag0.1"] = {c: med([x["kl"] for x in f7 if x["cond"] == c and abs(x["mag"] - 0.1) < 1e-9])
                                   for c in sorted({x["cond"] for x in f7 if x["cond"] != "zero"})}
    r["sanity"]["f7_agree_mag0.1"] = {c: med([float(x["agree"]) for x in f7 if x["cond"] == c and
                                              abs(x["mag"] - 0.1) < 1e-9])
                                      for c in sorted({x["cond"] for x in f7 if x["cond"] != "zero"})}
    rep["models"][model] = r
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(rep, open(args.out, "w"), indent=1)
print(json.dumps(rep, indent=1)[:12000])
