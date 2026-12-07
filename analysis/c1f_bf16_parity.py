"""F0 BF16 same-shape parity: match smoke_bf16 rows to the fp32 smoke rows on identical (uid, pos, exp, anchor,
horizon, predictor, variant, cond, mag) keys and report row-count parity and the bf16/fp32 ratio of the main metrics.
BF16 here is a confirmation dtype only; fp32 is primary. Smoke sizes (3 problems x 2 positions) -> sanity, not evidence.

python analysis/c1f_bf16_parity.py --out results/category1f/F0/bf16_parity.json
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
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--fp32_tag", default="smoke")
ap.add_argument("--bf16_tag", default="smoke_bf16")
ap.add_argument("--out", required=True)
args = ap.parse_args()

KEY = ("uid", "pos", "exp", "anchor", "horizon", "predictor", "variant", "cond", "mag", "kind")


def key(r):
    # prederr_* directions are injected at their own (dtype-dependent) actual norm -> match without mag
    return tuple(None if (k == "mag" and str(r.get("cond", "")).startswith("prederr")) else r.get(k) for k in KEY)


def comparable(r):
    # Krylov directions are fp32-only by design (FD JVP is not usable in bf16)
    return not str(r.get("cond", "")).startswith("kry")


def rows(model, tag):
    root = f"{args.raw}/c1f/c1f-v1/fit/{model}/f1-f4-f7_{tag}"
    cfgs = sorted(glob.glob(f"{root}/config_*.json"), key=os.path.getmtime)
    if not cfgs:
        return None
    st = UidStore(root, cfgs[-1].split("config_")[1][:-5])
    uids = [json.load(open(f))["uid"] for f in glob.glob(f"{root}/done/*.json")]
    val = st.validate(uids)
    return [r for u in val["complete"] for r in st.load_rows(u)]


def q(x, p):
    x = sorted(v for v in x if v is not None)
    return round(x[min(len(x) - 1, int(p * len(x)))], 4) if x else None


rep = {"note": "bf16 vs fp32 on identical smoke keys; ratio = bf16/fp32 (1 = parity)", "models": {}}
for model in ("ouro14t", "ouro26t", "huginn", "dory"):
    b = rows(model, args.bf16_tag)
    f = rows(model, args.fp32_tag)
    if not b or not f:
        continue
    fi = {key(r): r for r in f}
    buid = {r["uid"] for r in b}
    f_same = [r for r in f if r["uid"] in buid and comparable(r)]
    pairs = [(r, fi.get(key(r))) for r in b]
    matched = [(x, y) for x, y in pairs if y is not None]
    out = {"bf16_rows": len(b), "fp32_rows_same_uids": len(f_same), "matched": len(matched),
           "fp32_only_krylov_rows": sum(1 for r in f if r["uid"] in buid and not comparable(r)),
           "count_parity": len(b) == len(f_same) == len(matched)}

    def ratio(metric, sel):
        v = [x[metric] / y[metric] for x, y in matched if sel(x) and x.get(metric) is not None and
             y.get(metric) not in (None, 0)]
        return {"n": len(v), "p10": q(v, .1), "median": q(v, .5), "p90": q(v, .9)}

    def absdiff(metric, sel):
        v = [abs(x[metric] - y[metric]) for x, y in matched if sel(x) and x.get(metric) is not None and
             y.get(metric) is not None]
        return {"n": len(v), "median": q(v, .5), "p90": q(v, .9), "max": q(v, 1.0)}

    anchors = sorted({x["anchor"] for x, _ in matched if x["exp"] == "f4"})
    out["f4_gain_ratio_by_anchor_mag"] = {f"a{a}_m{m}": ratio("gain", lambda x, a=a, m=m: x["exp"] == "f4" and
                                                              x["anchor"] == a and abs(x["mag"] - m) < 1e-9 and
                                                              x["cond"] != "zero")
                                          for a in anchors for m in (0.01, 0.1, 0.3)}
    out["f4_zero_row_gain_bf16"] = q([x["gain"] for x, _ in matched if x["exp"] == "f4" and x["cond"] == "zero"
                                      and x.get("gain") is not None], .5)
    out["f1_rel_err_ratio_k1"] = ratio("rel_err", lambda x: x["exp"] == "f1" and x["horizon"] == 1 and
                                       x["variant"] == "est")
    out["f4_prederr_gain_ratio"] = ratio("gain", lambda x: x["exp"] == "f4" and x["cond"].startswith("prederr"))
    out["f1_fin_agree_flips"] = sum(1 for x, y in matched if x["exp"] == "f1" and x["fin_agree"] != y["fin_agree"])
    out["f7_kl_ratio_mag0.1"] = ratio("kl", lambda x: x["exp"] == "f7" and abs(x["mag"] - 0.1) < 1e-9 and
                                      x["cond"] != "zero")
    out["f7_kl_absdiff_mag0.01"] = absdiff("kl", lambda x: x["exp"] == "f7" and abs(x["mag"] - 0.01) < 1e-9)
    out["f7_agree_flips"] = sum(1 for x, y in matched if x["exp"] == "f7" and x["agree"] != y["agree"])
    out["pos_zero_ctrl_rel_bf16_max"] = max((max(x["zero_ctrl_rel"]) for x, _ in matched if x["exp"] == "pos"),
                                            default=None)
    rep["models"][model] = out
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(rep, open(args.out, "w"), indent=1)
print(json.dumps(rep, indent=1))
