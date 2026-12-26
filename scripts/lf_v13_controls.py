"""configs/lf_v13/freeze.json -> configs/lf_v13/controls.json: each control changes one part of the frozen arm; predictor and everything else stay as they are. Written before the test split is opened.   python scripts/lf_v13_controls.py
Ouro    c_x direct map (no intermediate state)      c_y structure removed (reads y4 only)   c_l2 fitted on L2 instead of KL   c_nll fitted on the correct tokens (adaptation to the text; not a candidate)
        c_fz state dependence removed (q replaced by its mean)      c_bh basis part only, no fitted map       c_neg opposite sign   c_tok the correction of another token   c_seq the block output is handed on uncorrected
Huginn  every candidate that was not picked, and the opposite sign of the reused local map."""
import json, re
Z = json.load(open("configs/lf_v13/freeze.json"))["models"]; O = json.load(open("configs/lf_v13/waves/h2.json"))["models"]["huginn"]["arms"]; out = {}
for m, z in Z.items():
    s = z["arms"][z["pick"]]; N = z["arms"]["N"]; assert s != N
    if m == "huginn":
        out[m] = {f"c_{k}": z["arms"][k] for k in z["cand"] if k != z["pick"]}; out[m]["c_neg"] = O["f_n100_-0.4"].partition("@")[0]; continue
    g = re.search(r"~([^|]*)", s).group(1); r = m == "ouro26t"      # the '~' part holds every lf_v13 term
    w = lambda t: s.replace("~" + g, "~" + t)  # noqa
    md = "md=C2_R11024+1:"; x = "G1px" if r else "G1x"; key = re.search(r"fl=(\w+)", g).group(1)
    base = md + "fl=" + key; mw = "mw=1:" if "mw=1" in g else ""
    C = {"c_x": f"fl={x}", "c_y": md + mw + "fl=GY", "c_l2": md + mw + "fl=GL2", "c_nll": md + mw + "fl=GNL", "c_fz": md + mw + f"fl={key}:fz=1", "c_bh": md + mw + f"fl={key}:fm=0",
         "c_neg": md + mw + f"fl={key}:ct=neg", "c_tok": md + mw + f"fl={key}:ct=tok", "c_seq": f"fl={key}"}
    out[m] = {k: w(v) for k, v in C.items() if v != g}
json.dump(out, open("configs/lf_v13/controls.json", "w"), indent=1); [print(m, k, v[:120]) for m, c in out.items() for k, v in c.items()]
