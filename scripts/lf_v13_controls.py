"""configs/lf_v13/freeze.json -> configs/lf_v13/controls.json: each control changes one part of the frozen arm; predictor and everything else stay as they are. Written before the test split is opened.   python scripts/lf_v13_controls.py
Ouro    c_x direct map (no intermediate state)      c_ch the same terms with the corrected intermediate state handed on (reference of c_l2, c_nll)      c_y structure removed (reads y4 only)   c_l2 fitted on L2 instead of KL   c_nll fitted on the correct tokens (adaptation to the text; not a candidate)
        c_fz state dependence removed (q replaced by its mean)      c_bh basis part only, no fitted map       c_neg opposite sign   c_tok the correction of another token   c_seq the block output is handed on uncorrected (only if the pick hands one on)
Huginn  every candidate that was not picked, and the opposite sign of the reused local map."""
import json, re
Z = json.load(open("configs/lf_v13/freeze.json"))["models"]; O = json.load(open("configs/lf_v13/waves/h2.json"))["models"]["huginn"]["arms"]; out = {}
for m, z in Z.items():
    s = z["arms"][z["pick"]]; N = z["arms"]["N"]; assert s != N
    if m == "huginn":
        out[m] = {f"c_{k}": z["arms"][k] for k in z["cand"] if k != z["pick"]}; out[m]["c_neg"] = O["f_n100_-0.4"].partition("@")[0]; continue
    g = re.search(r"~([^|]*)", s).group(1); r = m == "ouro26t"      # the '~' part holds every lf_v13 term
    w = lambda t: s.replace("~" + g, "~" + t)  # noqa
    md = "md=C2_R11024+1:"; key = re.search(r"fl=(\w+)", g).group(1); pre = g[:g.index("fl=")]; x, ch = ("G1px", "G1p") if r else ("G1x", "G1")
    C = {"c_x": f"fl={x}", "c_ch": f"{md}fl={ch}", "c_y": f"{md}fl=GY", "c_l2": f"{md}fl=GL2", "c_nll": f"{md}fl=GNL", "c_fz": f"{pre}fl={key}:fz=1", "c_bh": f"{pre}fl={key}:fm=0", "c_neg": f"{pre}fl={key}:ct=neg", "c_tok": f"{pre}fl={key}:ct=tok"}
    if "md=" in pre: C["c_seq"] = f"fl={key}"
    out[m] = {k: w(v) for k, v in C.items() if v != g}
json.dump(out, open("configs/lf_v13/controls.json", "w"), indent=1); [print(m, k, v[:120]) for m, c in out.items() for k, v in c.items()]
