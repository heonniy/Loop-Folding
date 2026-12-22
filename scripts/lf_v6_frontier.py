"""LF V6 equal-latency frontier: joins measured timing (results/lf_v6/bench/bench_<set>.json, exclusive GPU, B1-32) with dev
quality (aggregated KL from analysis/lf_v6/agg_<exp>.json) and reports, per model / panel / batch / context:
  * the measured Pareto set (ms, KL) of all timed methods (only measured points; no interpolation),
  * for every method, the serial(+lxe) KL interpolated at the method's own latency (log-KL linear in ms between the two
    measured serial points around it; labelled 'interp'), and the ratio KL_method / KL_serial@same-ms (<1 = beats the frontier).
Usage: python scripts/lf_v6_frontier.py --out analysis/lf_v6/frontier_dev.json [--aggs s0,h2c,h2,gate]"""
import argparse
import json
import math
import os

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--aggs", default="s0,h2c,h2,gate")
ap.add_argument("--dir", default="analysis/lf_v6")
ap.add_argument("--role", default="dev")
a = ap.parse_args()

Q = {}  # (model, panel, tag_without_panel, arm) -> kl
for e in a.aggs.split(","):
    f = f"{a.dir}/agg_{e}.json" if os.path.exists(f"{a.dir}/agg_{e}.json") else f"{a.dir}/{e}_{a.role}.json"
    if not os.path.exists(f):
        print("skip", f)
        continue
    for r in json.load(open(f)):
        if r.get("role", a.role) != a.role or not r.get("done", True):
            continue
        t = r["tag"].rsplit("_", 1)[0]
        Q[(r["model"], r["panel"], t, r["arm"])] = r["kl"]


def q(m, p, t, arm):
    return Q.get((m, p, t, arm))


def quality_test(model, item, p):
    """bench item -> held-out test KL (waveTest stores t_<model>_<tag>_<panel>); the frozen mix schedule mixw{R} has the
    serial cost of every mix{R} timing point (mw does not change the executed work), so mix{R} timing pairs with mixw{R}"""
    if model == "huginn":
        if item.startswith("r") and item.endswith("lxe"):
            return q("huginn", p, f"t_huginn_ser{item[1:-3]}", "a")
        if item.startswith("mix"):
            return q("huginn", p, f"t_huginn_mixw{item[3:]}", "a")
        if item == "l2qx8":
            return q("huginn", p, "t_huginn_l2qx8", "a")
        if item == "l2mx8":
            return q("huginn", p, "t_huginn_l2mxl8", "a")
        return None
    if model.startswith("ouro"):
        if item in ("fullt", "seq", "path013", "path03"):
            return q(model, p, f"t_{model}_{item}", "jac")
        if item == "s13_12":
            return q(model, p, f"t_{model}_s13_12", "ret")
        return None
    if model == "dory" and item in ("fullt", "seq", "r2", "r3"):
        return q("dory", p, f"t_dory_{item}", "jac")
    return None


def quality(model, item, p):
    """bench item -> dev KL (None if not evaluated)"""
    if a.role == "test":
        return 0.0 if item == "nat" else quality_test(model, item, p)
    if item.startswith("nat") and item in ("nat",):
        return 0.0
    if model == "huginn":
        if item.startswith("r") and item.endswith("lxe"):
            return q("huginn", p, f"s0_huginn_{item[:-3]}", "lxe")
        if item.startswith("sv"):
            return q("huginn", p, f"h2c_huginn_ser{item[2:]}", "a")
        if item.startswith("mix"):
            return q("huginn", p, f"h2c_huginn_mix{item[3:]}", "a")
        if item == "l2qx8":
            return q("huginn", p, "s0_huginn_l2qx8", "a")
        if item == "l2mx8":
            return q("huginn", p, "h2b_huginn_l2mxl8", "a")
    if model.startswith("ouro"):
        if item in ("fullt", "seq", "path013", "path03"):
            return q(model, p, f"s0_{model}_{item}", "jac")
        if item == "s13_12":
            return q(model, p, f"s0_{model}_s13_12", "ret")
        if item == "d4c":
            return q(model, p, f"e_c_{model}", "a")
    if model == "dory":
        if item in ("fullt", "seq", "r2", "r3", "nat2"):
            return q("dory", p, f"s0_dory_{item}", "jac")
    return None


# serial family per model: Huginn serial+lxe r6..r12; Ouro depth paths 2/3 + all four loops with exact (full) KV (fullt has
# the same measured latency as the P3-map seq, so seq is not on the serial frontier); Dory r2/r3/seq
SERIAL = {"huginn": lambda it: it.startswith("r") and it.endswith("lxe"), "ouro14t": lambda it: it in ("path03", "path013", "fullt"),
          "ouro26t": lambda it: it in ("path03", "path013", "fullt"), "dory": lambda it: it in ("r2", "r3", "seq")}

out = []
for S in ("hmix", "ouro14", "ouro26", "dory"):
    f = f"results/lf_v6/bench/bench_{S}.json"
    if not os.path.exists(f):
        continue
    T = json.load(open(f))
    model = T[0]["model"]
    for p in ("nat", "sol"):
        for B in sorted({t["B"] for t in T}):
            for ctx in sorted({t["ctx"] for t in T}):
                pts = []
                for t in T:
                    if t["B"] != B or t["ctx"] != ctx or "ms" not in t:  # OOM / skipped points carry no timing
                        continue
                    k = quality(model, t["item"], p)
                    if k is not None:
                        pts.append(dict(item=t["item"], ms=t["ms"], kl=k))
                ser = sorted([x for x in pts if SERIAL[model](x["item"])], key=lambda x: x["ms"])
                for x in pts:  # measured Pareto set: no other point is both faster and better
                    x["pareto"] = not any(y["ms"] <= x["ms"] and y["kl"] <= x["kl"] and (y["ms"], y["kl"]) != (x["ms"], x["kl"]) for y in pts)
                    x["ser_interp"] = None
                    for lo, hi in zip(ser, ser[1:]):
                        if lo["ms"] <= x["ms"] <= hi["ms"] and lo["kl"] > 0 and hi["kl"] > 0 and hi["ms"] > lo["ms"]:
                            w = (x["ms"] - lo["ms"]) / (hi["ms"] - lo["ms"])
                            x["ser_interp"] = math.exp((1 - w) * math.log(lo["kl"]) + w * math.log(hi["kl"]))
                    x["ratio_vs_serial"] = x["kl"] / x["ser_interp"] if x["ser_interp"] and x["kl"] > 0 else None
                out.append(dict(model=model, panel=p, B=B, ctx=ctx, points=sorted(pts, key=lambda x: x["ms"])))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
for r in out:
    if r["ctx"] != 2048 or r["B"] not in (1, 8, 32):
        continue
    print(f"== {r['model']} {r['panel']} B{r['B']} ctx{r['ctx']}")
    for x in r["points"]:
        rr = f"{x['ratio_vs_serial']:.3f}" if x["ratio_vs_serial"] else "  -  "
        print(f"   {x['item']:9s} {x['ms']:8.2f} ms  KL {x['kl']:.3e}  {'P' if x['pareto'] else ' '}  vs serial@ms(interp) {rr}")
