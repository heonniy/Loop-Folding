"""One row per cell from what the runs recorded (eager replays of generated questions: depth lists and inputs that entered the backbone, states read, depths whose value P, H or K changed), never from the plan.
python scripts/lf_v16_observe.py --tag smoke --role dev_a --out smoke.json     then: lf_v16_check.py --plan frozen.json --observed smoke.json"""
import argparse, glob, json, os
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--tag"); A("--role"); A("--out"); a = ap.parse_args(); RAW = os.environ["LF_RAW"]; rows, seen = [], {}
FAM = dict(ouro14t="ouro", ouro26t="ouro", huginn="huginn", dory="dory")
for f in sorted(glob.glob(f"{RAW}/lf_v16/gen/{a.tag}/*/{a.role}/*.json")):
    d = json.load(open(f)); t = d["trace"]
    if not t: continue
    assert len(t["schedules"]) == 1, (f, "more than one schedule"); assert t["same_tokens"][0] == t["same_tokens"][1], (f, "graph and eager tokens differ"); (calls, st, read), do, c, fam = t["schedules"][0], t["did"], d["cfg"], FAM[d["model"]]; final = sorted({x for j, s in zip(calls, st) for x in j[1:s]})
    if d["arm"] == "ours":
        P, K = c["P"], c["K"]; assert do["P"] and not do["copy"] and do["history"] and do["H"] and not do["raw"], (f, do); kd = {int(x.split(":")[0]): x.split(":")[1] for x in do["K"]}; assert set(kd) <= set(final), do; ops = dict(memory=P["M"], topk=P["k"], ridge=P["lam"], kv="immediate"); g3 = K.get("3", K.get("*", [0, 0]))
        if fam == "ouro": ops |= dict(predictor="internal_plus_history", hidden="intermediate", kv_rule={("ridge", "proj"): "d2_ridge_d3_damped", ("ridge", "ridge"): "both_ridge", ("ridge", None): "d2_only"}[(kd.get(2), kd.get(3))], kv_rank=d["ranks"]["K"], d3_gain=g3[1] if kd.get(3) == "proj" else .25)
        if fam == "huginn": assert set(kd) == set(final) and set(kd.values()) == {"proj"}; ops |= dict(predictor="first_history_then_carry", hidden="calibrated", kv_rule="projection", hidden_rank=d["ranks"]["H"], hidden_gain=c["H"]["gain"], kv_gain=K["*"][1])
        if fam == "dory": assert P["nr"] and set(kd) == set(final) and set(kd.values()) == {"ridge"}, (f, kd); ops |= dict(predictor="norm_preserving", hidden="damped_response", kv_rule="calibrated_delta")
    else: assert not (do["P"] or do["H"] or do["K"] or do["history"]), (f, do); ops = dict(predictor="constant", hidden="jacobi", kv="last_write") if do["copy"] else dict(predictor="off", hidden="off", kv="native")
    r = dict(dataset="math500", model=d["model"], batch=d["B"], method=d["arm"], calls=calls, strides=st, output_depth=read, ops=ops, pipe=any(sorted(x) != x or len(set(x)) != len(x) for x in calls), ver=False, rollback=False, delay=False); k = (d["model"], d["arm"], d["B"])
    if k in seen: assert seen[k] == r, (k, "shards differ")
    else: seen[k] = r; rows.append(r)
json.dump(rows, open(a.out, "w"), indent=1); print(len(rows), "cells")
