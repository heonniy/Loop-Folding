"""policy-v1 P0 audit of the CORROP-v5 Ouro replay KL / NLL aggregation (historical, read-only).

Recomputes, from the raw per-token rows of the v5 Ouro test replay, the KL and NLL-difference of every
(item|method, policy) cell under several aggregations (token-micro, problem-macro, first-128-token window, paired
intersection with the native row) and reports which aggregation reproduces (a) the committed JSON
results/corrop_v5/V5/ouro_test_<model>.json and (b) the prose table value (RESULTS_CORROP_V5.md). It also states what
the v5 'dnll' is: mean NLL difference on the NATIVE-GENERATED next token (imitation), not reference-text perplexity.
Writes results/policy_v1/P0/v5_audit.json. No v5 file is modified.
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
ROOT = os.path.join(os.path.dirname(__file__), "..")
PROSE = {"ouro14t": {"s13_12|v3:ret_a_lin_urxp|full": 5.49e-3}, "ouro26t": {"s13_12|v3:ret_a_lin_urxp|full": 2.28e-3}}
out = {"note": "v5 replay dnll = NLL(candidate) - NLL(native) on the native greedy token ids[t+1] (imitation); "
               "exp(mean dnll) is a native-continuation PPL ratio, NOT reference-text PPL", "models": {}}
for model in ("ouro14t", "ouro26t"):
    js = json.load(open(f"{ROOT}/results/corrop_v5/V5/ouro_test_{model}.json"))
    rows = []
    for f in glob.glob(f"{RAW}/corrop/v5/v5_splits_test/{model}/v5_otest/rows/*.jsonl"):
        rows += [json.loads(l) for l in open(f)]
    nat = {(r["uid"], r["k"]): r["nll"] for r in rows if r["item"] == "native" and r["nll"] is not None}
    cells = defaultdict(list)
    for r in rows:
        cells[f"{r['item']}|{r['policy']}"].append(r)
    res = {}
    for c, rs in cells.items():
        by_p = defaultdict(list)
        for r in rs:
            by_p[r["uid"]].append(r)
        micro = sum(r["kl"] for r in rs) / len(rs)
        macro = sum(sum(x["kl"] for x in v) / len(v) for v in by_p.values()) / len(by_p)
        w128 = [r["kl"] for r in rs if r["k"] < 128]
        dn = [r["nll"] - nat[(r["uid"], r["k"])] for r in rs if r["nll"] is not None and (r["uid"], r["k"]) in nat]
        dn_pos = [max(0.0, x) for x in dn]
        exd = [r["kl_exact"] for r in rs if "kl_exact" in r]
        res[c] = {"n": len(rs), "problems": len(by_p), "kl_token_micro": micro, "kl_problem_macro": macro,
                  "kl_first128_micro": sum(w128) / max(len(w128), 1), "kl_exact_prefix_micro": (sum(exd) / len(exd)) if exd else None,
                  "dnll_micro": sum(dn) / max(len(dn), 1), "dnll_pos_micro": sum(dn_pos) / max(len(dn_pos), 1),
                  "native_cont_ppl_ratio": math.exp(sum(dn) / max(len(dn), 1)), "n_dnll": len(dn),
                  "json_kl": js["cells"].get(c, {}).get("kl"), "json_dnll": js["cells"].get(c, {}).get("dnll")}
        pv = PROSE[model].get(c)
        if pv is not None:
            res[c]["prose_kl"] = pv
            cand = {k: v for k, v in res[c].items() if k.startswith("kl_") and v is not None}
            res[c]["closest_to_prose"] = min(cand, key=lambda k: abs(cand[k] - pv))
            res[c]["closest_rel_err"] = abs(cand[res[c]["closest_to_prose"]] - pv) / pv
    out["models"][model] = {"n_raw_rows": len(rows), "cells": res}
    for c in sorted(res):
        r = res[c]
        print(model, c, f"micro {r['kl_token_micro']:.4e} macro {r['kl_problem_macro']:.4e} json {r['json_kl']} "
              f"exact {r['kl_exact_prefix_micro']} dnll {r['dnll_micro']:+.4e} (json {r['json_dnll']}) "
              f"ratio {r['native_cont_ppl_ratio']:.6f}" + (f" PROSE {r['prose_kl']} ~ {r['closest_to_prose']}" if "prose_kl" in r else ""))
os.makedirs(f"{ROOT}/results/policy_v1/P0", exist_ok=True)
json.dump(out, open(f"{ROOT}/results/policy_v1/P0/v5_audit.json", "w"), indent=1, sort_keys=True)
