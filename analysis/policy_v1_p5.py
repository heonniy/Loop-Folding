"""policy-v1 P5: apply the PRE-REGISTERED cal selection rule (configs/policy_v1_finalists_*.json) and report the
independent test role (own-cache replay, real reference-text PPL with doc-cluster bootstrap).
Selection (per model x method arm x KV, budget b): among the arm's items, the fewest mean sequential rounds whose pooled
cal relative-PPL upper 95% CI <= 1+b (ties -> lower KL); best static likewise among statics only.
python analysis/policy_v1_p5.py --model huginn --out results/policy_v1/P5/huginn_test.json
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from policy_v1_report import load_rows, cell_stats  # noqa: E402

BUDGETS = (0.01, 0.03, 0.05)
ALLP = (("nat", "nat"), ("gsm", "sol"), ("gsm", "gen"), ("m500", "sol"))
STATIC_PREFIX = ("w", "s", "E", "L", "o", "r", "p")


def is_static(name):
    return not name.startswith(("T", "R", "S", "O")) or name.startswith(("s1", "s3", "s2"))


def collect(model, role, pattern, panels):
    data, _ = load_rows(model, role, pattern, panels)
    out = {}
    pooled_rows, pooled_nat = defaultdict(list), {}
    for (ds, pn), rows in data.items():
        nat = {(r["uid"], r["k"]): r["nll"] for r in rows if r["item"] == "native"}
        cells = defaultdict(list)
        for r in rows:
            if r["item"] in ("native",):
                continue
            cells[(r["item"], r["policy"])].append(r)
        st = {}
        for c, rs in cells.items():
            s = cell_stats(rs, nat, B=1000)
            if not s:
                continue
            s["rounds"] = float(np.mean([r["rounds"] for r in rs]))
            s["rounds_p95"] = float(np.quantile([r["rounds"] for r in rs], 0.95))
            s["evals"] = float(np.mean([r["evals"] for r in rs]))
            s.pop("per_doc", None)
            st["|".join(c)] = s
            pooled_rows[c] += [{**r, "uid": f"{ds}{pn}:{r['uid']}"} for r in rs]
        for (u, k), v in nat.items():
            pooled_nat[(f"{ds}{pn}:{u}", k)] = v
        out[f"{ds}_{pn}"] = {"n_doc": len({u for u, _ in nat}), "n_tok": len(nat),
                             "native_ppl": math.exp(float(np.mean(list(nat.values())))) if nat else None, "cells": st}
    pooled = {}
    for c, rs in pooled_rows.items():
        s = cell_stats(rs, pooled_nat, B=1000)
        if s:
            s["rounds"] = float(np.mean([r["rounds"] for r in rs]))
            s.pop("per_doc", None)
            pooled["|".join(c)] = s
    return out, pooled


def select(pooled):
    """cells 'item|method|kv' -> selections per (method, kv, budget)"""
    groups = defaultdict(dict)
    for c, s in pooled.items():
        parts = c.split("|")
        if len(parts) != 3:  # 'nat|<kv>' = native with the approximate cache map only
            continue
        it, m, kv = parts
        groups[(m, kv)][it] = s
    sel = {}
    for (m, kv), cs in groups.items():
        for b in BUDGETS:
            lim = 1 + b
            ok = {k: v for k, v in cs.items() if v["rel_ppl_ci"][1] <= lim}
            oks = {k: v for k, v in ok.items() if is_static(k)}
            pick = lambda d: min(d, key=lambda k: (d[k]["rounds"], d[k]["kl"])) if d else None  # noqa: E731
            sel[f"{m}|{kv}|+{int(b * 100)}%"] = {"best_any": pick(ok), "best_static": pick(oks),
                                                 "best_policy": pick({k: v for k, v in ok.items() if not is_static(k)})}
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cal, cal_pooled = collect(a.model, "cal", "p5_cal_*", ALLP)
    sel = select(cal_pooled)
    test, test_pooled = collect(a.model, "test", "p5_test_*", ALLP)
    head = {}
    for key, s in sel.items():
        m, kv, b = key.split("|")
        row = {}
        for role_name, pick in s.items():
            if pick:
                c = f"{pick}|{m}|{kv}"
                t = test_pooled.get(c)
                row[role_name] = {"item": pick, "cal": {k: cal_pooled[c][k] for k in ("rel_ppl", "rel_ppl_ci", "rounds", "kl")},
                                  "test": {k: t[k] for k in ("rel_ppl", "rel_ppl_ci", "rounds", "kl", "mm", "dnll_p99", "dnll_pos")} if t else None}
        if row.get("best_policy") and row.get("best_static") and row["best_policy"]["test"] and row["best_static"]["test"]:
            bp, bs = row["best_policy"]["test"], row["best_static"]["test"]
            row["test_round_saving_policy_vs_static"] = 1 - bp["rounds"] / bs["rounds"]
            # harmful-tail check (success gate): positive-part dNLL mean and token p99 relative to the static
            row["tail_policy_vs_static"] = {"dnll_pos_ratio": bp["dnll_pos"] / max(bs["dnll_pos"], 1e-12),
                                            "dnll_p99_ratio": bp["dnll_p99"] / max(bs["dnll_p99"], 1e-12),
                                            "kl_ratio": bp["kl"] / max(bs["kl"], 1e-12)}
        head[key] = row
    # POST-HOC secondary view (defined after partial test inspection; reported as sensitivity only):
    # quality-matched on cal by KL -- cheapest policy whose cal KL <= the cal KL of the cal-selected best static.
    kl_matched = {}
    for key, s in sel.items():
        m, kv, b = key.split("|")
        if not s.get("best_static"):
            continue
        cs = cal_pooled[f"{s['best_static']}|{m}|{kv}"]
        cands = {c: v for c, v in cal_pooled.items() if c.endswith(f"|{m}|{kv}") and not is_static(c.split("|")[0])
                 and v["kl"] <= cs["kl"]}
        if not cands:
            kl_matched[key] = None
            continue
        pick = min(cands, key=lambda c: (cands[c]["rounds"], cands[c]["kl"]))
        t, ts = test_pooled.get(pick), test_pooled.get(f"{s['best_static']}|{m}|{kv}")
        kl_matched[key] = {"policy": pick.split("|")[0], "static": s["best_static"],
                           "test_policy": {k: t[k] for k in ("rel_ppl", "rel_ppl_ci", "rounds", "kl", "dnll_pos", "dnll_p99")} if t else None,
                           "test_static": {k: ts[k] for k in ("rel_ppl", "rel_ppl_ci", "rounds", "kl", "dnll_pos", "dnll_p99")} if ts else None,
                           "round_saving": (1 - t["rounds"] / ts["rounds"]) if (t and ts) else None}
    # H1: per test panel, rank agreement between exact-own-cache KL and true reference-text dNLL across all cells
    from scipy.stats import spearmanr  # noqa: E402
    rank = {}
    for pn, b in test.items():
        cs = [v for c, v in b["cells"].items() if len(c.split("|")) == 3]
        if len(cs) >= 4:
            kl = [v["kl"] for v in cs]
            rank[pn] = {"n_cells": len(cs), "spearman_kl_dnll": float(spearmanr(kl, [v["dnll"] for v in cs])[0]),
                        "spearman_kl_mm": float(spearmanr(kl, [v["mm"] for v in cs])[0]),
                        "spearman_kl_dnll_pos": float(spearmanr(kl, [v["dnll_pos"] for v in cs])[0]),
                        "frac_cells_rel_ppl_below_1": float(np.mean([v["rel_ppl"] < 1 for v in cs]))}
    res = {"model": a.model, "rank_agreement_test": rank, "rule": "pre-registered cal selection (see finalists manifest)", "selection_on_cal": sel,
           "headline_test": head, "posthoc_kl_matched_on_cal": kl_matched, "cal_pooled": cal_pooled, "test_pooled": test_pooled, "test_by_panel": test,
           "cal_by_panel": cal}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, sort_keys=True, default=float)
    for k, v in head.items():
        print(k, json.dumps({kk: (vv["item"], vv["test"] and round(vv["test"]["rel_ppl"], 4), vv["test"] and round(vv["test"]["rounds"], 2))
                             if isinstance(vv, dict) and "item" in vv else (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}))


if __name__ == "__main__":
    main()
