"""policy-v1 P2/P4 frontier analysis on exact-prefix item rows (dev role): static schedules vs online policies.

For each model x panel x method family:
  * per item: mean sequential rounds, lane evals, dNLL (paired vs native on the actual target), relative PPL with
    doc-cluster bootstrap CI, KL, top-1 mismatch, p99 dNLL, positive part;
  * static frontier: the cheapest static item meeting a quality budget (relative PPL <= 1+eps on the point estimate and
    on the upper CI; KL budgets), and the per-token randomized mixture of two statics (lower convex hull in
    (rounds, quality); exact-prefix tokens are independent so the mixture is realisable token-wise);
  * policies: cheapest online policy meeting the same budget, saving vs best static and vs the hull;
  * O-menu: per-token cheapest menu item (same method) whose token KL <= thr (hindsight, not causal) -> menu headroom;
  * rounds-to-quality per method (P2): min rounds of uniform statics reaching each KL budget; matched comparison of a
    corrector at K vs Jacobi at K+1 (same W, S).
python analysis/policy_v1_p4.py --model huginn --stores p4_devA --out results/policy_v1/P4/huginn_devA.json
"""
import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from policy_v1_report import load_rows, cell_stats  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
EPS = (0.001, 0.005, 0.01, 0.03, 0.05)
KLB = (1e-4, 1e-3, 1e-2)


def hull_cost(points, q):
    """points [(cost, quality)] -> min cost of a 2-point mixture with mixed quality <= q (None if infeasible)"""
    best = None
    for c1, q1 in points:
        if q1 <= q:
            best = c1 if best is None else min(best, c1)
        for c2, q2 in points:
            if q1 > q >= q2 and c2 > c1:  # mix cheap-bad (1) with expensive-good (2)
                p = (q1 - q) / (q1 - q2)
                c = (1 - p) * c1 + p * c2
                best = c if best is None else min(best, c)
    return best


def is_policy(name):
    return bool(re.match(r"(T\d|Sonly|Wad|Osel|R\d|T1pc|risk|tol)", name))


def analyse(model, role, pattern, out):
    data, _ = load_rows(model, role, pattern)
    res = {"model": model, "role": role, "stores": pattern, "panels": {}}
    for (ds, pn), rows in data.items():
        items = [r for r in rows if r.get("type") == "item"]
        if not items:
            continue
        nat = {(r["uid"], r["pos"]): r["nll_nat"] for r in items}
        cells = defaultdict(list)
        for r in items:
            cells[r["item"]].append({**r, "k": r["pos"]})
        st = {}
        for c, rs in cells.items():
            s = cell_stats(rs, {(u, p): v for (u, p), v in nat.items()}, B=500)
            if not s:
                continue
            s["rounds"] = float(np.mean([r["rounds"] for r in rs]))
            s["evals"] = float(np.mean([r["evals"] for r in rs]))
            s["rounds_p95"] = float(np.quantile([r["rounds"] for r in rs], 0.95))
            if "K" in rs[0]:
                s["K_mean"] = float(np.mean([np.mean(r["K"]) for r in rs]))
                s["S_mean"] = float(np.mean([np.mean(r["S"]) for r in rs]))
                s["forced_frac"] = float(np.mean([r["forced"] / max(len(r["K"]), 1) for r in rs]))
            st[c] = s
        methods = sorted({c.split("|", 1)[1] for c in st})
        block = {"n_pos": len(nat), "methods": {}}
        for m in methods:
            mc = {c.split("|")[0]: s for c, s in st.items() if c.split("|", 1)[1] == m}
            static = {k: v for k, v in mc.items() if not is_policy(k)}
            pols = {k: v for k, v in mc.items() if is_policy(k)}
            fr = {}
            for eps in EPS:
                lim = math.log1p(eps)
                for tag, key in (("point", lambda s: s["dnll"]), ("upper", lambda s: s["dnll_ci"][1])):
                    sok = {k: v["rounds"] for k, v in static.items() if key(v) <= lim}
                    pok = {k: v["rounds"] for k, v in pols.items() if key(v) <= lim}
                    bs = min(sok, key=sok.get) if sok else None
                    bp = min(pok, key=pok.get) if pok else None
                    hull = hull_cost([(v["rounds"], key(v)) for v in static.values()], lim)
                    fr[f"ppl+{eps}|{tag}"] = {"best_static": bs, "static_rounds": sok.get(bs), "hull_rounds": hull,
                                              "best_policy": bp, "policy_rounds": pok.get(bp),
                                              "policy_saving_vs_static": (1 - pok[bp] / sok[bs]) if (bp and bs) else None,
                                              "policy_saving_vs_hull": (1 - pok[bp] / hull) if (bp and hull) else None}
            for kb in KLB:
                sok = {k: v["rounds"] for k, v in static.items() if v["kl"] <= kb}
                pok = {k: v["rounds"] for k, v in pols.items() if v["kl"] <= kb}
                bs = min(sok, key=sok.get) if sok else None
                bp = min(pok, key=pok.get) if pok else None
                hull = hull_cost([(v["rounds"], v["kl"]) for v in static.values()], kb)
                fr[f"kl<={kb}"] = {"best_static": bs, "static_rounds": sok.get(bs), "hull_rounds": hull,
                                   "best_policy": bp, "policy_rounds": pok.get(bp),
                                   "policy_saving_vs_static": (1 - pok[bp] / sok[bs]) if (bp and bs) else None,
                                   "policy_saving_vs_hull": (1 - pok[bp] / hull) if (bp and hull) else None}
            # O-menu: per-token cheapest static (same method) with token KL <= thr (hindsight)
            per_tok = defaultdict(list)
            for r in items:
                nm, mm = r["item"].split("|", 1)
                if mm == m and not is_policy(nm):
                    per_tok[(r["uid"], r["pos"])].append((r["rounds"], r["kl"]))
            om = {}
            for kb in KLB:
                cs = [min([c for c, k in v if k <= kb], default=max(c for c, _ in v)) for v in per_tok.values()]
                om[f"kl<={kb}"] = float(np.mean(cs)) if cs else None
            block["methods"][m] = {"cells": {k: {kk: vv for kk, vv in v.items() if kk != "per_doc"} for k, v in mc.items()},
                                   "frontier": fr, "omenu_rounds": om}
        # P2 matched corrector K vs Jacobi K+1 (uniform statics wWkK)
        mk = {}
        for c, s in st.items():
            nm, m = c.split("|", 1)
            g = re.fullmatch(r"w(\d+)K(\d+)", nm)
            if g:
                mk[(m, int(g.group(1)), int(g.group(2)))] = s
        match = []
        for (m, W, K), s in mk.items():
            if m == "jac":
                continue
            j1 = mk.get(("jac", W, K + 1))
            j0 = mk.get(("jac", W, K))
            if j1:
                match.append({"method": m, "W": W, "K": K, "dnll": s["dnll"], "kl": s["kl"],
                              "jac_K_dnll": j0["dnll"] if j0 else None, "jac_K1_dnll": j1["dnll"],
                              "jac_K_kl": j0["kl"] if j0 else None, "jac_K1_kl": j1["kl"],
                              "beats_jac_K1_kl": s["kl"] < j1["kl"], "beats_jac_K1_dnll": s["dnll"] < j1["dnll"]})
        block["corrector_K_vs_jac_K1"] = match
        res["panels"][f"{ds}_{pn}"] = block
        print(f"== {model} {ds}_{pn} n_pos {len(nat)}")
        for m, b in block["methods"].items():
            for k_, v in b["frontier"].items():
                if k_.endswith("point") or k_.startswith("kl"):
                    print(f"  {m:32s} {k_:18s} static {v['best_static']}:{v['static_rounds']} hull {v['hull_rounds']} "
                          f"policy {v['best_policy']}:{v['policy_rounds']} save {v['policy_saving_vs_static']}")
            print(f"  {m:32s} O-menu {b['omenu_rounds']}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, sort_keys=True, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--role", default="dev")
    ap.add_argument("--stores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    analyse(a.model, a.role, a.stores, a.out)
