"""policy-v1 aggregate reports (reads raw stores under $LF_RAW/policy_v1, writes permitted aggregates only).

  own   : own-cache replay -> per (model, panel, cell=item|policy): token-micro NLL / PPL, paired delta NLL vs the
          original native row on IDENTICAL (doc, position) targets, relative PPL = exp(mean dNLL) with doc-cluster
          bootstrap CI, positive-part mean, p95/p99, doc-macro NLL, KL / top-1 mismatch vs native and vs the
          same-policy native row, rounds / evals; rank agreement KL vs dNLL (Spearman / Kendall, cluster bootstrap) and
          discordant pairs; corrector x KV difference-in-differences.
  exact : exact-prefix sampled positions -> same paired statistics per item (+ native absolute PPL from the exact
          prefill of every target token).
python analysis/policy_v1_report.py own --model ouro14t --stores 'p1_own_*' --role dev --out results/policy_v1/P1/own_ouro14t.json
"""
import argparse
import glob
import json
import math
import os
import random
from collections import defaultdict

import numpy as np

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
ROOT = os.path.join(os.path.dirname(__file__), "..")
PANELS = [("nat", "nat"), ("gsm", "sol"), ("gsm", "gen"), ("m500", "sol")]


def load_rows(model, role, pattern, panels=PANELS):
    out = defaultdict(list)  # (docset, panel) -> rows
    meta = {}
    for ds, pn in panels:
        for d in glob.glob(f"{RAW}/policy_v1/{ds}_{pn}_{role}/{model}/{pattern}"):
            for f in glob.glob(f"{d}/rows/*.jsonl"):
                out[(ds, pn)] += [json.loads(l) for l in open(f)]
    for key, rows in out.items():  # the native row is repeated in every store of a document: keep one copy
        seen, ded = set(), []
        for r in rows:
            if r.get("type") in (None, "item", "native_all"):
                kk = (r["uid"], r.get("k", r.get("pos")), r.get("item"), r.get("policy"), r.get("type"))
                if kk in seen:
                    continue
                seen.add(kk)
            ded.append(r)
        out[key] = ded
            for f in glob.glob(f"{d}/done/*.json"):
                m = json.load(open(f))
                meta[(ds, pn, m.get("uid", os.path.basename(f)))] = m
    return out, meta


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def kendall(a, b):
    n, c, d = len(a), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (a[i] - a[j]) * (b[i] - b[j])
            c += s > 0
            d += s < 0
    return (c - d) / max(c + d, 1)


def boot_ci(per_doc, B=2000, seed=0, fn=None):
    """per_doc: {doc: (sum, n)} -> CI of the token-micro mean (cluster bootstrap over documents)."""
    docs = list(per_doc)
    rng = random.Random(seed)
    vals = []
    for _ in range(B):
        s = n = 0.0
        for _ in docs:
            a, b = per_doc[docs[rng.randrange(len(docs))]]
            s += a
            n += b
        vals.append(s / max(n, 1))
    vals.sort()
    return [vals[int(0.025 * B)], vals[int(0.975 * B) - 1]]


def cell_stats(rows, nat, key_nll="nll", B=2000):
    """rows of one cell; nat {(uid,k): native nll}. Paired on identical targets."""
    dn, pos, kl, ag, per_doc, nll_doc = [], [], [], [], defaultdict(lambda: [0.0, 0]), defaultdict(list)
    for r in rows:
        key = (r["uid"], r.get("k", r.get("pos")))
        if key not in nat or r.get(key_nll) is None:
            continue
        x = r[key_nll] - nat[key]
        dn.append(x)
        pos.append(max(0.0, x))
        kl.append(r["kl"])
        ag.append(r["agree"])
        per_doc[r["uid"]][0] += x
        per_doc[r["uid"]][1] += 1
        nll_doc[r["uid"]].append(r[key_nll])
    if not dn:
        return None
    a = np.array(dn)
    mu = float(a.mean())
    ci = boot_ci({k: tuple(v) for k, v in per_doc.items()}, B=B)
    tot_nll = sum(sum(v) for v in nll_doc.values())
    ntok = sum(len(v) for v in nll_doc.values())
    return {"n_tok": len(dn), "n_doc": len(per_doc), "dnll": mu, "dnll_ci": ci, "rel_ppl": math.exp(mu),
            "rel_ppl_ci": [math.exp(ci[0]), math.exp(ci[1])], "dnll_pos": float(np.mean(pos)),
            "dnll_p95": float(np.quantile(a, 0.95)), "dnll_p99": float(np.quantile(a, 0.99)),
            "dnll_p01": float(np.quantile(a, 0.01)), "frac_worse": float((a > 0).mean()),
            "nll": tot_nll / ntok, "ppl": math.exp(tot_nll / ntok),
            "nll_doc_macro": float(np.mean([np.mean(v) for v in nll_doc.values()])),
            "kl": float(np.mean(kl)), "mm": 1 - float(np.mean(ag)),
            "per_doc": {k: v[0] / v[1] for k, v in per_doc.items()}}


def rank_block(cells, B=500, seed=1):
    """cells {name: stats} -> Spearman/Kendall between KL and dNLL across cells (+ doc bootstrap of Spearman)."""
    names = [c for c in cells if cells[c] and not c.startswith("native")]
    if len(names) < 3:
        return None
    kl = [cells[c]["kl"] for c in names]
    dn = [cells[c]["dnll"] for c in names]
    disc = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if (kl[i] - kl[j]) * (dn[i] - dn[j]) < 0:
                ci_a, ci_b = cells[a]["dnll_ci"], cells[b]["dnll_ci"]
                sep = ci_a[1] < ci_b[0] or ci_b[1] < ci_a[0]
                disc.append({"a": a, "b": b, "kl": [kl[i], kl[j]], "dnll": [dn[i], dn[j]], "dnll_ci_separated": sep})
    docs = sorted(set().union(*[set(cells[c]["per_doc"]) for c in names]))
    rng = random.Random(seed)
    bs = []
    for _ in range(B):
        smp = [docs[rng.randrange(len(docs))] for _ in docs]
        d_ = [np.mean([cells[c]["per_doc"].get(u, np.nan) for u in smp if u in cells[c]["per_doc"]]) for c in names]
        if np.all(np.isfinite(d_)):
            bs.append(spearman(kl, d_))
    bs.sort()
    return {"n_cells": len(names), "spearman_kl_dnll": spearman(kl, dn), "kendall_kl_dnll": kendall(kl, dn),
            "spearman_boot_ci_docs": [bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]] if bs else None,
            "n_discordant": len(disc), "n_pairs": len(names) * (len(names) - 1) // 2,
            "n_discordant_ci_separated": sum(d["dnll_ci_separated"] for d in disc), "discordant": disc[:40]}


def report_own(model, role, pattern, out_path):
    data, meta = load_rows(model, role, pattern)
    res = {"model": model, "role": role, "stores": pattern, "panels": {}}
    for (ds, pn), rows in data.items():
        nat = {(r["uid"], r["k"]): r["nll"] for r in rows if r["item"] == "native"}
        natpol = defaultdict(dict)
        for r in rows:
            if r["item"] == "nat":
                natpol[r["policy"]][(r["uid"], r["k"])] = r["nll"]
        cells = defaultdict(list)
        for r in rows:
            cells[f"{r['item']}|{r['policy']}"].append(r)
        st = {}
        for c, rs in cells.items():
            s = cell_stats(rs, nat)
            if s is None:
                continue
            s["rounds"] = float(np.mean([r["rounds"] for r in rs]))
            s["evals"] = float(np.mean([r["evals"] for r in rs]))
            s["kl_pol"] = float(np.mean([r["kl_pol"] for r in rs]))
            pol = rs[0]["policy"]
            if pol in natpol and rs[0]["item"] != "nat":
                sp = cell_stats(rs, natpol[pol])
                s["dnll_vs_policy_native"] = sp["dnll"] if sp else None
            st[c] = s
        natn = [r["nll"] for r in rows if r["item"] == "native"]
        firsts = [m.get("nll_first") for (d_, p_, _), m in meta.items() if d_ == ds and p_ == pn and m.get("nll_first") is not None]
        block = {"native_ppl": math.exp(float(np.mean(natn))), "native_nll": float(np.mean(natn)), "n_tok": len(natn),
                 "n_doc": len({r["uid"] for r in rows if r["item"] == "native"}),
                 "first_target_nll_prefill_mean": float(np.mean(firsts)) if firsts else None,
                 "cells": {c: {k: v for k, v in s.items() if k != "per_doc"} for c, s in st.items()},
                 "rank": rank_block(st)}
        # rank agreement per KV policy (corrector ordering within a cache map) and DiD corrector x KV vs full
        pols = sorted({c.split("|")[-1] for c in st})
        block["rank_by_policy"] = {p: rank_block({c: s for c, s in st.items() if c.endswith("|" + p)}) for p in pols}
        did = {}
        for c, s in st.items():
            parts = c.split("|")
            if len(parts) != 3 or parts[2] == "full" or parts[0] in ("native", "nat"):
                continue
            base = st.get(f"{parts[0]}|{parts[1]}|full")
            jk = st.get(f"{parts[0]}|jac|{parts[2]}")
            jf = st.get(f"{parts[0]}|jac|full")
            if base and jk and jf:
                did[c] = (s["dnll"] - base["dnll"]) - (jk["dnll"] - jf["dnll"])
        block["did_method_x_kv_vs_jac_full"] = did
        res["panels"][f"{ds}_{pn}"] = block
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(res, open(out_path, "w"), indent=1, sort_keys=True)
    for p, b in res["panels"].items():
        print(f"== {model} {p} native PPL {b['native_ppl']:.3f} n_tok {b['n_tok']} docs {b['n_doc']}")
        for c, s in sorted(b["cells"].items(), key=lambda x: x[1]["dnll"]):
            print(f"  {c:52s} relPPL {s['rel_ppl']:.4f} [{s['rel_ppl_ci'][0]:.4f},{s['rel_ppl_ci'][1]:.4f}] "
                  f"KL {s['kl']:.2e} MM {s['mm']:.3f} pos {s['dnll_pos']:.2e} r {s['rounds']:.2f}")
        if b["rank"]:
            print("  rank:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in b["rank"].items() if k != "discordant"})


def report_exact(model, role, pattern, out_path, panels=PANELS):
    data, meta = load_rows(model, role, pattern, panels)
    res = {"model": model, "role": role, "stores": pattern, "panels": {}}
    for (ds, pn), rows in data.items():
        nat_all = [r for r in rows if r.get("type") == "native_all"]
        nn = [x for r in nat_all for x in r["nll"]]
        items = [r for r in rows if r.get("type") == "item"]
        nat = {(r["uid"], r["pos"]): r["nll_nat"] for r in items}
        cells = defaultdict(list)
        for r in items:
            cells[r["item"]].append(r)
        st = {}
        for c, rs in cells.items():
            s = cell_stats([{**r, "k": r["pos"]} for r in rs], {(u, p): v for (u, p), v in nat.items()})
            if s:
                s["rounds"] = float(np.mean([r["rounds"] for r in rs]))
                s["evals"] = float(np.mean([r["evals"] for r in rs]))
                s["hid_err"] = float(np.mean([r["hid_err"] for r in rs]))
                st[c] = s
        block = {"native_ppl_all_targets": math.exp(float(np.mean(nn))) if nn else None, "native_n_tok": len(nn),
                 "native_first_target_nll": float(np.mean([r["nll_first"] for r in nat_all])) if nat_all else None,
                 "n_doc": len(nat_all), "n_pos": len({(r["uid"], r["pos"]) for r in items}),
                 "cells": {c: {k: v for k, v in s.items() if k != "per_doc"} for c, s in st.items()},
                 "rank": rank_block(st)}
        sched = sorted({c.split("|")[0] for c in st})
        block["rank_within_schedule"] = {s_: rank_block({c: v for c, v in st.items() if c.split("|")[0] == s_}) for s_ in sched}
        res["panels"][f"{ds}_{pn}"] = block
        print(f"== {model} {ds}_{pn} native PPL(all targets) {block['native_ppl_all_targets']} pos {block['n_pos']}")
        for c, s in sorted(st.items(), key=lambda x: x[1]["dnll"])[:60]:
            print(f"  {c:48s} relPPL {s['rel_ppl']:.4f} [{s['rel_ppl_ci'][0]:.4f},{s['rel_ppl_ci'][1]:.4f}] KL {s['kl']:.2e} "
                  f"MM {s['mm']:.3f} r {s['rounds']:.1f}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(res, open(out_path, "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["own", "exact"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--role", default="dev")
    ap.add_argument("--stores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (report_own if a.kind == "own" else report_exact)(a.model, a.role, a.stores, a.out)
