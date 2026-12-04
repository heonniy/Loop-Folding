"""E1-8 cross-token locality: can another token's native trajectory stand in for this token's update?

Inputs: neighbor state stores written by scripts/c1_probe.py (`neigh_*.safetensors`: exact boundary states h_0..h_D for
the sampled positions and their neighbors, same prefix-KV reference run) + token ids from the native tier.

For every sampled target token t (t-1 also captured) and every source s in
  prev        : t-1 (neighboring token, same problem)
  same_id     : latest earlier position with the same token id (same problem, different context)
  far         : a same-problem position > 1/3 generation away
  xprob_same  : same token id in a different problem (random draw)
  xprob_rand  : random token of a different problem
plus within-token controls
  own_prev_upd: Delta_{i-1}(t) (last-update linear rule, exact history)
  zero        : Delta = 0 (constant state)
we measure, per depth i: rel_err = ||Delta_i(t) - Delta_i(s)|| / ||Delta_i(t)|| (zero predictor = 1), cos(Delta_i(t), Delta_i(s));
and per anchor a / horizon k the transplanted-state error ||h_a(t) + (h_{a+k}(s) - h_a(s)) - h_{a+k}(t)|| / ||h_{a+k}(t)-h_a(t)||.
Massive coordinates (results/category1/geometry/{model}_nomassive.json) are zeroed before all norms. CIs: problem bootstrap.

python analysis/c1b_crosstoken.py --model huginn --tag probe_disc
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import torch
from safetensors.torch import load_file

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", default="probe_disc")
ap.add_argument("--native_tag", default="native_disc")
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--nboot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(__file__), "..")
rng = np.random.default_rng(args.seed)
gj = f"{ROOT}/results/category1/geometry/{args.model}_nomassive.json"
MASS = json.load(open(gj)).get("massive_coords_zeroed", []) if os.path.exists(gj) else []


def key(u):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", u)


# ---------------------------------------------------------------- load neighbor stores + ids
probs = {}
for f in sorted(glob.glob(f"{args.raw}/c1/{args.tag}/{args.model}/neigh_*.safetensors")):
    T = load_file(f)
    for k in T:
        if k.endswith("/cap"):
            u = k[:-4]
            probs[u] = {"cap": T[k].tolist(), "states": T[u + "/states"].float()}
nat = f"{args.raw}/c1/{args.native_tag}/{args.model}"
for u in list(probs):
    p = f"{nat}/{u}.safetensors"
    if not os.path.exists(p):
        del probs[u]
        continue
    probs[u]["ids"] = load_file(p)["ids"].tolist()
print(f"{args.model}: {len(probs)} problems with neighbor stores; massive coords masked: {MASS}")
if not probs:
    raise SystemExit("no neighbor stores yet")
D = next(iter(probs.values()))["states"].shape[0] - 1
for d_ in probs.values():
    S = d_["states"]
    if MASS:
        S[..., MASS] = 0
    d_["upd"] = S[1:] - S[:-1]  # [D, ncap, H]
# pool by token id for cross-problem same-id draws
pool_id, pool_all = {}, []
for u, d_ in probs.items():
    for j, t in enumerate(d_["cap"]):
        pool_id.setdefault(d_["ids"][t], []).append((u, j))
        pool_all.append((u, j))

ANCH = sorted({0, 1, D // 4, D // 2, (3 * D) // 4} - {D}) if D > 4 else list(range(D))
HOR = [k for k in (1, 2, 4, 8, 16) if k < D]
rows = []
for u, d_ in probs.items():
    cap, ids, S, U = d_["cap"], d_["ids"], d_["states"], d_["upd"]
    ci = {t: j for j, t in enumerate(cap)}
    lo, hi = min(cap), max(cap)
    for t in cap:
        if t - 1 not in ci:
            continue
        j = ci[t]
        src = {"prev": ("in", ci[t - 1])}
        same = [s for s in cap if s < t - 1 and ids[s] == ids[t]]
        if same:
            src["same_id"] = ("in", ci[same[-1]])
        far = [s for s in cap if abs(s - t) > (hi - lo) // 3]
        if far:
            src["far"] = ("in", ci[far[int(rng.integers(len(far)))]])
        xs = [x for x in pool_id.get(ids[t], []) if x[0] != u]
        if xs:
            src["xprob_same"] = xs[int(rng.integers(len(xs)))]
        while True:
            x = pool_all[int(rng.integers(len(pool_all)))]
            if x[0] != u:
                src["xprob_rand"] = x
                break
        ut = U[:, j]  # [D, H]
        nt = ut.norm(dim=-1).clamp_min(1e-30)
        base = {"uid": u, "pos": t}
        for name, (pu, pj) in src.items():
            if pu == "in":
                us, Ss = U[:, pj], S[:, pj]
            else:
                us, Ss = probs[pu]["upd"][:, pj], probs[pu]["states"][:, pj]
            rel = ((ut - us).norm(dim=-1) / nt).tolist()
            cos = torch.nn.functional.cosine_similarity(ut, us, dim=-1).tolist()
            tr = {}
            for a in ANCH:
                for k in HOR:
                    if a + k > D:
                        continue
                    tru = S[a + k, j] - S[a, j]
                    est = Ss[a + k] - Ss[a]
                    tr[f"{a}:{k}"] = float((est - tru).norm() / tru.norm().clamp_min(1e-30))
            rows.append(dict(base, src=name, rel=rel, cos=cos, transplant=tr))
        # within-token last-update rule (exact history) for i >= 1
        rel = [float("nan")] + ((ut[1:] - ut[:-1]).norm(dim=-1) / nt[1:]).tolist()
        cos = [float("nan")] + torch.nn.functional.cosine_similarity(ut[1:], ut[:-1], dim=-1).tolist()
        rows.append(dict(base, src="own_prev_upd", rel=rel, cos=cos, transplant={}))

print(f"{len(rows)} (target, source) pairs")
SRC = ["own_prev_upd", "prev", "same_id", "far", "xprob_same", "xprob_rand"]


def boot_med(vals_by_uid):
    us = list(vals_by_uid)
    if len(us) < 3:
        return None
    out = []
    for _ in range(args.nboot):
        pick = rng.integers(0, len(us), len(us))
        out.append(np.nanmedian(np.concatenate([vals_by_uid[us[i]] for i in pick])))
    return [float(np.nanquantile(out, .025)), float(np.nanquantile(out, .975))]


res = {"model": args.model, "tag": args.tag, "D": D, "massive_masked": MASS, "n_problems": len(probs),
       "n_targets": sum(1 for r in rows if r["src"] == "prev"), "by_source": {}}
for s in SRC:
    R = [r for r in rows if r["src"] == s]
    if not R:
        continue
    rel = np.array([r["rel"] for r in R])
    cos = np.array([r["cos"] for r in R])
    uids = [r["uid"] for r in R]
    ent = {"n": len(R), "rel_median_by_depth": np.nanmedian(rel, 0).tolist(),
           "rel_p10_by_depth": np.nanquantile(rel, .1, 0).tolist(), "rel_p90_by_depth": np.nanquantile(rel, .9, 0).tolist(),
           "frac_better_than_zero_by_depth": np.nanmean(rel < 1, 0).tolist(),
           "cos_median_by_depth": np.nanmedian(cos, 0).tolist(),
           # best achievable error if only the source *direction* were reused with an oracle scalar: sqrt(1-cos+^2)
           "oracle_scale_rel_median_by_depth": np.nanmedian(np.sqrt(1 - np.clip(cos, 0, 1) ** 2), 0).tolist()}
    # pooled over depths >= 1 with problem bootstrap
    by = {}
    for u_, v in zip(uids, rel[:, 1:]):
        by.setdefault(u_, []).append(v)
    ent["rel_median_depth_ge1"] = float(np.nanmedian(rel[:, 1:]))
    ent["ci_rel_median_depth_ge1"] = boot_med({k: np.concatenate(v) for k, v in by.items()})
    if R[0]["transplant"]:
        keys = sorted(R[0]["transplant"], key=lambda x: tuple(map(int, x.split(":"))))
        ent["transplant_median"] = {k: float(np.nanmedian([r["transplant"].get(k, np.nan) for r in R])) for k in keys}
        ent["transplant_frac_lt1"] = {k: float(np.nanmean([r["transplant"].get(k, np.nan) < 1 for r in R])) for k in keys}
    res["by_source"][s] = ent
    print(f"  {s:13s} n={len(R):6d} rel(d>=1) med {ent['rel_median_depth_ge1']:.3f} {ent['ci_rel_median_depth_ge1']} "
          f"| by depth {np.round(ent['rel_median_by_depth'], 3).tolist()[:8]} | cos {np.round(ent['cos_median_by_depth'], 3).tolist()[:8]}"
          f" | oracle-scale {np.round(ent['oracle_scale_rel_median_by_depth'], 3).tolist()[:8]}")
out = f"{ROOT}/results/category1/crosstoken_{args.model}_{args.tag}.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
