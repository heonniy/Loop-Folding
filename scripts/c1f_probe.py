"""C1F paired-record collector: F1 (direction-magnitude oracle), F4 (directional propagation), F7 (native readout
directional sensitivity). Manifest-driven (configs/c1f/split_<model>.json), restartable per uid (UidStore markers).

All interventions use the exact teacher-forced full-depth prefix KV of the frozen reference generation, recomputed in
--dtype (fp32 primary). Every candidate batch carries an unperturbed row (zero control). Exact full-vocabulary KL.

  F1  anchor a (observe h_0..h_a) -> h_{a+k}: predictors const/linear/mean2/mean4/second/geom, each with variants
      est | estdir_truemag | truedir_estmag | proj_signed | proj_pos, plus oracle (=truth, noise floor). Hidden metrics
      vs truth; candidate at b=a+k<D gets one exact step F_b (corrected-state error) and the exact tail to D;
      final readout vs native D readout.
  F4  perturbation anchor i: e = mag*||h_i||*v for directions v (random x3, next native update (oracle) +/-,
      previous update (observable) +/-, random in past-update span / orthogonal complement, actual predictor
      errors (real norm + normalized), optional Krylov high/low local-gain directions (FD JVP + autograd VJP),
      Dory: random off massive coordinates). T_i(e)=F_i(h+e)-F_i(h), gain, angle, drift, span energies, exact tail
      to D (per-depth error norms), final readout.
  F7  at h_D: e_D for directions (random x3, last native update, past span / orth, predictor error propagated to D,
      F4-propagated random / previous-update directions, +/- gradient of the reference top1-vs-runner-up margin),
      native readout only.

python scripts/c1f_probe.py --model ouro14t --split fit --exp f1,f4,f7 --tier smoke --shard 0/1 --tag smoke --dry-run
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import load, build_prompt, stable_int  # noqa: E402
from loopfold.c1f import (UidStore, config_hash, nrm, predictors, decomposition_identity, decomposition_identity_scaled, span_basis,  # noqa: E402
                          span_energy, rand_unit, rand_in_span, rand_orth_to, PROTOCOL)

ROOT = os.path.join(os.path.dirname(__file__), "..")
PLAN = json.load(open(f"{ROOT}/configs/c1f_plan.json"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--split", required=True, choices=["fit", "cal", "test", "policy"])
ap.add_argument("--exp", default="f1,f4,f7")
ap.add_argument("--tier", default="smoke", choices=["smoke", "mechanism", "jacobian", "heldout"])
ap.add_argument("--n_problems", type=int, default=0, help="override tier problem count (0 = tier default)")
ap.add_argument("--npos", type=int, default=0, help="override tier positions per problem")
ap.add_argument("--anchors", default="", help="override anchors (comma)")
ap.add_argument("--mags", default="", help="F4/F7 relative magnitudes (comma); default plan magnitudes")
ap.add_argument("--stress_frac", type=float, default=PLAN["stress_fraction"])
ap.add_argument("--krylov", type=int, default=0, help="F4 Krylov dim for high/low local-gain directions (0 = off)")
ap.add_argument("--krylov_anchors", default="", help="anchors that get Krylov directions (default: all F4 anchors)")
ap.add_argument("--vec_frac", type=float, default=1.0, help="fraction of positions whose F4/F7 vectors are saved")
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--chunk", type=int, default=256, help="candidate rows per backbone call (batch shape; >= rows of one "
                "F4/F7 batch keeps the zero control in the same call)")
ap.add_argument("--mag_scale", default="auto", choices=["auto", "full", "nonmassive", "both"],
                help="injection norm reference: ||h|| (full) or ||h restricted to non-massive coords||; auto = both for "
                     "models with massive coordinates (Dory), full otherwise")
ap.add_argument("--fp64_frac", type=float, default=0.25, help="fraction of positions with an extra fp64 log-softmax/KL")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--tag", default="smoke")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--no-verify", action="store_true", help="skip checksum verification when testing completion")
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D = spec.d_ref
SPLIT = json.load(open(f"{ROOT}/configs/c1f/split_{args.model}.json"))
EXPS = [e for e in args.exp.split(",") if e]
mcfg = PLAN["models"][args.model]
ANCH = [int(x) for x in args.anchors.split(",")] if args.anchors else [a for a in mcfg["anchors"] if a < D]
HOR = mcfg["horizons"]
MAGS = [float(x) for x in args.mags.split(",")] if args.mags else PLAN["magnitudes"]
KANCH = [int(x) for x in args.krylov_anchors.split(",")] if args.krylov_anchors else ANCH
SEEDS = SPLIT["direction_seeds"]
MASS = SPLIT["massive_coords"]["coords"]
SCALES = (["full", "nonmassive"] if MASS else ["full"]) if args.mag_scale in ("auto", "both") else [args.mag_scale]
assert MASS or SCALES == ["full"], "nonmassive scale needs massive coordinates"
# sensitive fp32 analysis: no TF32 anywhere (recorded in the config)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
tier = PLAN["tiers"][{"smoke": "smoke", "mechanism": "mechanism", "jacobian": "jacobian", "heldout": "heldout"}[args.tier]]
n_prob = args.n_problems or tier.get("problems_per_model") or tier.get("profile_problems") or tier.get("problems")
npos = args.npos or tier["positions"]

# ------------------------------------------------------------------------------------------------ work list
uids = SPLIT["roles"][args.split]
by_ds = {}
for u in sorted(uids, key=lambda u: stable_int(f"{PLAN['seeds']['selection']}|order|{u}")):
    by_ds.setdefault(SPLIT["meta"][u]["ds"], []).append(u)
order = []
while any(by_ds.values()):
    for d in PLAN["datasets"]:
        if by_ds.get(d):
            order.append(by_ds[d].pop(0))
order = order[:n_prob]
k_sh, n_sh = map(int, args.shard.split("/"))
mine = [u for u in order if stable_int(u) % n_sh == k_sh]


def pick_positions(u):
    p = SPLIT["positions"][u]
    pos, reg = p["pos"], p["region"]
    ans = [t for t, r in zip(pos, reg) if r == "answer"]
    rest = sorted([t for t, r in zip(pos, reg) if r != "answer"], key=lambda t: stable_int(f"{u}|{t}|posorder"))
    sel = (ans[-1:] + rest)[:npos] if npos < len(pos) else pos
    return sorted(sel)


cfg = {"protocol": PROTOCOL, "model": args.model, "revision": spec.revision, "split": args.split, "exp": EXPS,
       "tier": args.tier, "n_problems": n_prob, "npos": npos, "anchors": ANCH, "horizons": HOR, "mags": MAGS,
       "stress_frac": args.stress_frac, "krylov": args.krylov, "krylov_anchors": KANCH, "dtype": args.dtype,
       "seeds": SEEDS, "massive": MASS, "mag_scales": SCALES, "fp64_frac": args.fp64_frac, "chunk": args.chunk,
       "tf32": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32},
       "probe_version": 2, "split_sha": __import__("hashlib").sha256(
           json.dumps(SPLIT["roles"], sort_keys=True).encode()).hexdigest()[:16]}
CH = config_hash(cfg)
store = UidStore(f"{RAW}/c1f/{PROTOCOL}/{args.split}/{args.model}/{'-'.join(EXPS)}_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u, verify=not args.no_verify)]
print(json.dumps({"model": args.model, "split": args.split, "exp": EXPS, "tier": args.tier, "config_hash": CH,
                  "store": store.root, "problems_total": len(order), "this_shard": len(mine), "todo": len(todo),
                  "positions_per_problem": npos, "anchors": ANCH}), flush=True)
json.dump(cfg, open(f"{store.root}/config_{CH}.json", "w"), indent=1, sort_keys=True)
if args.dry_run:
    for u in todo:
        print("  would run", u, pick_positions(u))
    sys.exit(0)
if not todo:
    print("ALLDONE (nothing to do)")
    sys.exit(0)

# ------------------------------------------------------------------------------------------------ model
from loopfold.engine import Engine, load_native  # noqa: E402

dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
model, tok = load_native(spec, depth=D, dtype=dt)
for p_ in model.parameters():
    p_.requires_grad_(False)
items = {}
for d in {SPLIT["meta"][u]["ds"] for u in todo}:
    for it in load(d):
        items[it["uid"]] = it
refs = {}
import glob  # noqa: E402
for u in todo:
    tag = SPLIT["positions"][u]["ref_tag"]
    sp = "discovery" if args.split in ("fit", "cal") else "heldout"
    ds = SPLIT["meta"][u]["ds"]
    for f in sorted(glob.glob(f"{RAW}/e01/{tag}/{args.model}/d{D}/{ds}_{sp}*.jsonl")):
        for l in open(f):
            if u in l:
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                if r["uid"] == u:
                    refs[u] = r
prepared, maxlen = [], 0
for u in todo:
    r = refs[u]
    p_ids = build_prompt(tok, items[u], spec.family)
    g_ids = list(r["gen_ids"]) if r.get("gen_ids") is not None else tok(r["text"], add_special_tokens=False)["input_ids"]
    assert len(p_ids) == SPLIT["positions"][u]["P"] and len(g_ids) == SPLIT["positions"][u]["G"], f"P/G mismatch {u}"
    prepared.append((u, r, p_ids, g_ids))
    maxlen = max(maxlen, len(p_ids) + len(g_ids))
eng = Engine(spec, model, B=1, T=maxlen + 8, D=D)
dev = eng.dev
NM = torch.ones(eng.H, dtype=torch.bool, device=dev)
NM[MASS] = False


@torch.no_grad()
def F(i, X, t, e_t):
    outs = []
    for c in range(0, X.shape[0], args.chunk):
        outs.append(eng.cand_core(0, t, i, X[c:c + args.chunk].to(dt), e_t).float())
    return torch.cat(outs)


@torch.no_grad()
def readout_logits(X, t):
    outs = []
    for c in range(0, X.shape[0], args.chunk):
        outs.append(eng.head(eng.cand_readout(0, t, X[c:c + args.chunk].to(dt))).float())
    return torch.cat(outs)


@torch.no_grad()
def readout_lp(X, t):
    return torch.log_softmax(readout_logits(X, t), -1)


@torch.no_grad()
def kl64(logits, ref_logits):
    """exact KL(p_ref || p) with log-softmax and sum in float64 (numerical-floor check of the fp32 KL)"""
    rl = torch.log_softmax(ref_logits.double(), -1)
    out = []
    for c in range(0, logits.shape[0], 64):
        l = torch.log_softmax(logits[c:c + 64].double(), -1)
        out.append((rl.exp()[None] * (rl[None] - l)).sum(-1))
    return torch.cat(out).tolist()


def hscale(h, scale):
    return float(nrm(h)) if scale == "full" else float(h[NM].norm())


def mshare(V):
    """energy share of the massive coordinates per row (None without massive coordinates)"""
    if not MASS:
        return [None] * V.shape[0]
    return (V[:, ~NM].pow(2).sum(-1) / V.pow(2).sum(-1).clamp_min(1e-30)).tolist()


@torch.no_grad()
def matched_random_final(eD, hD, r, t, ref_lp):
    """readout KL (vs ref_lp) of h_D + ||eD_q|| r for a fixed random unit r: the matched-norm random-direction
    counterpart of each actual final error eD_q (F8 direction effect at the output)"""
    n = nrm(eD)
    X = hD[None] + n[:, None] * r[None]
    lp = readout_lp(X, t)
    return (ref_lp.exp()[None] * (ref_lp[None] - lp)).sum(-1).tolist(), (lp.argmax(-1) == ref_lp.argmax()).tolist()

@torch.no_grad()
def tail(X, b_start, t, e_t):
    """X [R,H] states at boundary b_start (per-row ints allowed) -> states at D, applying F_b.. exactly"""
    Z = X.clone()
    b = torch.as_tensor(b_start, device=dev).expand(X.shape[0]) if not torch.is_tensor(b_start) else b_start
    for i in range(int(b.min()), D):
        idx = torch.nonzero(b <= i).flatten()
        if idx.numel():
            Z[idx] = F(i, Z[idx], t, e_t)
    return Z


def out_metrics(lp, ref_lp, target, ref_top1, ref_runner):
    """lp [R,V] vs native ref_lp [V]: exact KL(p_ref||p), top1 agreement, ref-top1 margin, target logprob"""
    rp = ref_lp.exp()
    kl = (rp[None] * (ref_lp[None] - lp)).sum(-1)
    top1 = lp.argmax(-1)
    other = lp.clone()
    other[:, ref_top1] = -float("inf")
    marg = lp[:, ref_top1] - other.max(-1).values
    return {"kl": kl.tolist(), "agree": (top1 == ref_top1).tolist(), "ref_margin": marg.tolist(),
            "target_lp": lp[:, target].tolist(), "top1": top1.tolist()}


def jvp_fd(i, h, v, t, e_t, rel=1e-3):
    eps = rel * float(nrm(h))
    Y = F(i, torch.stack([h + eps * v, h - eps * v]), t, e_t)
    return (Y[0] - Y[1]) / (2 * eps)


def vjp(i, h, w, t, e_t):
    with torch.enable_grad():
        x = h.detach().clone().to(dt).requires_grad_(True)
        y = eng.cand_core(0, t, i, x[None], e_t)[0].float()
        (g,) = torch.autograd.grad(y, x, grad_outputs=w.to(y.dtype))
    return g.float()


def krylov_dirs(i, h, t, e_t, k, seed):
    """Krylov subspace of J^T J from a seeded start; Ritz vectors of the largest / smallest local gain inside it.
    Returns (v_hi, s_hi, v_lo, s_lo, adjoint_rel_err, iters). Local estimate only (not a global bound / minimum)."""
    v = rand_unit(1, h.shape[0], seed, device=dev)[0]
    Q, JQ = [], []
    adj = None
    for j in range(k):
        for q in Q:  # Gram-Schmidt
            v = v - (v @ q) * q
        v = v / v.norm().clamp_min(1e-30)
        Q.append(v)
        Jv = jvp_fd(i, h, v, t, e_t)
        JQ.append(Jv)
        w = vjp(i, h, Jv, t, e_t)  # J^T J v
        if adj is None:  # adjoint consistency <Jv, Jv> (FD) vs <J^T Jv, v> (autograd)
            adj = float(((Jv @ Jv) - (w @ v)).abs() / (Jv @ Jv).clamp_min(1e-30))
        v = w
    Qm, JQm = torch.stack(Q), torch.stack(JQ)
    M = (JQm @ JQm.T).double()
    ev, evec = torch.linalg.eigh(M)
    vhi = (evec[:, -1].float() @ Qm)
    vlo = (evec[:, 0].float() @ Qm)
    return (vhi / vhi.norm(), float(ev[-1].clamp_min(0).sqrt()), vlo / vlo.norm(), float(ev[0].clamp_min(0).sqrt()),
            adj, k)


# ------------------------------------------------------------------------------------------------ experiments
def run_f1(u, t, Hs, e_t, LPref, ref_top1, ref_runner, target, base, g, r, fp64, ref_logits):
    rows, X, meta = [], [], []
    hor = sorted(set([k for k in HOR] + [D - a for a in ANCH]))
    for a in ANCH:
        for k in [k for k in hor if a + k <= D]:
            h, truth = Hs[a], Hs[a + k]
            d = truth - h
            m = float(nrm(d))
            u_d = d / max(m, 1e-30)
            preds = predictors(Hs, a, k)
            cands = [("const", "est", h), ("oracle", "truth", truth)]
            for p, x in preds.items():
                if p == "const":
                    continue
                dh = x - h
                mh = float(nrm(dh))
                if mh <= 1e-30:
                    cands.append((p, "zero_update", x))
                    continue
                uh = dh / mh
                proj = float(d @ uh)
                cands += [(p, "est", x), (p, "estdir_truemag", h + m * uh), (p, "truedir_estmag", h + mh * u_d),
                          (p, "proj_signed", h + proj * uh), (p, "proj_pos", h + max(proj, 0.0) * uh)]
            for p, var, x in cands:
                dh = x - h
                mh = float(nrm(dh))
                row = dict(base, exp="f1", anchor=a, horizon=k, target_b=a + k, predictor=p, variant=var,
                           rel_err=float(nrm(x - truth) / nrm(truth)), err_over_disp=float(nrm(x - truth)) / max(m, 1e-30),
                           disp_norm=m, disp_rel=m / float(nrm(h)), est_disp_norm=mh, mag_ratio=mh / max(m, 1e-30),
                           cos=(float(torch.nn.functional.cosine_similarity(dh, d, dim=0)) if mh > 1e-30 and m > 1e-30
                                else None),
                           identity=(decomposition_identity(dh, d) if mh > 1e-30 and m > 1e-30 else None),
                           identity_scaled=(decomposition_identity_scaled(dh, d) if mh > 1e-30 and m > 1e-30 else None))
                rows.append(row)
                X.append(x)
                meta.append(a + k)
    X = torch.stack(X)
    b = torch.tensor(meta, device=dev)
    # one exact correction step at b (b<D): state error at b+1
    corr_err = [None] * len(rows)
    lt = torch.nonzero(b < D).flatten()
    if lt.numel():
        Y1 = torch.empty_like(X[lt])
        for bb in sorted(set(b[lt].tolist())):
            sel = torch.nonzero(b[lt] == bb).flatten()
            Y1[sel] = F(bb, X[lt][sel], t, e_t)
        tr = Hs[b[lt] + 1]
        ce = (nrm(Y1 - tr) / nrm(tr)).tolist()
        for q, idx in enumerate(lt.tolist()):
            corr_err[idx] = ce[q]
    ZD = tail(X, b, t, e_t)
    lg = readout_logits(ZD, t)
    lp = torch.log_softmax(lg, -1)
    om = out_metrics(lp, LPref, target, ref_top1, ref_runner)
    eD = ZD - Hs[D][None]
    fin_err = (nrm(eD) / nrm(Hs[D])).tolist()
    cg = torch.nn.functional.cosine_similarity(eD, g[None], dim=-1).tolist() if g is not None else [None] * len(rows)
    rk, ra = matched_random_final(eD, Hs[D], r, t, LPref)
    k64 = kl64(lg, ref_logits) if fp64 else [None] * len(rows)
    ms_in = mshare(X - Hs[b])
    ms_D = mshare(eD)
    for q, row in enumerate(rows):
        row.update(corr1_rel_err=corr_err[q], final_rel_err=fin_err[q], fin_kl=om["kl"][q], fin_agree=om["agree"][q],
                   fin_ref_margin=om["ref_margin"][q], fin_target_lp=om["target_lp"][q], fin_kl64=k64[q],
                   final_err_abs=float(nrm(eD[q])), cos_eD_margin_grad=cg[q], fin_kl_rand_matched=rk[q],
                   fin_agree_rand_matched=ra[q], mass_share_err=ms_in[q], mass_share_eD=ms_D[q])
    return rows


def massive_dirs(h, tagseed):
    """Dory: directions supported only on the massive coordinates (matched-magnitude controls)"""
    out = []
    if not MASS:
        return out
    v = rand_unit(1, h.shape[0], stable_int(f"mass|{tagseed}"), device=dev)[0]
    v[NM] = 0
    out.append(("mass_rand", v / v.norm(), "random"))
    hm = h.clone()
    hm[NM] = 0
    if float(hm.norm()) > 1e-30:
        out += [("mass_h+", hm / hm.norm(), "observable"), ("mass_h-", -hm / hm.norm(), "observable")]
    return out


def f4_directions(u, t, i, Hs, Qpast, Qfull):
    H = Hs.shape[-1]
    dirs = []
    for s in SEEDS:
        dirs.append((f"rand_s{s}", rand_unit(1, H, stable_int(f"{s}|{u}|{t}|{i}|f4"), device=dev)[0], "random"))
    if MASS:
        v = rand_unit(1, H, stable_int(f"nm|{u}|{t}|{i}"), device=dev)[0]
        v[~NM] = 0
        dirs.append(("rand_offmassive", v / v.norm(), "random"))
        dirs += massive_dirs(Hs[i], f"{u}|{t}|{i}|f4")
    un = Hs[i + 1] - Hs[i]
    if float(nrm(un)) > 1e-30:
        dirs += [("upd_next+", un / nrm(un), "oracle"), ("upd_next-", -un / nrm(un), "oracle")]
    if i >= 1:
        up = Hs[i] - Hs[i - 1]
        if float(nrm(up)) > 1e-30:
            dirs += [("upd_prev+", up / nrm(up), "observable"), ("upd_prev-", -up / nrm(up), "observable")]
    if Qpast is not None and Qpast.shape[0] >= 2:
        dirs.append(("span_in", rand_in_span(Qpast, stable_int(f"in|{u}|{t}|{i}")).float(), "observable"))
    if Qpast is not None:
        dirs.append(("span_orth", rand_orth_to(Qpast, H, stable_int(f"or|{u}|{t}|{i}"), dev), "observable"))
    return dirs


def run_f4(u, t, i, Hs, e_t, LPref, ref_top1, ref_runner, target, base, stress, save_vec, prop_req, g, r, fp64,
           ref_logits):
    h = Hs[i]
    hn = float(nrm(h))
    hn_next = float(nrm(Hs[i + 1]))
    Qpast = span_basis(Hs[1:i + 1] - Hs[:i]) if i >= 1 else None
    Qfull = span_basis(Hs[1:] - Hs[:-1])
    dirs = f4_directions(u, t, i, Hs, Qpast, Qfull)
    # conds: (name, kind, mag, intended vector, scale)
    conds = [("zero", "control", 0.0, torch.zeros_like(h), "none")]
    # actual predictor errors at this boundary (predict h_i from earlier exact anchors), real norm, unmasked
    for k in (1, 2):
        if i - k >= 0:
            for p, x in predictors(Hs, i - k, k).items():
                if p in ("const", "linear", "geom"):
                    ev = x - h
                    if float(nrm(ev)) > 1e-30:
                        conds.append((f"prederr_{p}_k{k}", "actual", float(nrm(ev)) / hn, ev, "actual"))
                        dirs.append((f"prederr_{p}_k{k}", ev / nrm(ev), "actual_dir"))
    kry = None
    if args.krylov and i in KANCH:
        vhi, shi, vlo, slo, adj, kk = krylov_dirs(i, h, t, e_t, args.krylov, stable_int(f"kry|{u}|{t}|{i}"))
        dirs += [("kry_hi", vhi, "oracle_local"), ("kry_lo", vlo, "oracle_local")]
        kry = {"sigma_hi": shi, "sigma_lo": slo, "adjoint_rel_err": adj, "k": kk,
               "mass_share_hi": mshare(vhi[None])[0], "mass_share_lo": mshare(vlo[None])[0]}
    mags = MAGS + ([PLAN["stress_magnitude"]] if stress else [])
    for sc in SCALES:
        hs = hscale(h, sc)
        for mg in mags:
            for dn, v, kind in dirs:
                conds.append((dn, kind, mg, v * mg * hs, sc))
    Ev = torch.stack([c[3] for c in conds])
    X = (h[None] + Ev).to(dt).float()
    Eact = X - h[None]  # actually injected (post-cast) error
    Y = F(i, X, t, e_t)
    T = Y - Y[0:1]
    errs = [nrm(T)]
    Z = Y
    for b in range(i + 1, D):
        Z = F(b, Z, t, e_t)
        errs.append(nrm(Z - Z[0:1]))
    eD = Z - Z[0:1]
    lg = readout_logits(Z, t)
    lp = torch.log_softmax(lg, -1)
    om = out_metrics(lp, lp[0], target, int(lp[0].argmax()), None)
    om_ref = out_metrics(lp, LPref, target, ref_top1, ref_runner)
    k64 = kl64(lg, lg[0]) if fp64 else [None] * len(conds)
    rk, ra = matched_random_final(eD, Z[0], r, t, lp[0])
    cg = torch.nn.functional.cosine_similarity(eD, g[None], dim=-1).tolist() if g is not None else [None] * len(conds)
    TE = torch.stack(errs, 1)
    Ein = nrm(Eact)
    cosET = torch.nn.functional.cosine_similarity(Eact, T, dim=-1)
    cast_cos = torch.nn.functional.cosine_similarity(Eact, Ev, dim=-1)
    cast_rel = nrm(Eact - Ev) / nrm(Ev).clamp_min(1e-30)
    drift = nrm(T - Eact)
    eP, tP = span_energy(Eact, Qpast), span_energy(T, Qpast)
    eF, tF, dF = span_energy(Eact, Qfull), span_energy(T, Qfull), span_energy(eD, Qfull)
    ms_e, ms_T, ms_D = mshare(Eact), mshare(T), mshare(eD)
    un = Hs[i + 1] - h
    cos_un = torch.nn.functional.cosine_similarity(Eact, un[None], dim=-1)
    if MASS:
        Ein_nm, Tout_nm = Eact[:, NM].norm(dim=-1), T[:, NM].norm(dim=-1)
        hnm = float(h[NM].norm())
    # antisymmetry for +/- pairs at the same magnitude and scale
    idx = {(c[0], c[2], c[4]): q for q, c in enumerate(conds)}
    rows = []
    for q, (cn, kind, mg, _, sc) in enumerate(conds):
        anti = None
        if cn.endswith("+") and (cn[:-1] + "-", mg, sc) in idx:
            q2 = idx[(cn[:-1] + "-", mg, sc)]
            anti = float(nrm(T[q] + T[q2]) / nrm(T[q]).clamp_min(1e-30))
        ein = float(Ein[q])
        live = ein > 0
        rows.append(dict(base, exp="f4", anchor=i, cond=cn, kind=kind, mag=mg, mag_scale=sc, stress=mg >= 1.0,
                         rel_in=ein / hn, rel_in_nm=float(Ein_nm[q]) / hnm if MASS else None,
                         E_in=ein, E_out=float(nrm(T[q])), gain=float(nrm(T[q])) / max(ein, 1e-30) if live else None,
                         gain_rel=(float(nrm(T[q])) / hn_next) / (ein / hn) if live else None,
                         gain_nm=(float(Tout_nm[q]) / max(float(Ein_nm[q]), 1e-30) if MASS and float(Ein_nm[q]) > 0
                                  else None),
                         cos_e_T=float(cosET[q]) if live else None, cos_e_updnext=float(cos_un[q]) if live else None,
                         cast_cos=float(cast_cos[q]) if live else None, cast_rel_err=float(cast_rel[q]) if live else None,
                         drift_ratio=float(drift[q]) / max(ein, 1e-30) if live else None,
                         span_past_e=float(eP[q]), span_past_T=float(tP[q]), span_full_e=float(eF[q]),
                         span_full_T=float(tF[q]), span_full_eD=float(dF[q]), antisym=anti,
                         mass_share_e=ms_e[q], mass_share_T=ms_T[q], mass_share_eD=ms_D[q],
                         gain_to_depth=[float(x) / max(ein, 1e-30) if live else None for x in TE[q].tolist()],
                         abs_err_to_depth=TE[q].tolist(), rel_err_D=float(nrm(eD[q]) / nrm(Hs[D])),
                         final_err_abs=float(nrm(eD[q])),
                         fin_kl=om["kl"][q], fin_kl64=k64[q], fin_agree=om["agree"][q], fin_ref_margin=om["ref_margin"][q],
                         fin_target_lp=om["target_lp"][q], fin_agree_native=om_ref["agree"][q],
                         fin_kl_native=om_ref["kl"][q], fin_kl_rand_matched=rk[q], fin_agree_rand_matched=ra[q],
                         cos_eD_margin_grad=cg[q] if live else None,
                         krylov=kry if cn.startswith("kry") else None,
                         h_norm=hn, h_norm_nm=hnm if MASS else None, upd_next_norm=float(nrm(un))))
    vec = None
    if save_vec:
        vec = {f"f4/{t}/{i}/E_in": Eact.cpu(), f"f4/{t}/{i}/T": T.cpu(), f"f4/{t}/{i}/e_D": eD.cpu()}
    # propagated final-error directions requested by F7 (same position)
    for name, key in prop_req.items():
        if key in idx and float(nrm(eD[idx[key]])) > 0:
            prop_req[name] = eD[idx[key]] / nrm(eD[idx[key]])
        else:
            prop_req[name] = None
    return rows, vec


def margin_grad(hD, t, ref_top1, ref_runner):
    with torch.enable_grad():
        x = hD.detach().clone().to(dt).requires_grad_(True)
        lg = eng.head(eng.cand_readout(0, t, x[None]))[0]
        m = lg[ref_top1] - lg[ref_runner]
        (g,) = torch.autograd.grad(m, x)
    return g.float()


def run_f7(u, t, Hs, e_t, LPref, ref_top1, ref_runner, target, base, stress, save_vec, prop, g, fp64, ref_logits):
    hD = Hs[D]
    hn = float(nrm(hD))
    H = hD.shape[0]
    Qfull = span_basis(Hs[1:] - Hs[:-1])
    dirs = [(f"rand_s{s}", rand_unit(1, H, stable_int(f"{s}|{u}|{t}|f7"), device=dev)[0], "random") for s in SEEDS]
    if MASS:
        v = rand_unit(1, H, stable_int(f"nm7|{u}|{t}"), device=dev)[0]
        v[~NM] = 0
        dirs.append(("rand_offmassive", v / v.norm(), "random"))
        dirs += massive_dirs(hD, f"{u}|{t}|f7")
    ul = Hs[D] - Hs[D - 1]
    if float(nrm(ul)) > 1e-30:
        dirs.append(("upd_last", ul / nrm(ul), "observable"))
    if Qfull is not None and Qfull.shape[0] >= 2:
        dirs.append(("span_in", rand_in_span(Qfull, stable_int(f"in7|{u}|{t}")).float(), "observable"))
    dirs.append(("span_orth", rand_orth_to(Qfull, H, stable_int(f"or7|{u}|{t}"), dev), "observable"))
    # predictor error at D-1 (const, k=1) propagated through F_{D-1}: actual final-error direction
    if D - 2 >= 0:
        x = predictors(Hs, D - 2, 1)["const"]  # const estimate of h_{D-1}
        Y = F(D - 1, torch.stack([Hs[D - 1], x]), t, e_t)
        ev = Y[1] - Y[0]
        if float(nrm(ev)) > 1e-30:
            dirs.append(("prederr_const_prop", ev / nrm(ev), "actual_dir"))
    for name, v in prop.items():
        if v is not None:
            dirs.append((name, v, "propagated"))
    if g is not None and float(nrm(g)) > 0:
        dirs += [("margin_grad-", -g / nrm(g), "oracle_local"), ("margin_grad+", g / nrm(g), "oracle_local")]
    conds = [("zero", "control", 0.0, torch.zeros_like(hD), "none")]
    mags = MAGS + ([PLAN["stress_magnitude"]] if stress else [])
    for sc in SCALES:
        hs = hscale(hD, sc)
        for mg in mags:
            for dn, v, kind in dirs:
                conds.append((dn, kind, mg, v * mg * hs, sc))
    Ev = torch.stack([c[3] for c in conds])
    X = (hD[None] + Ev).to(dt).float()
    Eact = X - hD[None]
    lg = readout_logits(X, t)
    lp = torch.log_softmax(lg, -1)
    om = out_metrics(lp, lp[0], target, int(lp[0].argmax()), None)
    om_ref = out_metrics(lp, LPref, target, ref_top1, ref_runner)
    k64 = kl64(lg, lg[0]) if fp64 else [None] * len(conds)
    dl = (lp - lp[0:1])
    dl = dl - dl.mean(-1, keepdim=True)
    rms = dl.pow(2).mean(-1).sqrt()
    cg = torch.nn.functional.cosine_similarity(Eact, g[None], dim=-1).tolist() if g is not None else [None] * len(conds)
    cast_cos = torch.nn.functional.cosine_similarity(Eact, Ev, dim=-1)
    ms = mshare(Eact)
    rows = []
    for q, (cn, kind, mg, _, sc) in enumerate(conds):
        live = float(nrm(Eact[q])) > 0
        rows.append(dict(base, exp="f7", cond=cn, kind=kind, mag=mg, mag_scale=sc, stress=mg >= 1.0,
                         rel_in=float(nrm(Eact[q])) / hn, E_in=float(nrm(Eact[q])),
                         rel_in_nm=float(Eact[q][NM].norm() / hD[NM].norm()) if MASS else None,
                         span_full_e=float(span_energy(Eact[q:q + 1], Qfull)[0]), mass_share_e=ms[q],
                         cos_margin_grad=cg[q] if live else None, cast_cos=float(cast_cos[q]) if live else None,
                         kl=om["kl"][q], kl64=k64[q], agree=om["agree"][q], ref_margin=om_ref["ref_margin"][q],
                         target_lp=om["target_lp"][q], logit_rms=float(rms[q]), kl_native=om_ref["kl"][q],
                         agree_native=om_ref["agree"][q], grad_norm=float(nrm(g)) if g is not None else None,
                         h_norm=hn, h_norm_nm=float(hD[NM].norm()) if MASS else None))
    vec = {f"f7/{t}/E": Eact.cpu()} if save_vec else None
    return rows, vec


# ------------------------------------------------------------------------------------------------ main loop
t_all = time.time()
torch.cuda.reset_peak_memory_stats()
for n_done, (u, r, p_ids, g_ids) in enumerate(prepared):
    t0 = time.time()
    ids = p_ids + g_ids
    pos = pick_positions(u)
    pinfo = SPLIT["positions"][u]
    if spec.family == "huginn":
        eng.set_s0(0, r["seed"])
    with torch.no_grad():
        out = eng.prefill(0, torch.tensor(ids, dtype=torch.long), depth=D, capture_pos=pos)
    ST = out["states"].float()
    E = out.get("e")
    rows, vecs = [], {}
    rng = random.Random(stable_int(f"{u}|c1f|stress"))
    for j, t in enumerate(pos):
        Hs = ST[:, j]
        e_t = None if E is None else E[j]
        with torch.no_grad():
            LP = readout_lp(Hs, t)
        LPref = LP[D]
        top2 = LPref.topk(2).indices.tolist()
        target = ids[t + 1]
        reg = pinfo["region"][pinfo["pos"].index(t)]
        base = {"uid": u, "ds": SPLIT["meta"][u]["ds"], "stratum": SPLIT["meta"][u]["stratum"],
                "group": SPLIT["group"][u], "split": args.split, "model": args.model, "pos": t, "region": reg,
                "w_uniform": pinfo["w_uniform"][pinfo["pos"].index(t)], "correct": pinfo["correct"],
                "gen_frac": (t - (pinfo["P"] - 1)) / max(1, pinfo["G"] - 1), "dtype": args.dtype,
                "ref_margin0": float(LPref.topk(2).values[0] - LPref.topk(2).values[1]),
                "ref_entropy": float(-(LPref.exp() * LPref).sum()), "target_is_ref_top1": target == top2[0]}
        stress = rng.random() < args.stress_frac
        save_vec = rng.random() < args.vec_frac
        fp64 = rng.random() < args.fp64_frac
        with torch.no_grad():
            ref_logits = readout_logits(Hs[D:D + 1], t)[0]
        g = margin_grad(Hs[D], t, top2[0], top2[1])
        r_fin = rand_unit(1, Hs.shape[-1], stable_int(f"fin|{u}|{t}"), device=dev)[0]
        # zero control: F_i(h_i) vs stored h_{i+1} (same dtype path) and readout of h_D vs itself
        with torch.no_grad():
            Zc = torch.stack([F(i, Hs[i:i + 1], t, e_t)[0] for i in range(D)])
        rows.append(dict(base, exp="pos", zero_ctrl_rel=(nrm(Zc - Hs[1:]) / nrm(Hs[1:])).tolist(),
                         h_norm_by_depth=nrm(Hs).tolist(), upd_norm_by_depth=nrm(Hs[1:] - Hs[:-1]).tolist(),
                         h_nm_norm_by_depth=Hs[:, NM].norm(dim=-1).tolist() if MASS else None,
                         upd_nm_norm_by_depth=(Hs[1:] - Hs[:-1])[:, NM].norm(dim=-1).tolist() if MASS else None,
                         truth_agree_by_depth=(LP.argmax(-1) == LPref.argmax()).tolist(),
                         truth_kl_by_depth=(LPref.exp()[None] * (LPref[None] - LP)).sum(-1).tolist(),
                         truth_kl64_by_depth=kl64(readout_logits(Hs, t), ref_logits) if fp64 else None,
                         margin_grad_norm=float(nrm(g)), stress=stress, fp64=fp64))
        prop = {}
        PRIM = "nonmassive" if MASS else "full"
        if "f1" in EXPS:
            with torch.no_grad():
                rows += run_f1(u, t, Hs, e_t, LPref, top2[0], top2[1], target, base, g, r_fin, fp64, ref_logits)
        if "f4" in EXPS:
            mid = ANCH[len(ANCH) // 2]
            for i in ANCH:
                req = {}
                if "f7" in EXPS and i == mid:
                    req = {"prop_rand": ("rand_s%d" % SEEDS[0], 0.1, PRIM), "prop_upd_prev": ("upd_prev+", 0.1, PRIM),
                           "prop_prederr_const": ("prederr_const_k1", 0.1, PRIM),
                           "prop_kry_hi": ("kry_hi", 0.1, PRIM), "prop_kry_lo": ("kry_lo", 0.1, PRIM)}
                    if MASS:
                        req["prop_mass_h"] = ("mass_h+", 0.1, PRIM)
                with torch.no_grad():
                    rr, vv = run_f4(u, t, i, Hs, e_t, LPref, top2[0], top2[1], target, base, stress, save_vec, req,
                                    g, r_fin, fp64, ref_logits)
                rows += rr
                if vv:
                    vecs.update(vv)
                prop.update({f"{k}_a{i}": v for k, v in req.items()})
        if "f7" in EXPS:
            with torch.no_grad():
                rr, vv = run_f7(u, t, Hs, e_t, LPref, top2[0], top2[1], target, base, stress, save_vec, prop, g, fp64,
                                ref_logits)
            rows += rr
            if vv:
                vecs.update(vv)
            if save_vec:
                vecs[f"pos/{t}/margin_grad"] = g.cpu()
    m = store.write(u, rows, expected_rows=len(rows), vectors=vecs or None,
                    extra={"positions": pos, "sec": round(time.time() - t0, 2),
                           "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                           "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
                           "P": len(p_ids), "G": len(g_ids)})
    rp, vp, _ = store.paths(u)
    print(f"  {n_done + 1}/{len(prepared)} {u} pos={pos} rows={len(rows)} {m['sec']}s "
          f"rows_MB={os.path.getsize(rp) / 1e6:.1f} vec_MB={(os.path.getsize(vp) / 1e6 if vecs else 0):.1f} "
          f"peak={m['peak_alloc_gb']}GB total={time.time() - t_all:.0f}s", flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
