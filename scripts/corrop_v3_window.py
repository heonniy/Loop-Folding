"""corrop-v3 runner: window rollouts, true W/K/S sliding schedules (incl. overlap S<W with warm start, pruned
endpoint-only / selected-depth paths), on-policy correction pairs, mechanism probes and block-level hooks, on actual
models with exact teacher-forced prefix KV (frozen native reference generation). v2 runner logic, v3 store namespace.

Data: --data old  -> configs/c1f/split_<model>.json roles fit/cal/policy/test (old test is EXPOSED; label as such)
      --data fresh -> configs/corrop_v3_splits/split_<model>.json roles test/policy (frozen fresh confirmation data)
Rows (store $LF_RAW/corrop/v3/<data>_<split>/<model>/<exp>_<tag>/):
  pos     native early-exit (= native reduced-depth readout of h_r, its own exact KV semantics) KL/agree per depth r
  win     per window/method: per-round KL/agree vs native depth D, hidden errors, residuals, op/probe calls
  stride  per schedule/method (v2-compatible fields): rounds, evals (lane evaluations incl. probe lanes), committed
          hidden errors, final KL/agree; pruned '@path' schedules: sequential selected-depth path (evals = len(path))
  mech    (V1) at an actual applied correction d (on-policy, method's own trajectory): T(s d) for s in +-{.01,.03,.1,.3,
          1,2}, odd/even parts, FD-JVP linearization error, signed alpha / gamma_u coefficients, sphere invariance,
          radial (g-metric) share, superposition along u-parallel/perp parts, random / u-direction gains, projection
          energies of T onto observable bases (d, d+u, d+r, d+x, d+u+r+x+prev, rank-matched random)
  hook    (V1-C) per recurrent-block module: ||out(x+d) - out(x)||, cosines with d, q_u, final T
Vectors (offline labels, outside Git): on-policy pairs per (method, window, round, lane): x, y, r, d, T, prev, h_j, h_j+1.

python scripts/corrop_v3_window.py --model huginn --data old --split fit --n_problems 2 --npos 1 --windows 0:8 --K 3 \
   --methods jac,ret_s0.5 --exp v0 --tag smoke
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import re
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import load, build_prompt, stable_int  # noqa: E402
from loopfold.c1f import UidStore, config_hash  # noqa: E402
from loopfold.corrop import nrm, solve_window  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402

PROTOCOL = "corrop-v3"
ROOT = os.path.join(os.path.dirname(__file__), "..")
C1F = json.load(open(f"{ROOT}/configs/c1f_plan.json"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", default="old", choices=["old", "fresh"])
ap.add_argument("--split", required=True, choices=["fit", "cal", "test", "policy"])
ap.add_argument("--n_problems", type=int, required=True)
ap.add_argument("--npos", type=int, required=True)
ap.add_argument("--skip_problems", type=int, default=0)
ap.add_argument("--windows", default="")
ap.add_argument("--K", type=int, default=0)
ap.add_argument("--methods", default="jac")
ap.add_argument("--profile", default="")
ap.add_argument("--sched", default="", help="'name=W:K:S/...[+];name2=@i,j,k;...'; name ending in '!cold' = no warm start")
ap.add_argument("--sched_methods", default="", help="methods for schedules (default --methods)")
ap.add_argument("--pairs", default="", help="methods whose on-policy correction pairs are saved")
ap.add_argument("--pairs_windows", default="")
ap.add_argument("--pairs_frac", type=float, default=1.0)
ap.add_argument("--mech", default="", help="methods whose applied corrections are probed (V1)")
ap.add_argument("--mech_windows", default="")
ap.add_argument("--mech_rounds", default="1,2,4")
ap.add_argument("--mech_lanes", type=int, default=4, help="lanes per (window,round) probed (spread over depth)")
ap.add_argument("--mech_frac", type=float, default=1.0)
ap.add_argument("--hook_frac", type=float, default=0.0)
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--chunk", type=int, default=512)
ap.add_argument("--prefix_tol", type=float, default=1e-4)
ap.add_argument("--exp", default="v1")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--tag", default="smoke")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D = spec.d_ref
SPLIT = json.load(open(f"{ROOT}/configs/c1f/split_{args.model}.json" if args.data == "old" else
                       f"{ROOT}/configs/corrop_v3_splits/split_{args.model}.json"))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def parse_w(s):
    out = []
    for tok in s.split(","):
        if tok:
            a, w = map(int, tok.split(":"))
            assert 0 <= a and a + w <= D and w >= 1, f"illegal window {tok} for D={D}"
            out.append((a, w))
    return out


SCHED = []
for part in args.sched.split(";"):
    if part.strip():
        nm, body = part.split("=", 1)
        SCHED.append((nm, V.parse_sched(body, D), not nm.endswith("!cold")))
        if "segs" in SCHED[-1][1]:
            V.expand_sched(SCHED[-1][1], D)
WINS = parse_w(args.windows)
PWINS = parse_w(args.pairs_windows) if args.pairs_windows else WINS
MWINS = parse_w(args.mech_windows) if args.mech_windows else WINS
K = args.K or (5 if D <= 4 else 8)
METHODS = [m for m in args.methods.split(",") if m]
SMETHODS = [m for m in (args.sched_methods or args.methods).split(",") if m]
PAIRS = [m for m in args.pairs.split(",") if m]
MECH = [m for m in args.mech.split(",") if m]
MROUNDS = [int(x) for x in args.mech_rounds.split(",") if x]
PROFILE, PROF_SHA = None, None
if args.profile:  # comma list merged in order (first definition of an op name wins)
    PROFILE = {"ops": {}}
    shas = []
    for pf in args.profile.split(","):
        P_ = torch.load(pf, map_location="cpu")
        for k_, v_ in P_.get("ops", {}).items():
            PROFILE["ops"].setdefault(k_, v_)
        shas.append(hashlib.sha256(open(pf, "rb").read()).hexdigest()[:16])
    PROF_SHA = ",".join(shas)
for m in METHODS + SMETHODS:
    V.make_method(m, PROFILE)  # fail fast

uids = SPLIT["roles"][args.split]
by_ds = {}
for u in sorted(uids, key=lambda u: stable_int(f"{C1F['seeds']['selection']}|order|{u}")):
    by_ds.setdefault(SPLIT["meta"][u]["ds"], []).append(u)
order = []
while any(by_ds.values()):
    for d in sorted(by_ds):
        if by_ds.get(d):
            order.append(by_ds[d].pop(0))
order = order[args.skip_problems:args.n_problems]
k_sh, n_sh = map(int, args.shard.split("/"))
mine = [u for u in order if stable_int(u) % n_sh == k_sh]


def pick_positions(u):
    p = SPLIT["positions"][u]
    pos, reg = p["pos"], p["region"]
    ans = [t for t, r in zip(pos, reg) if r == "answer"]
    rest = sorted([t for t, r in zip(pos, reg) if r != "answer"], key=lambda t: stable_int(f"{u}|{t}|posorder"))
    sel = (ans[-1:] + rest)[:args.npos] if args.npos < len(pos) else pos
    return sorted(sel)


cfg = {k: v for k, v in vars(args).items() if k not in ("shard", "dry_run")}
cfg.update({"protocol": PROTOCOL, "revision": spec.revision, "profile_sha": PROF_SHA, "runner_version": 1,
            "split_sha": hashlib.sha256(json.dumps(SPLIT["roles"], sort_keys=True).encode()).hexdigest()[:16]})
CH = config_hash(cfg)
store = UidStore(f"{RAW}/corrop/v3/{args.data}_{args.split}/{args.model}/{args.exp}_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u)]
print(json.dumps({"model": args.model, "data": args.data, "split": args.split, "config_hash": CH, "store": store.root,
                  "problems_total": len(order), "this_shard": len(mine), "todo": len(todo), "npos": args.npos,
                  "windows": WINS, "K": K, "methods": len(METHODS), "sched": [s[0] for s in SCHED]}), flush=True)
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
if spec.family == "ouro":
    NORM_G = model.model.norm.weight
    BLOCK = {f"layers.{l}": model.model.layers[l] for l in range(model.config.num_hidden_layers)}
    BLOCK["final_norm"] = model.model.norm
elif spec.family == "huginn":
    NORM_G = model.transformer.core_block[-1].norm_4.weight
    BLOCK = {"adapter": model.transformer.adapter}
    BLOCK.update({f"core.{l}": b for l, b in enumerate(model.transformer.core_block)})
else:
    NORM_G = None  # Dory recurrent output is not normalized
    BLOCK = {f"layers.{l}": model.model.layers[l] for l in range(model.config.n_input_layers,
                                                                    model.config.n_input_layers + model.config.n_recurrent_layers)}
V.set_norm(None if NORM_G is None else NORM_G.float())
items = {}
for d in {SPLIT["meta"][u]["ds"] for u in todo}:
    for it in load(d):
        items[it["uid"]] = it
refs = {}
for u in todo:
    pi = SPLIT["positions"][u]
    tag = pi["ref_tag"]
    sp = pi.get("ref_split") or ("discovery" if args.split in ("fit", "cal") else "heldout")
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
T_eng = maxlen + 8
if getattr(model, "freqs_cis", None) is not None:
    T_eng = max(maxlen, min(T_eng, model.freqs_cis.shape[1]))
eng = Engine(spec, model, B=1, T=T_eng, D=D)
CALLS = {"n": 0, "rows": 0}


@torch.no_grad()
def Fm(i, X, t, e_t):
    CALLS["n"] += 1
    CALLS["rows"] += X.shape[0]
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
def out_metrics(logits, ref_lp, ref_top1):
    lp = torch.log_softmax(logits, -1)
    kl = (ref_lp.exp()[None] * (ref_lp[None] - lp)).sum(-1)
    other = lp.clone()
    other[:, ref_top1] = -float("inf")
    top2 = lp.topk(2, dim=-1).values
    return {"kl": kl.tolist(), "agree": (lp.argmax(-1) == ref_top1).tolist(),
            "margin": (lp[:, ref_top1] - other.max(-1).values).tolist(),  # oracle (uses the reference top-1)
            "self_margin": (top2[:, 0] - top2[:, 1]).tolist(),  # observable: own top-1 minus top-2 log-prob
            "self_ent": (-(lp.exp() * lp).sum(-1)).tolist()}  # observable: own predictive entropy


@torch.no_grad()
def tail(X, b, t, e_t):
    Z = X.clone()
    for i in range(b, D):
        Z = Fm(i, Z, t, e_t)
    return Z


def rel(a, b):
    return nrm(a - b) / nrm(b).clamp_min(1e-30)


def cos(p, q):
    return float(p @ q / (nrm(p) * nrm(q) + 1e-30))


def gs_energy(T, vecs):
    """||P_span(vecs) T||^2 / ||T||^2 (Gram-Schmidt, drops dependent vectors)"""
    Q = []
    for v in vecs:
        if v is None:
            continue
        w = v.clone()
        for q in Q:
            w = w - (w @ q) * q
        n = float(nrm(w))
        if n > 1e-6 * (float(nrm(v)) + 1e-30):
            Q.append(w / n)
    if not Q:
        return 0.0
    Qm = torch.stack(Q)
    return float(((Qm @ T) ** 2).sum()) / (float(T @ T) + 1e-30)


SCALES = [0.01, 0.03, 0.1, 0.3, 1.0, 2.0]


@torch.no_grad()
def mech_probe(F, i, x, y, r, d, prev, seed, hooks=False):
    """V1-A/B/C probe at center x (lane input), applied correction d. y = F(x) recomputed in the same batch."""
    nd, nx = float(nrm(d)), float(nrm(x))
    if nd == 0.0:
        return None, None
    u = y - x
    g = torch.Generator(device="cpu").manual_seed(seed)
    xi = torch.randn(x.shape[0], generator=g).to(x)
    xi = xi / nrm(xi)
    uh = u / (nrm(u) + 1e-30)
    d_par = (d @ uh) * uh
    d_perp = d - d_par
    e1 = 1e-3 * nx
    dh = d / nd
    rows = [x] + [x + s * d for s in SCALES] + [x - s * d for s in SCALES] + [
        x + nd * xi, x + nd * uh, x - nd * uh, x + d_par, x + d_perp, x + e1 * dh, x - e1 * dh]
    Z = F(i, torch.stack(rows))
    y0 = Z[0]
    Tp = {s: Z[1 + q] - y0 for q, s in enumerate(SCALES)}
    Tm = {s: Z[1 + len(SCALES) + q] - y0 for q, s in enumerate(SCALES)}
    o = 1 + 2 * len(SCALES)
    T_rand, T_up, T_um, T_par, T_perp = (Z[o + q] - y0 for q in range(5))
    Jd = nd * (Z[o + 5] - Z[o + 6]) / (2 * e1)
    T1 = Tp[1.0]
    nT = float(nrm(T1)) + 1e-30
    w = u - (u @ dh) * dh
    qu = w / (nrm(w) + 1e-30)
    gm = V._gain(y0)
    ny2 = float(((y0 / gm) ** 2).sum())
    out = {"depth": i, "m": nd / nx, "r_rel": float(nrm(r)) / nx, "cos_d_u": cos(d, u), "cos_d_x": cos(d, x),
           "cos_d_r": cos(d, r), "T_over_d": nT / nd, "Jd_over_d": float(nrm(Jd)) / nd, "cos_T_d": cos(T1, d),
           "lin_err": float(nrm(T1 - Jd)) / nT, "y_rms_g": float(V.rms_g(y0)),
           "sphere_dev": float((V.rms_g(Z[:o]) / V.rms_g(y0) - 1).abs().max()) if V.NORM["on"] else None,
           "superpos_err": float(nrm(T1 - T_par - T_perp)) / nT, "gain_rand": float(nrm(T_rand)) / nd,
           "gain_u": float(nrm(T_up)) / nd, "u_odd_even": float(nrm(T_up + T_um)) / (float(nrm(T_up - T_um)) + 1e-30),
           "scale": {}}
    for s in SCALES:
        tp, tm = Tp[s], Tm[s]
        odd, even = (tp - tm) / 2, (tp + tm) / 2
        ntp = float(nrm(tp)) + 1e-30
        rad = (float(((y0 / gm) * (tp / gm)).sum()) / max(ny2, 1e-30)) * y0  # g-metric radial component of T(sd)
        out["scale"][str(s)] = {
            "gain": ntp / (s * nd), "even_over_odd": float(nrm(even)) / (float(nrm(odd)) + 1e-30),
            "sym_defect": float(nrm(tp + tm)) / (ntp + float(nrm(tm)) + 1e-30),
            "lin_err": float(nrm(tp - s * Jd)) / ntp, "alpha": float(tp @ d) / (s * nd * nd),
            "alpha_neg": float(tm @ d) / (-s * nd * nd), "gamma_u": float(tp @ qu) / (s * nd),
            "gamma_u_neg": float(tm @ qu) / (s * nd), "rad_share": float(nrm(rad)) / ntp,
            "gamma_u_rad": float(rad @ qu) / (s * nd), "gamma_u_tan": float((tp - rad) @ qu) / (s * nd),
            "gamma_u_odd": float(odd @ qu) / (s * nd), "gamma_u_even": float(even @ qu) / (s * nd)}
    pv = prev
    out["proj"] = {"d": gs_energy(T1, [d]), "d+u": gs_energy(T1, [d, u]), "d+r": gs_energy(T1, [d, r]),
                   "d+x": gs_energy(T1, [d, x]), "d+p": gs_energy(T1, [d, pv]),
                   "d+u+r+x+p": gs_energy(T1, [d, u, r, x, pv]), "d+rand": gs_energy(T1, [d, xi]),
                   "d+rand4": gs_energy(T1, [d] + [torch.randn(x.shape[0], generator=g).to(x) for _ in range(4)]),
                   "d+u+radial_g": gs_energy(T1, [d, u, y0 / gm ** 2])}
    hk = None
    if hooks:
        cap, hs = {}, []

        def mk(name):
            def f(mod, inp, outp):
                o_ = outp[0] if isinstance(outp, tuple) else outp
                if torch.is_tensor(o_):
                    cap[name] = o_.detach().float().reshape(-1, o_.shape[-1])
            return f
        for bn, blk in BLOCK.items():
            for sn, sm in blk.named_modules():
                nm_ = f"{bn}.{sn}" if sn else bn
                if sn == "" or re.search(r"(norm\w*|mlp|self_attn|attn|proj|Wqkv|adapter)$", sn):
                    hs.append(sm.register_forward_hook(mk(nm_)))
        try:
            Z2 = F(i, torch.stack([x, x + d]))
        finally:
            for hh in hs:
                hh.remove()
        T2 = Z2[1] - Z2[0]
        hk = []
        for nm_, o_ in cap.items():
            if o_.shape[0] < 2:
                continue
            dl = o_[1] - o_[0]
            e = {"module": nm_, "dim": int(o_.shape[-1]), "diff": float(nrm(dl)), "out": float(nrm(o_[0])),
                 "rel": float(nrm(dl)) / (float(nrm(o_[0])) + 1e-30)}
            if o_.shape[-1] == x.shape[0]:
                e.update({"cos_d": cos(dl, d), "cos_qu": cos(dl, qu), "cos_T": cos(dl, T2), "cos_u": cos(dl, u),
                          "cos_out": cos(dl, o_[0])})
            hk.append(e)
    return out, hk


# ------------------------------------------------------------------------------------------------ main loop
t_all = time.time()
for n_done, (u, r, p_ids, g_ids) in enumerate(prepared):
    t0 = time.time()
    c0 = dict(CALLS)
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
    rng = random.Random(stable_int(f"{u}|corrop3|sub"))
    for jp, t in enumerate(pos):
        Hs = ST[:, jp]
        e_t = None if E is None else E[jp]
        F = lambda i, X: Fm(i, X, t, e_t)  # noqa: E731
        do_pairs = rng.random() < args.pairs_frac
        do_mech = rng.random() < args.mech_frac
        do_hook = rng.random() < args.hook_frac
        with torch.no_grad():
            LG = readout_logits(Hs, t)
        ref_lp = torch.log_softmax(LG[D], -1)
        ref_top1 = int(ref_lp.argmax())
        reg = pinfo["region"][pinfo["pos"].index(t)]
        base = {"uid": u, "ds": SPLIT["meta"][u]["ds"], "stratum": SPLIT["meta"][u]["stratum"],
                "group": SPLIT["group"][u], "split": args.split, "data": args.data, "model": args.model, "pos": t,
                "region": reg, "ctx": t + 1, "dtype": args.dtype, "ref_entropy": float(-(ref_lp.exp() * ref_lp).sum()),
                "ref_margin0": float(ref_lp.topk(2).values[0] - ref_lp.topk(2).values[1])}
        ee = out_metrics(LG, ref_lp, ref_top1)
        rows.append(dict(base, exp="pos", early_exit_kl=ee["kl"], early_exit_agree=ee["agree"],
                         h_norm=nrm(Hs).tolist(), h_rms_g=V.rms_g(Hs).tolist() if V.NORM["on"] else None,
                         upd_rel=(nrm(Hs[1:] - Hs[:-1]) / nrm(Hs[:-1])).tolist()))
        # ---------------------------------------------------------------- schedules
        if SCHED:
            finals, meta = [], []
            for nm, sp, warm in SCHED:
                if "path" in sp:
                    with torch.no_grad():
                        xf = V.run_path(F, Hs[0], sp["path"])
                    finals.append(xf)
                    meta.append((nm, "path", {"rounds": len(sp["path"]), "evals": len(sp["path"]), "seg": [],
                                              "commits": [], "extra": 0}, None))
                    continue
                with torch.no_grad():
                    st = V.run_schedule(F, Hs[0], D, sp, SMETHODS, lambda n: V.make_method(n, PROFILE), warm=warm)
                for n in SMETHODS:
                    finals.append(st[n]["final"])
                    meta.append((nm, n, st[n], sp))
            XD = torch.stack(finals)
            with torch.no_grad():
                om = out_metrics(readout_logits(XD, t), ref_lp, ref_top1)
            for q, (nm, n, st, sp) in enumerate(meta):
                ce = [float(rel(x_, Hs[i_])) for i_, x_ in st["commits"]]
                rows.append(dict(base, exp="stride", schedule=nm, method=n, segs=[list(s) for s in st["seg"]],
                                 rounds=st["rounds"], evals=st["evals"], extra=st["extra"],
                                 seg_k=[s[2] for s in st["seg"]], seg_err=ce, kl=om["kl"][q], agree=om["agree"][q],
                                 margin=om["margin"][q], self_margin=om["self_margin"][q], self_ent=om["self_ent"][q],
                                 eD=float(rel(XD[q], Hs[D])), kl64=None))
        # ---------------------------------------------------------------- windows (+ pairs, mech)
        for (a, W) in WINS:
            Hw = Hs[a:a + W + 1]
            meths = [V.make_method(m, PROFILE) for m in METHODS]
            res, ys = {}, {}

            def rec(name, k, X, Y, Xn):
                res.setdefault(name, []).append(rel(Y, X[1:]).tolist())
                ys[(name, k)] = Y

            with torch.no_grad():
                traj = solve_window(F, Hs[a], W, meths, K, a=a, record=rec)
            names = [m.name for m in meths]
            ends = torch.stack([traj[n][k][W] for n in names for k in range(K + 1)])
            with torch.no_grad():
                XD = tail(ends, a + W, t, e_t) if a + W < D else ends
                om = out_metrics(readout_logits(XD, t), ref_lp, ref_top1)
            eD = rel(XD, Hs[D][None])
            wid = f"a{a}w{W}"
            for q, m in enumerate(meths):
                n = m.name
                sl = slice(q * (K + 1), (q + 1) * (K + 1))
                E_ = torch.stack([rel(traj[n][k], Hw) for k in range(K + 1)])
                exact = (E_ <= args.prefix_tol)
                prefix = [int(torch.cumprod(exact[k].int(), 0).sum()) - 1 for k in range(K + 1)]
                rows.append(dict(base, exp="win", a=a, W=W, method=n, kind=getattr(m, "kind", "parallel"),
                                 online=bool(getattr(getattr(m, "op", None), "online", False)),
                                 errors=m.errors, extra_calls=getattr(m, "extra_calls", 0),
                                 op_calls=getattr(m, "op_calls", None), end_err=E_[:, W].tolist(),
                                 max_err=E_.max(1).values.tolist(), err=E_.tolist(), prefix=prefix,
                                 eD=eD[sl].tolist(), kl=om["kl"][sl], agree=om["agree"][sl], margin=om["margin"][sl],
                                 kl64=None, res_max=[max(x) for x in res.get(n, [])],
                                 res_end=[x[-1] for x in res.get(n, [])], res=res.get(n, [])))
                if do_pairs and n in PAIRS and (a, W) in PWINS:
                    for k in range(1, K):  # pair at round k: x=X^{k-1}, d = X^k - X^{k-1}, T = Y^{k+1} - Y^k
                        X0_, X1_ = traj[n][k - 1], traj[n][k]
                        Yk, Yk1 = ys[(n, k)], ys[(n, k + 1)]
                        prev = (ys[(n, k - 1)] - traj[n][k - 2][:-1]) if k >= 2 else None
                        key = f"p/{t}/{wid}/{n}/{k}"
                        vecs[key + "/x"] = X0_[:W].half().cpu()
                        vecs[key + "/y"] = Yk.half().cpu()
                        vecs[key + "/r"] = (Yk - X0_[1:]).half().cpu()
                        vecs[key + "/d"] = (X1_[:W] - X0_[:W]).float().cpu()
                        vecs[key + "/T"] = (Yk1 - Yk).float().cpu()
                        if prev is not None:
                            vecs[key + "/p"] = prev.half().cpu()
                    vecs[f"p/{t}/{wid}/h"] = Hw.half().cpu()
                if do_mech and n in MECH and (a, W) in MWINS:
                    lanes = sorted({max(1, min(W - 1, round(z))) for z in
                                    [1 + (W - 2) * f / max(1, args.mech_lanes - 1) for f in range(args.mech_lanes)]}) \
                        if W >= 2 else []
                    for k in MROUNDS:
                        if k + 1 > K:
                            continue
                        X0_, X1_ = traj[n][k - 1], traj[n][k]
                        Yk = ys[(n, k)]
                        prev = (ys[(n, k - 1)] - traj[n][k - 2][:-1]) if k >= 2 else None
                        for j in lanes:
                            dj = X1_[j] - X0_[j]
                            mo, hk = mech_probe(F, a + j, X0_[j], Yk[j], (Yk - X0_[1:])[j], dj,
                                                None if prev is None else prev[j],
                                                stable_int(f"{u}|{t}|{wid}|{n}|{k}|{j}"), hooks=do_hook and j == lanes[0])
                            if mo:
                                rows.append(dict(base, exp="mech", a=a, W=W, method=n, k=k, lane=j, **mo))
                            if hk:
                                rows.append(dict(base, exp="hook", a=a, W=W, method=n, k=k, lane=j, depth=a + j,
                                                 modules=hk))
    pc = {"calls": CALLS["n"] - c0["n"], "rows": CALLS["rows"] - c0["rows"]}
    m = store.write(u, rows, expected_rows=len(rows), vectors=vecs or None,
                    extra={"positions": pos, "sec": round(time.time() - t0, 2), **pc,
                           "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                           "P": len(p_ids), "G": len(g_ids)})
    rp, vp, _ = store.paths(u)
    print(f"  {n_done + 1}/{len(prepared)} {u} pos={pos} rows={len(rows)} {m['sec']}s calls={pc['calls']} "
          f"vec_MB={(os.path.getsize(vp) / 1e6 if vecs else 0):.1f} peak={m['peak_alloc_gb']}GB "
          f"total={time.time() - t_all:.0f}s", flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
