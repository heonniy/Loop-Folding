"""corrop-v2 window runner: parallel-correction rollouts of many methods on actual model windows, with exact
teacher-forced prefix KV (frozen native reference generation), plus offline labels and diagnostics.

For each problem/position and window (a, W) [exact anchor x_a = h_a; constant initial predictor by default]:
  * all methods iterate together (one batched F_{a+j} call per depth per round, rows = methods);
  * per method/round: hidden relative error per depth vs the original full-depth trajectory, prefix-exact count,
    observable residual norms, end-of-window error, final readout KL/top1 vs the native depth-D output
    (exact tail from a+W to D when a+W < D; the tail is an evaluation label, never charged to the method);
  * trace (subset of methods/rounds/positions): x (fp16), c = h - x (true local correction, OFFLINE LABEL, fp16),
    T = h_{+1} - F(x) (true T(x,c), OFFLINE LABEL, fp16) for fitting operators (secants d, T_d derive from rounds);
  * nonlinearity diagnostic (subset): T(x, s c) for s in {0.25, 0.5, 2, -1}, FD JVP J(x)c (two steps) and J(h)c,
    matched-norm random direction, at Jacobi rounds 0 and 1.
Methods never see h (truth); see src/loopfold/corrop.py. Oracle/diagnostic methods are flagged in the rows.

python scripts/corrop_window.py --model ouro14t --split fit --tier smoke --shard 0/1 --tag smoke --dry-run
"""
import argparse
import glob
import hashlib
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
from loopfold.c1f import UidStore, config_hash  # noqa: E402
from loopfold.corrop import make_method, solve_window, nrm  # noqa: E402

PROTOCOL = "corrop-v2"
ROOT = os.path.join(os.path.dirname(__file__), "..")
PLAN = json.load(open(f"{ROOT}/configs/corrop_search.json"))
C1F = json.load(open(f"{ROOT}/configs/c1f_plan.json"))
BASE_METHODS = ("jac,pic,s0.25,s0.5,s0.75,s1.25,s-0.5,pic_b0.5,jac_b0.8,aa2,aa3,taa2,taa3,"
                "bro_msec_0_m4,bro_msec_I_m4,bro_good_I_m4,subsec_I_m4")
DEFAULT_WINDOWS = {4: "0:4,1:3,2:2,0:2", 32: "0:8,16:8,24:8,28:4,0:16,16:16,0:32"}
DEFAULT_TRACE_WINDOWS = {4: "0:4,1:3,2:2,0:2", 32: "0:8,24:8,16:16,0:32"}
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--split", required=True, choices=["fit", "cal", "test", "policy"])
ap.add_argument("--tier", default="smoke", choices=["smoke", "breadth", "halving", "full", "test", "policy"])
ap.add_argument("--n_problems", type=int, default=0)
ap.add_argument("--npos", type=int, default=0)
ap.add_argument("--skip_problems", type=int, default=0, help="skip the first n problems of the fixed order "
                "(nested tiers: run only the increment)")
ap.add_argument("--uids", default="", help="optional file with a uid list (LODO subsets); keeps the fixed order")
ap.add_argument("--windows", default="", help="a:W,... (default per depth)")
ap.add_argument("--K", type=int, default=0, help="rounds (default 5 for D4, 8 for D32)")
ap.add_argument("--methods", default=BASE_METHODS)
ap.add_argument("--profile", default="", help="torch .pt profile with fitted operators (prof=/lag= methods)")
ap.add_argument("--init", default="const", choices=["const", "linear"])
ap.add_argument("--trace", default="jac,pic,s0.5,aa2,bro_msec_I_m4", help="methods whose iterates are saved")
ap.add_argument("--trace_windows", default="")
ap.add_argument("--trace_K", type=int, default=3, help="save iterates X^0..X^trace_K-1 (with their Y)")
ap.add_argument("--vec_frac", type=float, default=1.0, help="fraction of positions with trace vectors")
ap.add_argument("--diag", default="nonlin", help="comma: nonlin")
ap.add_argument("--diag_frac", type=float, default=1.0)
ap.add_argument("--diag_windows", default="")
ap.add_argument("--fp64_frac", type=float, default=0.1)
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--chunk", type=int, default=512)
ap.add_argument("--prefix_tol", type=float, default=1e-4, help="relative error counted as exact (fp32 floor: zero control ~1e-6..7e-6, pic accumulates; 1e-5 flagged false violations in C0)")
ap.add_argument("--stride", default="", help="sliding-commit schedules 'name=W:K/W:K/...;name2=...' (K may be "
                "'tTOL:KMAX' for residual-tolerance adaptive rounds). Replaces --windows when set.")
ap.add_argument("--check", action="store_true", help="C0 checks: group-vs-serial, zero control, finite prefix")
ap.add_argument("--exp", default="c1", help="experiment name (store directory)")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--tag", default="smoke")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

PREFIX_TOL = args.prefix_tol
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D = spec.d_ref
SPLIT = json.load(open(f"{ROOT}/configs/c1f/split_{args.model}.json"))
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


def parse_stride(s):
    out = []
    for sch in s.split(";"):
        if not sch.strip():
            continue
        nm, body = sch.split("=")
        segs = []
        for tok in body.split("/"):
            w, k = tok.split(":", 1)
            if k.startswith("t"):
                tol, km = k[1:].split(":")
                segs.append((int(w), int(km), float(tol)))
            else:
                segs.append((int(w), int(k), None))
        assert sum(w for w, _, _ in segs) == D, f"schedule {nm} must cover depth {D}"
        out.append((nm, segs))
    return out


STRIDE = parse_stride(args.stride)
WINS = [] if STRIDE else parse_w(args.windows or DEFAULT_WINDOWS[D])
TWINS = parse_w(args.trace_windows or DEFAULT_TRACE_WINDOWS[D])
DWINS = parse_w(args.diag_windows or args.trace_windows or DEFAULT_TRACE_WINDOWS[D])
K = args.K or (5 if D <= 4 else 8)
METHODS = [m for m in args.methods.split(",") if m]
TRACE = [m for m in args.trace.split(",") if m in METHODS]
DIAG = [d for d in args.diag.split(",") if d]
tier = PLAN["tiers"][args.tier]
n_prob = args.n_problems or tier.get(args.split) or tier.get("problems")
npos = args.npos or tier["pos"]
PROFILE = torch.load(args.profile, map_location="cpu") if args.profile else None
PROF_SHA = hashlib.sha256(open(args.profile, "rb").read()).hexdigest()[:16] if args.profile else None
make_method(METHODS[0], PROFILE)  # fail fast on bad names

# ------------------------------------------------------------------------------------------------ work list
uids = SPLIT["roles"][args.split]
if args.uids:
    keep = {l.strip() for l in open(args.uids) if l.strip()}
    uids = [u for u in uids if u in keep]
by_ds = {}
for u in sorted(uids, key=lambda u: stable_int(f"{C1F['seeds']['selection']}|order|{u}")):
    by_ds.setdefault(SPLIT["meta"][u]["ds"], []).append(u)
order = []
while any(by_ds.values()):
    for d in C1F["datasets"]:
        if by_ds.get(d):
            order.append(by_ds[d].pop(0))
order = order[args.skip_problems:n_prob]
k_sh, n_sh = map(int, args.shard.split("/"))
mine = [u for u in order if stable_int(u) % n_sh == k_sh]


def pick_positions(u):
    p = SPLIT["positions"][u]
    pos, reg = p["pos"], p["region"]
    ans = [t for t, r in zip(pos, reg) if r == "answer"]
    rest = sorted([t for t, r in zip(pos, reg) if r != "answer"], key=lambda t: stable_int(f"{u}|{t}|posorder"))
    sel = (ans[-1:] + rest)[:npos] if npos < len(pos) else pos
    return sorted(sel)


cfg = {"protocol": PROTOCOL, "model": args.model, "revision": spec.revision, "split": args.split, "tier": args.tier,
       "n_problems": n_prob, "skip": args.skip_problems, "npos": npos, "windows": WINS, "K": K, "methods": METHODS,
       "profile_sha": PROF_SHA, "init": args.init, "trace": TRACE, "trace_windows": TWINS, "trace_K": args.trace_K,
       "vec_frac": args.vec_frac, "diag": DIAG, "diag_frac": args.diag_frac, "diag_windows": DWINS,
       "stride": args.stride, "fp64_frac": args.fp64_frac, "prefix_tol": args.prefix_tol, "dtype": args.dtype, "check": args.check, "runner_version": 1,
       "uids_file_sha": hashlib.sha256(open(args.uids, "rb").read()).hexdigest()[:16] if args.uids else None,
       "split_sha": hashlib.sha256(json.dumps(SPLIT["roles"], sort_keys=True).encode()).hexdigest()[:16]}
CH = config_hash(cfg)
store = UidStore(f"{RAW}/corrop/v2/{args.split}/{args.model}/{args.exp}_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u)]
print(json.dumps({"model": args.model, "split": args.split, "tier": args.tier, "config_hash": CH, "store": store.root,
                  "problems_total": len(order), "this_shard": len(mine), "todo": len(todo), "npos": npos,
                  "windows": WINS, "K": K, "n_methods": len(METHODS)}), flush=True)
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
T_eng = maxlen + 8  # slack, clipped to a native positional-table limit (Huginn 4096); maxlen itself must fit
if getattr(model, "freqs_cis", None) is not None:
    T_eng = max(maxlen, min(T_eng, model.freqs_cis.shape[1]))
eng = Engine(spec, model, B=1, T=T_eng, D=D)
dev = eng.dev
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
def out_metrics(logits, ref_lp, ref_top1, fp64=False, ref_logits=None):
    lp = torch.log_softmax(logits, -1)
    kl = (ref_lp.exp()[None] * (ref_lp[None] - lp)).sum(-1)
    o = {"kl": kl.tolist(), "agree": (lp.argmax(-1) == ref_top1).tolist()}
    other = lp.clone()
    other[:, ref_top1] = -float("inf")
    o["ref_top1_margin"] = (lp[:, ref_top1] - other.max(-1).values).tolist()
    if fp64:
        rl = torch.log_softmax(ref_logits.double(), -1)
        o["kl64"] = (rl.exp()[None] * (rl[None] - torch.log_softmax(logits.double(), -1))).sum(-1).tolist()
    return o


@torch.no_grad()
def tail(X, b, t, e_t):
    Z = X.clone()
    for i in range(b, D):
        Z = Fm(i, Z, t, e_t)
    return Z


def rel(a, b):
    return (nrm(a - b) / nrm(b).clamp_min(1e-30))


@torch.no_grad()
def nonlin_diag(F, a, X, Y, Hw, j, seed):
    """X current iterate [W+1,H], Y=F(X) [W,H], Hw true window states [W+1,H]; depth j (1..W-1) with c_j != 0.
    returns scalar diagnostics of T(x,c) (one batched call)"""
    x, h = X[j], Hw[j]
    c = h - x
    nc = float(nrm(c))
    if nc == 0.0:
        return None
    T = Hw[j + 1] - Y[j]  # true T(x,c) = F(h) - F(x)
    g = torch.Generator(device="cpu").manual_seed(seed)
    u = torch.randn(x.shape[0], generator=g).to(x)
    u = u / nrm(u)
    e1, e2 = 1e-3 * float(nrm(x)), 1e-2 * float(nrm(x))
    v = c / nc
    rows = [x + 0.25 * c, x + 0.5 * c, x + 2.0 * c, x - c, x + e1 * v, x - e1 * v, x + e2 * v, x - e2 * v,
            h + e1 * v, h - e1 * v, x + nc * u]
    Z = F(a + j, torch.stack(rows))
    y = Y[j]
    Ts = {s: Z[q] - y for q, s in enumerate([0.25, 0.5, 2.0, -1.0])}
    Jx1 = nc * (Z[4] - Z[5]) / (2 * e1)
    Jx2 = nc * (Z[6] - Z[7]) / (2 * e2)
    Jh = nc * (Z[8] - Z[9]) / (2 * e1)
    Tr = Z[10] - y
    nT = float(nrm(T)) + 1e-30

    def cos(p, q):
        return float(p @ q / (nrm(p) * nrm(q) + 1e-30))

    return {"j": j, "c_rel": nc / float(nrm(x)), "T_over_c": nT / nc, "cos_T_c": cos(T, c),
            "alpha_T_c": float(T @ c) / nc ** 2, "perp_T_c": float(nrm(T - (T @ c) / nc ** 2 * c)) / nT,
            "lin_err_x": float(nrm(T - Jx1)) / nT, "lin_err_h": float(nrm(T - Jh)) / nT,
            "lin_err_mid": float(nrm(T - 0.5 * (Jx1 + Jh))) / nT, "fd_eps_disc": float(nrm(Jx1 - Jx2)) / (
                float(nrm(Jx1)) + 1e-30), "Jx_over_c": float(nrm(Jx1)) / nc, "cos_Jx_T": cos(Jx1, T),
            "state_dep": float(nrm(Jx1 - Jh)) / (float(nrm(Jh)) + 1e-30),
            "scale": {str(s): {"gain_ratio": float(nrm(Ts[s])) / (abs(s) * nT), "cos": cos(Ts[s], T if s > 0 else -T),
                               "lin_err": float(nrm(Ts[s] - s * T)) / (abs(s) * nT)} for s in Ts},
            "rand_gain": float(nrm(Tr)) / nc, "rand_vs_actual_gain": float(nrm(Tr)) / nT,
            "cos_T_step": cos(T, y - x), "cos_c_step": cos(c, y - x)}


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
    rng = random.Random(stable_int(f"{u}|corrop|sub"))
    for jp, t in enumerate(pos):
        Hs = ST[:, jp]
        e_t = None if E is None else E[jp]
        F = lambda i, X: Fm(i, X, t, e_t)  # noqa: E731
        save_vec = rng.random() < args.vec_frac
        do_diag = rng.random() < args.diag_frac
        fp64 = rng.random() < args.fp64_frac
        with torch.no_grad():
            LG = readout_logits(Hs, t)
        ref_logits = LG[D]
        ref_lp = torch.log_softmax(ref_logits, -1)
        ref_top1 = int(ref_lp.argmax())
        reg = pinfo["region"][pinfo["pos"].index(t)]
        base = {"uid": u, "ds": SPLIT["meta"][u]["ds"], "stratum": SPLIT["meta"][u]["stratum"],
                "group": SPLIT["group"][u], "split": args.split, "model": args.model, "pos": t, "region": reg,
                "ctx": t + 1, "dtype": args.dtype, "ref_entropy": float(-(ref_lp.exp() * ref_lp).sum()),
                "ref_margin0": float(ref_lp.topk(2).values[0] - ref_lp.topk(2).values[1])}
        ee = out_metrics(LG, ref_lp, ref_top1)
        posrow = dict(base, exp="pos", early_exit_kl=ee["kl"], early_exit_agree=ee["agree"],
                      h_norm=nrm(Hs).tolist(), upd_rel=(nrm(Hs[1:] - Hs[:-1]) / nrm(Hs[:-1])).tolist())
        if args.check:
            with torch.no_grad():
                Zs = torch.stack([F(i, Hs[i:i + 1])[0] for i in range(D)])  # serial, 1 row
                Zg = torch.cat([F(i, torch.stack([Hs[i]] * 7 + [Hs[max(i - 1, 0)]]))[:1] for i in range(D)])
            posrow["zero_ctrl_rel"] = rel(Zs, Hs[1:]).tolist()
            posrow["group_vs_serial_rel"] = rel(Zg, Zs).tolist()
        if save_vec:
            vecs[f"{t}/H"] = Hs.cpu()
        rows.append(posrow)
        for nm, segs in STRIDE:
            meths_s = [make_method(m, PROFILE) for m in METHODS]
            names_s = [m.name for m in meths_s]
            anchor = {n: Hs[0] for n in names_s}
            rounds = {n: 0 for n in names_s}
            evals = {n: 0 for n in names_s}
            seg_err, seg_k = {n: [] for n in names_s}, {n: [] for n in names_s}
            a = 0
            for (W, Kmax, tol) in segs:
                res_s = {}

                def rec_s(name, k, X, Y, Xn):
                    res_s.setdefault(name, []).append(float(rel(Y, X[1:]).max()))
                seg_m = [make_method(m, PROFILE) for m in METHODS]
                with torch.no_grad():
                    traj = solve_window(F, anchor, W, seg_m, Kmax, a=a, record=rec_s)
                xcalls = {m.name: getattr(m, "extra_calls", 0) for m in seg_m}
                for n in names_s:
                    if tol is None:
                        kk = Kmax
                    else:  # residual of X^k is observed in round k+1; stop there and commit the free update X^{k+1}
                        kk = next((k + 1 for k, rv in enumerate(res_s[n]) if rv <= tol), Kmax)
                    xc = traj[n][kk][W]
                    rounds[n] += kk
                    evals[n] += kk * W + xcalls[n] * kk / max(Kmax, 1)  # extra (e.g. FD-Newton) calls pro rata
                    seg_k[n].append(kk)
                    seg_err[n].append(float(rel(xc, Hs[a + W])))
                    anchor[n] = xc
                a += W
            XD = torch.stack([anchor[n] for n in names_s])
            with torch.no_grad():
                om = out_metrics(readout_logits(XD, t), ref_lp, ref_top1, fp64, ref_logits)
            for q, n in enumerate(names_s):
                rows.append(dict(base, exp="stride", schedule=nm, segs=[list(sg) for sg in segs], method=n,
                                 rounds=rounds[n], evals=evals[n], seg_k=seg_k[n], seg_err=seg_err[n],
                                 kl=om["kl"][q], agree=om["agree"][q], margin=om["ref_top1_margin"][q],
                                 kl64=om["kl64"][q] if fp64 else None, eD=float(rel(XD[q], Hs[D]))))
        for (a, W) in WINS:
            Hw = Hs[a:a + W + 1]
            init = None
            if args.init == "linear" and a >= 1:
                step = Hs[a] - Hs[a - 1]
                init = torch.stack([Hs[a] + j * step for j in range(W + 1)])
            meths = [make_method(m, PROFILE) for m in METHODS]
            res, ys = {}, {}
            tr_on = save_vec and (a, W) in TWINS

            def rec(name, k, X, Y, Xn):
                res.setdefault(name, []).append(rel(Y, X[1:]).tolist())  # observable residual of X^{k-1}
                if name in TRACE or name == "jac":
                    ys[(name, k - 1)] = Y

            c_before = CALLS["n"]
            with torch.no_grad():
                traj = solve_window(F, Hs[a], W, meths, K, a=a, init=init, record=rec)
            win_calls = CALLS["n"] - c_before
            names = [m.name for m in meths]
            # end-of-window states for all methods x rounds -> exact tail -> readout
            ends = torch.stack([traj[n][k][W] for n in names for k in range(K + 1)])
            with torch.no_grad():
                XD = tail(ends, a + W, t, e_t) if a + W < D else ends
                om = out_metrics(readout_logits(XD, t), ref_lp, ref_top1, fp64, ref_logits)
            eD = rel(XD, Hs[D][None])
            wid = f"a{a}w{W}"
            for q, m in enumerate(meths):
                n = m.name
                sl = slice(q * (K + 1), (q + 1) * (K + 1))
                E_ = torch.stack([rel(traj[n][k], Hw) for k in range(K + 1)])  # [K+1, W+1]
                exact = (E_ <= PREFIX_TOL)
                prefix = [int(torch.cumprod(exact[k].int(), 0).sum()) - 1 for k in range(K + 1)]
                rows.append(dict(base, exp="win", a=a, W=W, method=n, kind=getattr(m, "kind", "parallel"),
                                 online=bool(getattr(getattr(m, "op", None), "online", False)),
                                 errors=m.errors, extra_calls=getattr(m, "extra_calls", 0),
                                 end_err=E_[:, W].tolist(), max_err=E_.max(1).values.tolist(),
                                 prefix=prefix, eD=eD[sl].tolist(), kl=om["kl"][sl], agree=om["agree"][sl],
                                 margin=om["ref_top1_margin"][sl], kl64=om["kl64"][sl] if fp64 else None,
                                 res_max=[max(x) for x in res.get(n, [])], res_end=[x[-1] for x in res.get(n, [])],
                                 window_calls=win_calls))
                vecs[f"m/{t}/{wid}/{n}/err"] = E_.cpu()
                if res.get(n):
                    vecs[f"m/{t}/{wid}/{n}/res"] = torch.tensor(res[n])
                if tr_on and n in TRACE:
                    for k in range(min(args.trace_K, K)):
                        X = traj[n][k]
                        Y = ys[(n, k)]
                        vecs[f"tr/{t}/{wid}/{n}/{k}/x"] = X.half().cpu()
                        vecs[f"tr/{t}/{wid}/{n}/{k}/c"] = (Hw - X).half().cpu()
                        vecs[f"tr/{t}/{wid}/{n}/{k}/T"] = (Hw[1:] - Y).half().cpu()
                        vecs[f"tr/{t}/{wid}/{n}/{k}/y"] = Y.half().cpu()
            if "nonlin" in DIAG and do_diag and (a, W) in DWINS:
                for k in (0, 1):
                    if ("jac", k) not in ys:
                        continue
                    X, Y = traj["jac"][k], ys[("jac", k)]
                    for j in range(1, W):
                        with torch.no_grad():
                            dg = nonlin_diag(F, a, X, Y, Hw, j, stable_int(f"{u}|{t}|{wid}|{k}|{j}"))
                        if dg:
                            rows.append(dict(base, exp="nonlin", a=a, W=W, k=k, depth=a + j, **dg))
            if args.check:
                wrows = {rw["method"]: rw for rw in rows if rw.get("exp") == "win" and rw["a"] == a and rw["W"] == W
                         and rw["pos"] == t}
                bad = {n: wrows[n]["prefix"] for n in ("jac", "pic") if n in wrows and
                       any(wrows[n]["prefix"][k] < min(k, W) for k in range(K + 1))}
                rows.append(dict(base, exp="check", a=a, W=W, prefix_violations=bad,
                                 errors={n: rw["errors"] for n, rw in wrows.items() if rw["errors"]}))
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
