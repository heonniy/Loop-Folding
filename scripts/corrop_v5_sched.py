"""corrop-v5 H1/H2 exact-prefix tournament + ON-POLICY pair collection (additive copy of corrop_v4_sched.py).

v5 additions:
  * --collect 1: for every (item, method) window, the ACTUAL applied correction of each lane/round is recorded as a
    compact pair (no raw vectors): x = X_k[j], d = X_{k+1}[j] - X_k[j] (applied by the method itself = on-policy),
    T = Y_{k+1}[j] - Y_k[j] (exact transfer, fixed prefix KV/e), A_eff = X_{k+1}[j+1] - Y_k[j] (= lam*A(d) actually used),
    u = Y_k[j] - X_k[j]; Gram of {d, W_h d, T, A_eff, u}, m = |d|/|x|, native lane error before/after, energy of d / T in
    the top-8 right singular subspace of W_h. Pairs feed analysis/corrop_v5_fit_whd.py (on-policy refit).
  * item rows also carry per-round committed-state error and operator matvec counts.
Original v4 docstring:

corrop-v4 A2/A3 exact-prefix schedule evaluator at sampled positions (v3 'stride' semantics, v4 bodies/methods).

For each problem the prompt + native generation is prefilled ONCE natively (exact prefix KV); at each sampled position t
every (item body, method) runs on candidate calls against the exact prefix [0,t) (no writes): KL / top-1 vs the native
full-depth readout, hidden error, rounds, evals, operator matvecs. Fast screening of operators / schedules before the
(much more expensive) own-committed-cache replay.

python scripts/corrop_v4_sched.py --model huginn --split_file configs/corrop_v3_splits/split_huginn.json --split policy \
  --n_problems 2 --npos 2 --items 'w8K2=8:2;E1=16:1/8:2/4:2/4:3' --methods jac,v4:whd --profile P.pt --exp a2 --tag smoke
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import load, build_prompt, stable_int  # noqa: E402
from loopfold.c1f import UidStore, config_hash  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402
from loopfold import corrop_v4 as V4  # noqa: E402
from loopfold import corrop_v5 as V5  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
C1F = json.load(open(f"{ROOT}/configs/c1f_plan.json"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--split_file", required=True)
ap.add_argument("--split", required=True)
ap.add_argument("--n_problems", type=int, required=True)
ap.add_argument("--skip_problems", type=int, default=0)
ap.add_argument("--npos", type=int, default=4)
ap.add_argument("--items", required=True)
ap.add_argument("--methods", default="jac")
ap.add_argument("--profile", default="")
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--collect", type=int, default=0)
ap.add_argument("--pos_seed", default="v5sched")
ap.add_argument("--exp", default="a2")
ap.add_argument("--tag", default="sched")
ap.add_argument("--shard", default="0/1")
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
SF = args.split_file if os.path.isabs(args.split_file) else f"{ROOT}/{args.split_file}"
SPLIT = json.load(open(SF))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
PROFILE, PROF_SHA = None, None
if args.profile:
    PROFILE = {"ops": {}}
    shas = []
    for pf in args.profile.split(","):
        P_ = torch.load(pf, map_location="cpu")
        for k_, v_ in P_.get("ops", {}).items():
            PROFILE["ops"].setdefault(k_, v_)
        shas.append(hashlib.sha256(open(pf, "rb").read()).hexdigest()[:16])
    PROF_SHA = ",".join(shas)
ITEMS = []
for part in args.items.split(";"):
    if part.strip():
        nm, body = part.split("=", 1)
        b = V4.parse_body(body, D)
        if b.kind == "sched":
            for m in args.methods.split(","):
                V4.make_method(m, PROFILE)
                ITEMS.append((f"{nm}|{m}", b, m))
        else:
            ITEMS.append((f"{nm}|{b.kind}", b, "jac"))
uids = SPLIT["roles"][args.split]
by_ds = {}
for u in sorted(uids, key=lambda u: stable_int(f"{C1F['seeds']['selection']}|order|{u}")):
    by_ds.setdefault(SPLIT["meta"][u]["ds"], []).append(u)
order = []
while any(by_ds.values()):
    for d_ in sorted(by_ds):
        if by_ds.get(d_):
            order.append(by_ds[d_].pop(0))
order = order[args.skip_problems:args.n_problems]
k_sh, n_sh = map(int, args.shard.split("/"))
mine = [u for u in order if stable_int(u) % n_sh == k_sh]
cfg = {k: v for k, v in vars(args).items() if k != "shard"}
cfg.update({"protocol": "corrop-v5-sched", "revision": spec.revision, "profile_sha": PROF_SHA, "runner_version": 1,
            "split_sha": hashlib.sha256(open(SF, "rb").read()).hexdigest()[:16]})
CH = config_hash(cfg)
sname = os.path.basename(os.path.dirname(os.path.abspath(SF))).replace("corrop_", "")
store = UidStore(f"{RAW}/corrop/v5/{sname}_{args.split}/{args.model}/{args.exp}_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u)]
print(json.dumps({"model": args.model, "items": [i[0] for i in ITEMS], "todo": len(todo), "store": store.root}), flush=True)
json.dump(cfg, open(f"{store.root}/config_{CH}.json", "w"), indent=1, sort_keys=True)
if not todo:
    print("ALLDONE (nothing to do)")
    sys.exit(0)
from loopfold.engine import Engine, load_native  # noqa: E402

dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
model, tok = load_native(spec, depth=D, dtype=dt)
for p_ in model.parameters():
    p_.requires_grad_(False)
if FAM == "ouro":
    V.set_norm(model.model.norm.weight.float())
elif FAM == "huginn":
    V.set_norm(model.transformer.core_block[-1].norm_4.weight.float())
else:
    V.set_norm(None)
V4.set_adapter(model, FAM)
items = {}
for d_ in {SPLIT["meta"][u]["ds"] for u in todo}:
    for it in load(d_):
        items[it["uid"]] = it
prep, maxlen = [], 0
for u in todo:
    pi = SPLIT["positions"][u]
    ds = SPLIT["meta"][u]["ds"]
    ref = None
    for f in sorted(glob.glob(f"{RAW}/e01/{pi['ref_tag']}/{args.model}/d{D}/{ds}_{pi.get('ref_split')}*.jsonl")):
        for l in open(f):
            if u in l:
                r = json.loads(l)
                if r["uid"] == u:
                    ref = r
    ids = build_prompt(tok, items[u], FAM) + list(ref["gen_ids"])
    rng = random.Random(stable_int(f"{args.pos_seed}|{u}"))
    pos = sorted(rng.sample(pi["pos"], min(args.npos, len(pi["pos"]))))
    prep.append((u, ref, ids, pos))
    maxlen = max(maxlen, max(pos) + 2)
T_eng = maxlen + 4
if getattr(model, "freqs_cis", None) is not None:
    T_eng = min(T_eng, model.freqs_cis.shape[1])
eng = Engine(spec, model, B=1, T=T_eng, D=D)


def fac(n):
    return V4.make_method(n, PROFILE)


WH = V4.ADAPTER["Wh"].float() if V4.ADAPTER["Wh"] is not None else None
VTOP = torch.linalg.svd(WH)[2][:8] if WH is not None else None  # top-8 right singular directions of W_h


def run_body_rec(b, F, h0, method, hs, pairs, item):
    """corrop_v4.run_body for schedule bodies with a per-round record hook (on-policy pairs + round errors)"""
    if b.kind != "sched" or b.refresh or b.tail or b.warm:
        return V4.run_body(b, F, h0, D, method=method, factory=fac), []
    x = h0
    rounds = ev = 0
    lo = 1 if b.first else 0
    if b.first:
        x = F(0, x[None])[0]
        rounds, ev = 1, 1
    anchor, tail = x, {}
    rerr = []
    mm = 0
    for (a, W, K, S) in V.expand_sched(b.sp, D - lo):
        a_abs = a + lo
        m = fac(method)
        X0 = anchor[None].repeat(W + 1, 1)
        for jj in range(1, W + 1):
            if a_abs + jj in tail:
                X0[jj] = tail[a_abs + jj]
        hist = []
        traj = V.solve_window_v3(F, anchor, W, [m], K, a=a_abs, init={method: X0},
                                 record=lambda n, k, X, Y, Xn: hist.append((X.clone(), Y.clone(), Xn.clone())))
        mm += getattr(m, "op_calls", 0)
        for k in range(len(hist)):
            X, Y, Xn = hist[k]
            e = [float((Xn[j] - hs[a_abs + j]).norm() / hs[a_abs + j].norm()) for j in range(1, W + 1)]
            rerr.append({"a": a_abs, "W": W, "k": k + 1, "max_err": max(e), "end_err": e[-1]})
            if pairs is None or k + 1 >= len(hist) or W < 2:
                continue
            X1, Y1, _ = hist[k + 1]
            for j in range(1, W):
                xj = X[j]
                d = Xn[j] - xj
                nd, nx = float(d.norm()), float(xj.norm())
                if nd <= 1e-7 * nx:
                    continue
                T = Y1[j] - Y[j]
                Ae = Xn[j + 1] - Y[j]
                pr = {"type": "pair", "item": item, "method": method, "i": a_abs + j, "a": a_abs, "W": W, "j": j,
                      "k": k + 1, "m": nd / nx,
                      "lane_err": float((xj - hs[a_abs + j]).norm() / hs[a_abs + j].norm()),
                      "lane_err_next": float((X1[j] - hs[a_abs + j]).norm() / hs[a_abs + j].norm())}
                if WH is not None:
                    pr.update(V5.pair_gram(d, T, WH, xj, Ae, u=Y[j] - xj))
                    pr["d_top8"] = float((VTOP @ d).pow(2).sum()) / nd ** 2
                    pr["T_top8"] = float((VTOP @ T).pow(2).sum()) / max(float(T @ T), 1e-30)
                pairs.append(pr)
        X = traj[method][K]
        rounds += K
        ev += K * W + getattr(m, "extra_calls", 0)
        anchor = X[S]
        tail = {a_abs + jj: X[jj] for jj in range(S + 1, W + 1)}
    return {"final": anchor, "readout": anchor, "rounds": rounds, "evals": ev, "matvecs": mm}, rerr


t_all = time.time()
for n_done, (u, ref, ids, pos) in enumerate(prep):
    t0 = time.time()
    if FAM == "huginn":
        eng.set_s0(0, ref["seed"])
    rows = []
    with torch.no_grad():
        eng.prefill(0, torch.tensor(ids[:max(pos) + 1], dtype=torch.long), depth=D)
        for t in pos:
            ctx, posids, pe = eng._cand_ctx(0, t, 1)
            h, e = eng.pre(torch.tensor([[ids[t]]], device=eng.dev), posids, ctx, pe)
            h0 = (eng.s0[0, t] if FAM == "huginn" else h[0, 0]).float()
            e_t = None if e is None else e[0, 0]
            calls = [0]

            def F(i, X):
                calls[0] += X.shape[0]
                return eng.cand_core(0, t, i, X.to(dt), e_t).float()
            hs = [h0]
            for i_ in range(D):
                hs.append(F(i_, hs[-1][None])[0])
            xn = hs[-1]
            ref_lp = torch.log_softmax(eng.head(eng.cand_readout(0, t, xn[None].to(dt)))[0].float(), -1)
            for (it, b, m) in ITEMS:
                calls[0] = 0
                pairs = [] if args.collect else None
                res, rerr = run_body_rec(b, F, h0, m, hs, pairs, it)
                lp = torch.log_softmax(eng.head(eng.cand_readout(0, t, res["readout"][None].to(dt)))[0].float(), -1)
                rows.append({"uid": u, "group": SPLIT["group"][u], "ds": SPLIT["meta"][u]["ds"], "model": args.model,
                             "item": it, "pos": t, "rounds": res["rounds"], "evals": res["evals"], "f_calls": calls[0],
                             "kl": float((ref_lp.exp() * (ref_lp - lp)).sum()), "agree": int(lp.argmax() == ref_lp.argmax()),
                             "hid_err": float((res["readout"] - xn).norm() / xn.norm()), "type": "item",
                             "matvecs": res.get("matvecs"), "round_err": rerr})
                for pr in (pairs or []):
                    pr.update({"uid": u, "group": SPLIT["group"][u], "pos": t})
                    rows.append(pr)
    store.write(u, rows, expected_rows=len(rows), extra={"sec": round(time.time() - t0, 2), "pos": pos})
    s = {}
    for r in rows:
        if r.get("type") == "pair":
            continue
        e_ = s.setdefault(r["item"], [0.0, 0])
        e_[0] += r["kl"]
        e_[1] += 1
    print(f"  {n_done + 1}/{len(prep)} {u} {time.time() - t0:.1f}s " + " ".join(f"{k}:{v[0] / v[1]:.2e}" for k, v in s.items()), flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
