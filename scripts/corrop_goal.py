"""corrop-v2 C4: goal-oriented (readout-Fisher) sensitivity of hidden corrections, matrix-free.

Native readout R, p = softmax(R(h_D)). Q_D = J_R^T (diag p - p p^T) J_R = sum_v p_v J_R^T (e_v - p)(e_v - p)^T J_R.
Factor L_D [H,k]: column v = sqrt(p_v) J_R^T (e_v - p) for the top-k tokens of p (one batched VJP: k replicated rows,
row-specific cotangents; captured mass reported). Effective factors at depth i: L_i = P_{i->D}^T L_D by a VJP through
the exact tail F_i..F_{D-1} at the reference states (OFFLINE ORACLE: reference p and reference Jacobians).
Checks: 0.5 ||L_D^T e||^2 vs exact KL for random e at several norms and for the native last update direction;
0.5||L_i^T e||^2 vs exact KL after the tail for depth-i perturbations.
Saves per position L_i (fp16) for the goal-weighted operator fit (scripts/corrop_fit.py --goal) and shared bases.

python scripts/corrop_goal.py --model ouro14t --split fit --n_problems 40 --npos 4 --tag c4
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

ROOT = os.path.join(os.path.dirname(__file__), "..")
C1F = json.load(open(f"{ROOT}/configs/c1f_plan.json"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--split", default="fit")
ap.add_argument("--n_problems", type=int, default=40)
ap.add_argument("--npos", type=int, default=4)
ap.add_argument("--k", type=int, default=32)
ap.add_argument("--depths", default="", help="depths i for effective factors (default all for D4; Huginn subset)")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--tag", default="c4")
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D = spec.d_ref
SPLIT = json.load(open(f"{ROOT}/configs/c1f/split_{args.model}.json"))
torch.backends.cuda.matmul.allow_tf32 = False
DEP = [int(x) for x in args.depths.split(",")] if args.depths else (list(range(1, D)) if D <= 4 else [8, 16, 24, 28, 31])
uids = SPLIT["roles"][args.split]
by_ds = {}
for u in sorted(uids, key=lambda u: stable_int(f"{C1F['seeds']['selection']}|order|{u}")):
    by_ds.setdefault(SPLIT["meta"][u]["ds"], []).append(u)
order = []
while any(by_ds.values()):
    for d in C1F["datasets"]:
        if by_ds.get(d):
            order.append(by_ds[d].pop(0))
order = order[:args.n_problems]
k_sh, n_sh = map(int, args.shard.split("/"))
mine = [u for u in order if stable_int(u) % n_sh == k_sh]


def pick_positions(u):
    p = SPLIT["positions"][u]
    pos, reg = p["pos"], p["region"]
    ans = [t for t, r in zip(pos, reg) if r == "answer"]
    rest = sorted([t for t, r in zip(pos, reg) if r != "answer"], key=lambda t: stable_int(f"{u}|{t}|posorder"))
    return sorted((ans[-1:] + rest)[:args.npos] if args.npos < len(pos) else pos)


cfg = {"protocol": "corrop-v2", "exp": "goal", "model": args.model, "split": args.split, "n": args.n_problems,
       "npos": args.npos, "k": args.k, "depths": DEP, "version": 1}
CH = config_hash(cfg)
store = UidStore(f"{RAW}/corrop/v2/{args.split}/{args.model}/goal_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u)]
print(json.dumps({"model": args.model, "todo": len(todo), "depths": DEP, "store": store.root}), flush=True)
json.dump(cfg, open(f"{store.root}/config_{CH}.json", "w"))
if not todo:
    sys.exit(0)
from loopfold.engine import Engine, load_native  # noqa: E402

model, tok = load_native(spec, depth=D, dtype=torch.float32)
for p_ in model.parameters():
    p_.requires_grad_(False)
items = {}
for d in {SPLIT["meta"][u]["ds"] for u in todo}:
    for it in load(d):
        items[it["uid"]] = it
refs = {}
for u in todo:
    tag, ds = SPLIT["positions"][u]["ref_tag"], SPLIT["meta"][u]["ds"]
    sp = "discovery" if args.split in ("fit", "cal") else "heldout"
    for f in sorted(glob.glob(f"{RAW}/e01/{tag}/{args.model}/d{D}/{ds}_{sp}*.jsonl")):
        for l in open(f):
            if u in l:
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                if r["uid"] == u:
                    refs[u] = r
prep, maxlen = [], 0
for u in todo:
    r = refs[u]
    p_ids = build_prompt(tok, items[u], spec.family)
    g_ids = list(r["gen_ids"]) if r.get("gen_ids") is not None else tok(r["text"], add_special_tokens=False)["input_ids"]
    prep.append((u, r, p_ids, g_ids))
    maxlen = max(maxlen, len(p_ids) + len(g_ids))
eng = Engine(spec, model, B=1, T=maxlen + 8, D=D)
dev = eng.dev


def F(i, X, t, e_t):
    return eng.cand_core(0, t, i, X, e_t).float()


def logits(X, t):
    return eng.head(eng.cand_readout(0, t, X)).float()


def kl(lg, ref_lp):
    return (ref_lp.exp()[None] * (ref_lp[None] - torch.log_softmax(lg, -1))).sum(-1)


t_all = time.time()
for n_done, (u, r, p_ids, g_ids) in enumerate(prep):
    t0 = time.time()
    ids = p_ids + g_ids
    pos = pick_positions(u)
    if spec.family == "huginn":
        eng.set_s0(0, r["seed"])
    with torch.no_grad():
        out = eng.prefill(0, torch.tensor(ids, dtype=torch.long), depth=D, capture_pos=pos)
    ST, E = out["states"].float(), out.get("e")
    rows, vecs = [], {}
    for jp, t in enumerate(pos):
        Hs = ST[:, jp]
        e_t = None if E is None else E[jp]
        with torch.no_grad():
            ref_lg = logits(Hs[D:D + 1], t)[0]
        ref_lp = torch.log_softmax(ref_lg, -1)
        p = ref_lp.exp()
        top = p.topk(args.k)
        k = args.k
        # batched VJP through the readout: k replicated rows, row v cotangent sqrt(p_v)(e_v - p)
        with torch.enable_grad():
            x = Hs[D][None].repeat(k, 1).clone().requires_grad_(True)
            lg = logits(x, t)
            cot = -p[None].repeat(k, 1)
            cot[torch.arange(k), top.indices] += 1.0
            cot = cot * top.values.sqrt()[:, None]
            (gD,) = torch.autograd.grad(lg, x, grad_outputs=cot)
        L = {D: gD.T.contiguous()}  # [H,k]
        # effective factors by VJP through the exact tail (reference states)
        for i in sorted(DEP, reverse=True):
            with torch.enable_grad():
                x = Hs[i][None].repeat(k, 1).clone().requires_grad_(True)
                z = x
                for b in range(i, D):
                    z = F(b, z, t, e_t)
                (gi,) = torch.autograd.grad(z, x, grad_outputs=L[D].T.contiguous())
            L[i] = gi.T.contiguous()
        # checks: quadratic model vs exact KL
        chk = {"mass_topk": float(top.values.sum())}
        g = torch.Generator(device="cpu").manual_seed(stable_int(f"{u}|{t}|goal"))
        for i in [D] + DEP:
            u_ = torch.randn(Hs.shape[-1], generator=g).to(dev)
            dirs = {"rand": u_ / u_.norm()}
            if i >= 1:
                st_ = Hs[i] - Hs[i - 1]
                dirs["upd"] = st_ / st_.norm()
            for dn, v in dirs.items():
                for mag in (1e-3, 1e-2, 1e-1):
                    e = mag * float(Hs[i].norm()) * v
                    with torch.no_grad():
                        z = (Hs[i] + e)[None]
                        for b in range(i, D):
                            z = F(b, z, t, e_t)
                        ex = float(kl(logits(z, t), ref_lp)[0])
                    qd = 0.5 * float((L[i].T @ e).pow(2).sum())
                    chk[f"i{i}|{dn}|{mag:g}"] = {"kl": ex, "quad": qd}
        tr = {i: float(L[i].pow(2).sum()) for i in L}
        rows.append({"uid": u, "pos": t, "group": SPLIT["group"][u], "ds": SPLIT["meta"][u]["ds"], "exp": "goal",
                     "trace_Q": tr, "check": chk, "ref_entropy": float(-(p * ref_lp).sum())})
        for i, Li in L.items():
            vecs[f"L/{t}/{i}"] = Li.half().cpu()
    m = store.write(u, rows, expected_rows=len(rows), vectors=vecs, extra={"sec": round(time.time() - t0, 2)})
    print(f"  {n_done + 1}/{len(prep)} {u} {m['sec']}s total={time.time() - t_all:.0f}s", flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
