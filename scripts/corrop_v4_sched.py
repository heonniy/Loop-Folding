"""corrop-v4 A2/A3 exact-prefix schedule evaluator at sampled positions (v3 'stride' semantics, v4 bodies/methods).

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
cfg.update({"protocol": "corrop-v4-sched", "revision": spec.revision, "profile_sha": PROF_SHA, "runner_version": 1,
            "split_sha": hashlib.sha256(open(SF, "rb").read()).hexdigest()[:16]})
CH = config_hash(cfg)
sname = os.path.basename(os.path.dirname(os.path.abspath(SF))).replace("corrop_", "")
store = UidStore(f"{RAW}/corrop/v4/{sname}_{args.split}/{args.model}/{args.exp}_{args.tag}", CH)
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
    rng = random.Random(stable_int(f"v4sched|{u}"))
    pos = sorted(rng.sample(pi["pos"], min(args.npos, len(pi["pos"]))))
    prep.append((u, ref, ids, pos))
    maxlen = max(maxlen, max(pos) + 2)
T_eng = maxlen + 4
if getattr(model, "freqs_cis", None) is not None:
    T_eng = min(T_eng, model.freqs_cis.shape[1])
eng = Engine(spec, model, B=1, T=T_eng, D=D)


def fac(n):
    return V4.make_method(n, PROFILE)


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
            xn = V.run_path(F, h0, range(D))
            ref_lp = torch.log_softmax(eng.head(eng.cand_readout(0, t, xn[None].to(dt)))[0].float(), -1)
            for (it, b, m) in ITEMS:
                calls[0] = 0
                res = V4.run_body(b, F, h0, D, method=m, factory=fac)
                lp = torch.log_softmax(eng.head(eng.cand_readout(0, t, res["readout"][None].to(dt)))[0].float(), -1)
                rows.append({"uid": u, "group": SPLIT["group"][u], "ds": SPLIT["meta"][u]["ds"], "model": args.model,
                             "item": it, "pos": t, "rounds": res["rounds"], "evals": res["evals"], "f_calls": calls[0],
                             "kl": float((ref_lp.exp() * (ref_lp - lp)).sum()), "agree": int(lp.argmax() == ref_lp.argmax()),
                             "hid_err": float((res["readout"] - xn).norm() / xn.norm())})
    store.write(u, rows, expected_rows=len(rows), extra={"sec": round(time.time() - t0, 2), "pos": pos})
    s = {}
    for r in rows:
        e_ = s.setdefault(r["item"], [0.0, 0])
        e_[0] += r["kl"]
        e_[1] += 1
    print(f"  {n_done + 1}/{len(prep)} {u} {time.time() - t0:.1f}s " + " ".join(f"{k}:{v[0] / v[1]:.2e}" for k, v in s.items()), flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
