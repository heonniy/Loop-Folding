"""policy-v1 P5: bounded free-running AR pilot with frozen correctors AND online policies (additive copy of
scripts/corrop_v5_ar.py, launch authorised by the researcher for the planned bounded pilot after implementation and
cache sanity). Arms 'name=body|method|kv' where body is a corrop_v4 body or 'pol:<policy_v1 spec>[#f]' (online
policy, causal observables only; '#f' = protected first loop). Problems = policy-v1 fresh GSM8K 'ar' role (no
reference generation; Huginn s0 seed = stable_int(uid) as in v5). Row 0 is the native full-depth / full-KV arm in the
same engine and dtype; every arm generates with its OWN tokens and OWN committed KV. Per arm: grade, n_gen, finish,
F calls / rounds per token, wall seconds (end-to-end incl. prefill share is reported per problem).
Original corrop-v5 docstring follows.

Original corrop-v5 docstring: corrop-v5 V5: bounded free-running AR pilot (additive copy of corrop_v4_ar.py). v5 changes: arms
'name=body|method|policy[|tcorr]' with corrop_v5 bank maps (fl/f2l/fpl/map:...) and Ouro terminal-bank candidates
(stale/sel/sec/l0/lkv<r>, applied after the token readout, before the map; no extra F); the v5 AR role has no reference
generation (Huginn s0 seed = run_gen rule seed + stable_int(uid)); per-arm wall seconds include the candidate work.
Original v4 docstring:

corrop-v4 A1: bounded free-running AR pilot (authorized for this launch, gated). Every arm generates greedily with
its OWN predicted tokens and its OWN committed KV (corrop_v4 body + operator + decode-KV sharing policy); row 0 is the
native full-depth / full-KV arm in the same dtype and engine. Same prompt, cap, stop tokens and scorer (loopfold.grading)
as scripts/run_gen.py. Records per arm: text-level grade, n_gen, finish reason, F calls per token, wall time, and
agreement of the native row with the frozen reference generation (sanity).

python scripts/corrop_v4_ar.py --model huginn --split_file configs/corrop_v4_splits/split_huginn.json --split ar \
   --n_problems 2 --max_new 64 --arms 'suf16=@16,...,31|jac|full;t8=16:1/8:2^8|v4:whd|first_last' --exp a1 --tag smoke
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import load, build_prompt, stable_int  # noqa: E402
from loopfold.c1f import UidStore, config_hash  # noqa: E402
from loopfold.generate import stop_ids  # noqa: E402
from loopfold.grading import grade  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402
from loopfold import corrop_v4 as V4  # noqa: E402
from loopfold import corrop_v5 as V5  # noqa: E402
from loopfold import policy_v1 as P  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
C1F = json.load(open(f"{ROOT}/configs/c1f_plan.json"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--docset", default="gsm")
ap.add_argument("--coef", default="", help="json {arm_name: {coef: {...}}} for risk-policy arms (fit-role fits)")
ap.add_argument("--dep", default="", help="json {arm_name: [g_i]} depth multipliers for tolerance arms")
ap.add_argument("--role", default="ar")
ap.add_argument("--n_problems", type=int, required=True)
ap.add_argument("--skip_problems", type=int, default=0)
ap.add_argument("--max_new", type=int, default=1024)
ap.add_argument("--max_prompt", type=int, default=1536)
ap.add_argument("--arms", required=True, help="'name=body|method|policy;...' (native full arm is always row 0)")
ap.add_argument("--profile", default="")
ap.add_argument("--dtype", default="bf16", choices=["fp32", "bf16"])
ap.add_argument("--exp", default="a1")
ap.add_argument("--tag", default="ar")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--lkv_profile", default="")
ap.add_argument("--uids", default="", help="comma list: restrict to these uids (diagnostic re-runs, e.g. truncation check)")
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
SF = f"{ROOT}/configs/policy_v1_splits/docs.json"
SPLIT = json.load(open(SF))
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
COEFJ = json.load(open(args.coef)) if args.coef else {}
DEPJ = json.load(open(args.dep)) if args.dep else {}
POLB = {}
ARMS = [("native", V4.Body("nat", "nat"), "jac", "full", "stale")]
for part in args.arms.split(";"):
    if part.strip():
        nm, rest = part.split("=", 1)
        fs = rest.split("|")
        body, meth, pol = fs[:3]
        tc = fs[3] if len(fs) > 3 else "stale"
        V5.bank_map(pol, D)
        assert tc in V5.TERMINAL
        if body.startswith("pol:"):
            psp = body[4:]
            first_ = psp.endswith("#f")
            psp = psp[:-2] if first_ else psp
            POLB[nm] = (psp, DEPJ.get(nm), COEFJ.get(nm, {}).get("coef"))
            P.make_policy(*POLB[nm])
            V4.make_method(meth, PROFILE)
            b = V4.Body(body, "pol", first_)
            b.sp = psp
        else:
            b = V4.parse_body(body, D)
            if b.kind == "sched":
                V4.make_method(meth, PROFILE)
        ARMS.append((nm, b, meth, pol, tc))
LKV = torch.load(args.lkv_profile, map_location="cpu") if args.lkv_profile else None
NR = len(ARMS)
order = list(SPLIT["roles"][args.docset][args.role])
order = order[args.skip_problems:args.n_problems]
if args.uids:
    keep = set(args.uids.split(","))
    order = [u for u in order if u in keep]
k_sh, n_sh = map(int, args.shard.split("/"))
mine = [u for u in order if stable_int(u) % n_sh == k_sh]
cfg = {k: v for k, v in vars(args).items() if k != "shard"}
cfg.update({"coef_sha": hashlib.sha256(open(args.coef, "rb").read()).hexdigest()[:16] if args.coef else None,
            "dep_sha": hashlib.sha256(open(args.dep, "rb").read()).hexdigest()[:16] if args.dep else None})
cfg.update({"protocol": "policy-v1-ar", "lkv_sha": hashlib.sha256(open(args.lkv_profile, "rb").read()).hexdigest()[:16] if args.lkv_profile else None, "revision": spec.revision, "profile_sha": PROF_SHA, "runner_version": 2,
            "split_sha": SPLIT["roles_sha256"][:16]})
CH = config_hash(cfg)
store = UidStore(f"{RAW}/policy_v1/{args.docset}_ar_{args.role}/{args.model}/{args.exp}_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u)]
print(json.dumps({"model": args.model, "arms": [a[0] for a in ARMS], "todo": len(todo), "store": store.root}), flush=True)
json.dump(cfg, open(f"{store.root}/config_{CH}.json", "w"), indent=1, sort_keys=True)
if not todo:
    print("ALLDONE (nothing to do)")
    sys.exit(0)
from loopfold.engine import Engine, Ctx, load_native  # noqa: E402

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
STOPS = set(stop_ids(tok))
items = {}
for d_ in {SPLIT["meta"][u]["ds"] for u in todo}:  # gsm8ktr
    for it in load(d_):
        items[it["uid"]] = it
T_eng = args.max_prompt + args.max_new + 4
if getattr(model, "freqs_cis", None) is not None:
    T_eng = min(T_eng, model.freqs_cis.shape[1])
eng = Engine(spec, model, B=NR, T=T_eng, D=D)
OKV = V5.OuroKV(model) if FAM == "ouro" else None


def fac(n):
    return V4.make_method(n, PROFILE)


ROUNDS = {}


def step(r, t, tok_id, body, meth, calls, seed=None, tc="stale"):
    posids = torch.tensor([[t]], dtype=torch.long, device=eng.dev)
    ctx = Ctx("fill", rows=slice(r, r + 1), posids=posids, kmax=t + 1, contig=False)
    ctx.masks = eng._masks(ctx, 1)
    pe = eng._pe(eng._dummy(1, 1), posids)
    h, e = eng.pre(torch.tensor([[tok_id]], device=eng.dev), posids, ctx, pe)
    h0 = (eng.s0[r, t] if FAM == "huginn" else h[0, 0]).float()
    if body.warm and seed is not None:  # warm seed: this arm's own previous committed final state
        h0 = seed
    ev = None if e is None else e.view(1, 1, -1)
    wrote = set()
    term = [] if tc != "stale" else None
    xm1 = None

    def F(i, X):
        calls[0] += 1
        wrote.add(i)
        cap = term is not None and i == D - 1
        if cap and OKV is not None:
            OKV.start()
        y = eng.core(i, X.view(1, 1, -1).to(dt), ev, posids, ctx, pe)[0].float()
        if cap:
            term.append((X[0].clone(), OKV.stop() if OKV is not None else None,
                         eng.Kcore[:, D - 1, r, :, t].clone(), eng.Vcore[:, D - 1, r, :, t].clone()))
        return y
    if body.kind == "pol":
        res = P.run_policy_body(F, h0, D, P.make_policy(*POLB[ARMS[r][0]]), meth, fac, first=body.first)
        ROUNDS[r] = ROUNDS.get(r, 0) + res["rounds"]
    elif tc == "stale" or body.kind != "sched" or body.refresh or body.tail:
        res = V4.run_body(body, F, h0, D, method=meth, factory=fac)
        ROUNDS[r] = ROUNDS.get(r, 0) + res["rounds"]
    else:
        x = h0
        rounds = 0
        if body.first:
            x = F(0, x[None])[0]
        st = V4.run_schedule_off(F, x, 1 if body.first else 0, D, body.sp, [meth], fac, warm=True)[meth]
        xm1 = dict(st["commits"]).get(D - 1)
        if xm1 is None:
            xm1 = st["commits"][-2][1] if len(st["commits"]) > 1 else x
        res = {"readout": st["final"]}
    lg = eng.head(eng.post_hidden(res["readout"].view(1, 1, -1).to(dt), posids, ctx, pe)[0])[0].float()
    if term and xm1 is not None:
        with torch.no_grad():
            K, Vv = terminal_bank(tc, term, xm1, pe)
            if K is not None:
                eng.Kcore[:, D - 1, r, :, t] = K
                eng.Vcore[:, D - 1, r, :, t] = Vv
    return int(lg.argmax()), wrote, res["readout"]


def terminal_bank(tc, term, xnew, pe):
    """same candidates as corrop_v5_replay.terminal_candidate (stale/sel/sec/l0/lkv<r>)"""
    xo, Ro, Ko, Vo = term[-1]
    if tc == "sel":
        best = min(range(len(term)), key=lambda q: float((term[q][0] - xnew).norm()))
        return term[best][2], term[best][3]
    if tc == "sec":
        if len(term) < 2:
            return None, None
        xp, _, Kp, Vp = term[-2]
        s_ = V5.secant_scale(xnew, xo, xp)
        return ((Ko.float() + s_ * (Ko.float() - Kp.float())).to(Ko.dtype),
                (Vo.float() + s_ * (Vo.float() - Vp.float())).to(Vo.dtype))
    if tc == "l0":
        K, Vv = Ko.clone(), Vo.clone()
        k0, v0 = OKV.kv(xnew[None], pe, layers=[0])
        K[0], Vv[0] = k0[0], v0[0]
        return K, Vv
    if tc.startswith("lkv"):
        rk = int(tc[3:])
        dkv = torch.einsum("h,lhr,lro->lo", (xnew - xo).float(), LKV["U"][:, :, :rk].to(xo.device),
                           LKV["B"][:, :rk].to(xo.device))
        L_, nkv, hd = Ko.shape
        dk, dv = dkv[:, : nkv * hd].view(L_, nkv, hd), dkv[:, nkv * hd:].view(L_, nkv, hd)
        return (Ko.float() + OKV.rope(dk, pe).float()).to(Ko.dtype), (Vo.float() + dv).to(Vo.dtype)
    raise ValueError(tc)


t_all = time.time()
for n_done, u in enumerate(todo):
    pi = None
    ROUNDS.clear()
    ds = SPLIT["meta"][u]["ds"]
    ref = None
    for f in (sorted(glob.glob(f"{RAW}/e01/{pi['ref_tag']}/{args.model}/d{D}/{ds}_{pi.get('ref_split')}*.jsonl")) if pi else []):
        for l in open(f):
            if u in l:
                r_ = json.loads(l)
                if r_["uid"] == u:
                    ref = r_
    seed_u = ref["seed"] if ref else stable_int(u)  # run_gen rule (seed 0 + stable_int(uid))
    p_ids = build_prompt(tok, items[u], FAM)
    if len(p_ids) > args.max_prompt:
        store.write(u, [], expected_rows=0, extra={"skipped": True, "P": len(p_ids)})
        continue
    t0 = time.time()
    P0 = len(p_ids)
    if FAM == "huginn":
        for r in range(NR):
            eng.set_s0(r, seed_u)
    with torch.no_grad():
        out0 = eng.prefill(0, torch.tensor(p_ids, dtype=torch.long), depth=D)
        for r in range(1, NR):
            for buf in (eng.Kpre, eng.Vpre, eng.Kpost, eng.Vpost):
                buf[:, r, :, :P0] = buf[:, 0, :, :P0]
            eng.Kcore[:, :, r, :, :P0] = eng.Kcore[:, :, 0, :, :P0]
            eng.Vcore[:, :, r, :, :P0] = eng.Vcore[:, :, 0, :, :P0]
        first = int(out0["logits_last"].argmax())
        gens = [[first] for _ in range(NR)]
        done = [first in STOPS for _ in range(NR)]
        calls = [[0] for _ in range(NR)]
        secs = [0.0] * NR
        prev = [None] * NR
        for k in range(args.max_new - 1):
            if all(done):
                break
            t = P0 + k
            for r, (nm, body, meth, pol, tc) in enumerate(ARMS):
                if done[r]:
                    continue
                ts = time.time()
                nxt, wrote, prev[r] = step(r, t, gens[r][-1], body, meth, calls[r], prev[r], tc=tc)
                if pol != "full":
                    V5.apply_map(eng.Kcore, eng.Vcore, r, t, pol, D, wrote)
                gens[r].append(nxt)
                secs[r] += time.time() - ts
                if nxt in STOPS:
                    done[r] = True
    rows = []
    for r, (nm, body, meth, pol, tc) in enumerate(ARMS):
        ids_r = gens[r]
        text = tok.decode(ids_r, skip_special_tokens=False)
        fin = "stop" if ids_r[-1] in STOPS else "length"
        g = grade(items[u], text, fin)
        rw = {"uid": u, "group": SPLIT["meta"][u]["group"], "ds": ds, "model": args.model, "arm": nm, "body": body.raw,
              "method": meth, "policy": pol, "tcorr": tc, "n_gen": len(ids_r), "finish": fin, "grade": g,
              "calls_per_token": calls[r][0] / max(1, len(ids_r) - 1), "sec": round(secs[r], 2),
              "rounds_per_token": ROUNDS.get(r, 0) / max(1, len(ids_r) - 1),
              "ref_correct": bool(ref["grade"]["correct"]) if ref else None}
        if r == 0 and ref:
            gi = list(ref["gen_ids"])
            L = min(len(gi), len(ids_r))
            rw["native_vs_ref_prefix_match"] = next((i for i in range(L) if gi[i] != ids_r[i]), L)
            rw["ref_n_gen"] = len(gi)
        if r > 0:  # free-running agreement with the native arm of the same engine/dtype
            g0 = gens[0]
            L = min(len(g0), len(ids_r))
            rw["first_div_vs_native"] = next((i for i in range(L) if g0[i] != ids_r[i]), L)
            rw["identical_to_native"] = ids_r == g0
            rw["same_pred_as_native"] = g.get("pred") == rows[0]["grade"].get("pred")
        rows.append(rw)
    store.write(u, rows, expected_rows=len(rows), extra={"sec": round(time.time() - t0, 2), "P": P0})
    print(f"  {n_done + 1}/{len(todo)} {u} {time.time() - t0:.0f}s " +
          " ".join(f"{rw['arm']}:{rw['grade'].get('status', '?')[:4]}/{rw['n_gen']}" for rw in rows), flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
