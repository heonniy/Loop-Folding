"""corrop-v4 C1/C2/C4: teacher-forced replay with own committed cache x decode-KV sharing policy x protected tail.

Rows of one engine batch (same prompt, same frozen native token ids, same Huginn s0 seed):
  row 0                 native, all depths, full per-loop KV                 = reference (original native)
  nat|<policy>          native, all depths, own committed prefix with sharing = policy-consistent native reference
  <item>|<policy>       approximate item body (corrop_v4.parse_body), own committed prefix with sharing
Sharing (decode-only by default; --prompt_share converts the prompt planes after the exact prefill, secondary) is
realized after each token by copying the terminal bank (or the last executed bank, flagged) into the slots the policy
reads from that bank; the current token always uses its OWN current-depth K/V during its computation. Prelude/coda
caches are never shared. Per token and row: KL/top-1/NLL vs original native, KL/top-1 vs the same-policy native row
(conditional approximation cost), hidden error, K and V relative error of the terminal bank and mean over executed
banks (last core layer, before sharing), coda (post) K error, calls. Optional exact-prefix control (--exact_ctl):
the item body on row 0's native cache via candidate calls (no writes) = v3 stride semantics.

python scripts/corrop_v4_replay.py --model ouro14t --split_file configs/corrop_v3_splits/split_ouro14t.json \
   --split policy --n_problems 2 --ntok 16 --items 's13_12=1:1/3:2;p013=@0,1,3;s13_12t1=1:1/3:2^1' \
   --methods jac --policies full,last,first_last --exp c1 --tag smoke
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
ap.add_argument("--ntok", type=int, default=128)
ap.add_argument("--min_gen", type=int, default=4, help="skip problems whose native generation is shorter")
ap.add_argument("--max_prompt", type=int, default=1536)
ap.add_argument("--items", required=True, help="'name=body;...' (corrop_v4.parse_body grammar)")
ap.add_argument("--methods", default="jac", help="operator(s) for schedule bodies; one row per (item, method)")
ap.add_argument("--policies", default="full", help="policies of the native-policy rows (and of item rows by default)")
ap.add_argument("--item_policies", default="", help="subset of --policies applied to item rows (default all)")
ap.add_argument("--prompt_share", type=int, default=0)
ap.add_argument("--exact_ctl", type=int, default=0)
ap.add_argument("--profile", default="")
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--exp", default="c1")
ap.add_argument("--tag", default="replay")
ap.add_argument("--shard", default="0/1")
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D = spec.d_ref
FAM = spec.family
SPLIT = json.load(open(args.split_file if os.path.isabs(args.split_file) else f"{ROOT}/{args.split_file}"))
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
POLS = args.policies.split(",")
assert all(p in V4.POLICIES for p in POLS)

ITEMS = []  # (name, Body, method)
for part in args.items.split(";"):
    if not part.strip():
        continue
    nm, body = part.split("=", 1)
    b = V4.parse_body(body, D)
    if b.kind == "sched":
        for m in args.methods.split(","):
            V4.make_method(m, PROFILE)
            ITEMS.append((f"{nm}|{m}", b, m))
    else:
        ITEMS.append((f"{nm}|{b.kind}", b, "jac"))
ROWS = [("native", "full", None)]  # (item, policy, ITEMS index or None=native)
for p in POLS:
    if p != "full":
        ROWS.append(("nat", p, None))
IPOLS = args.item_policies.split(",") if args.item_policies else POLS
assert set(IPOLS) <= set(POLS)
for ii in range(len(ITEMS)):
    for p in IPOLS:
        ROWS.append((ITEMS[ii][0], p, ii))
NR = len(ROWS)
NATROW = {p: next(r for r, (it, pp, ix) in enumerate(ROWS) if ix is None and (pp == p)) for p in POLS}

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
cfg = {k: v for k, v in vars(args).items() if k != "shard"}
cfg.update({"protocol": "corrop-v4-replay", "revision": spec.revision, "profile_sha": PROF_SHA, "runner_version": 1,
            "split_sha": hashlib.sha256(open(args.split_file if os.path.isabs(args.split_file) else
                                             f"{ROOT}/{args.split_file}", "rb").read()).hexdigest()[:16]})
CH = config_hash(cfg)
sname = os.path.basename(os.path.dirname(os.path.abspath(args.split_file))).replace("corrop_", "")
store = UidStore(f"{RAW}/corrop/v4/{sname}_{args.split}/{args.model}/{args.exp}_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u)]
print(json.dumps({"model": args.model, "rows": len(ROWS), "items": [i[0] for i in ITEMS], "policies": POLS,
                  "todo": len(todo), "store": store.root, "config_hash": CH}), flush=True)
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
items = {}
for d in {SPLIT["meta"][u]["ds"] for u in todo}:
    for it in load(d):
        items[it["uid"]] = it
prepared, maxlen = [], 0
for u in todo:
    pi = SPLIT["positions"][u]
    sp_ = pi.get("ref_split") or ("discovery" if args.split in ("fit", "cal") else "heldout")
    ds = SPLIT["meta"][u]["ds"]
    ref = None
    for f in sorted(glob.glob(f"{RAW}/e01/{pi['ref_tag']}/{args.model}/d{D}/{ds}_{sp_}*.jsonl")):
        for l in open(f):
            if u in l:
                r = json.loads(l)
                if r["uid"] == u:
                    ref = r
    p_ids = build_prompt(tok, items[u], FAM)
    g_ids = list(ref["gen_ids"])
    if len(p_ids) > args.max_prompt or len(g_ids) < args.min_gen:
        print("  skip", u, len(p_ids), len(g_ids))
        store.write(u, [], expected_rows=0, extra={"skipped": True, "P": len(p_ids), "G": len(g_ids)})
        continue
    n = min(args.ntok, len(g_ids) - 1)
    prepared.append((u, ref, p_ids, g_ids, n))
    maxlen = max(maxlen, len(p_ids) + n + 1)
if not prepared:
    print("ALLDONE (all skipped)")
    sys.exit(0)
T_eng = maxlen + 4
if getattr(model, "freqs_cis", None) is not None:
    T_eng = min(T_eng, model.freqs_cis.shape[1])
eng = Engine(spec, model, B=NR, T=T_eng, D=D)
CALLS = {}


def row_ctx(r, t):
    posids = torch.tensor([[t]], dtype=torch.long, device=eng.dev)
    ctx = Ctx("fill", rows=slice(r, r + 1), posids=posids, kmax=t + 1, contig=False)
    ctx.masks = eng._masks(ctx, 1)
    return ctx, posids, eng._pe(eng._dummy(1, 1), posids)


@torch.no_grad()
def pre_row(r, t, tok_id):
    ctx, posids, pe = row_ctx(r, t)
    h, e = eng.pre(torch.tensor([[tok_id]], device=eng.dev), posids, ctx, pe)
    if FAM == "huginn":
        h = eng.s0[r, t][None, None]
    return h[0, 0].float(), (None if e is None else e[0, 0]), (ctx, posids, pe)


def F_fill(cpp, e_t, key, wrote):
    ctx, posids, pe = cpp
    e = None if e_t is None else e_t.view(1, 1, -1)

    def F(i, X):
        assert X.shape[0] == 1, "fill-mode replay evaluates one lane per call"
        CALLS[key] = CALLS.get(key, 0) + 1
        wrote.add(i)
        return eng.core(i, X.view(1, 1, -1).to(dt), e, posids, ctx, pe)[0].float()
    return F


def F_cand(t, e_t, key):
    def F(i, X):
        CALLS[key] = CALLS.get(key, 0) + 1
        return eng.cand_core(0, t, i, X.to(dt), e_t).float()
    return F


def readout_fill(h, cpp):
    ctx, posids, pe = cpp
    return eng.head(eng.post_hidden(h.view(1, 1, -1).to(dt), posids, ctx, pe)[0])[0].float()


def readout_cand(h, t):
    return eng.head(eng.cand_readout(0, t, h.view(1, -1).to(dt)))[0].float()


def fac(n):
    return V4.make_method(n, PROFILE)


def metrics(lg, ref_lp, nxt):
    lp = torch.log_softmax(lg, -1)
    return float((ref_lp.exp() * (ref_lp - lp)).sum()), int(lp.argmax() == ref_lp.argmax()), \
        (float(-lp[nxt]) if nxt is not None else None), lp


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


t_all = time.time()
for n_done, (u, ref, p_ids, g_ids, n) in enumerate(prepared):
    t0w = time.time()
    ids = p_ids + g_ids
    P0 = len(p_ids)
    if FAM == "huginn":
        for r in range(NR):
            eng.set_s0(r, ref["seed"])
    with torch.no_grad():
        eng.prefill(0, torch.tensor(ids[:P0], dtype=torch.long), depth=D)
        for r in range(1, NR):
            for buf in (eng.Kpre, eng.Vpre, eng.Kpost, eng.Vpost):
                buf[:, r, :, :P0] = buf[:, 0, :, :P0]
            eng.Kcore[:, :, r, :, :P0] = eng.Kcore[:, :, 0, :, :P0]
            eng.Vcore[:, :, r, :, :P0] = eng.Vcore[:, :, 0, :, :P0]
            if args.prompt_share and ROWS[r][1] != "full":
                for tp in range(P0):
                    V4.apply_share(eng.Kcore, eng.Vcore, r, tp, ROWS[r][1], D, set(range(D)))
    rows = []
    CALLS.clear()
    PREV = {}  # row -> its own committed final state of the previous generated token (warm-seed bodies)
    for k in range(n):
        t = P0 + k
        tid = ids[t]
        nxt = ids[t + 1] if t + 1 < len(ids) else None
        with torch.no_grad():
            lgs, finals, wrote_all, info = {}, {}, {}, {}
            for r, (it, pol, ix) in enumerate(ROWS):
                h0, e0, cpp = pre_row(r, t, tid)
                if ix is not None and ITEMS[ix][1].warm and r in PREV:
                    h0 = PREV[r]
                wrote = set()
                F = F_fill(cpp, e0, f"{it}|{pol}", wrote)
                if ix is None:
                    res = V4.run_body(V4.Body("nat", "nat"), F, h0, D)
                else:
                    _, b, m = ITEMS[ix]
                    res = V4.run_body(b, F, h0, D, method=m, factory=fac)
                lgs[r] = readout_fill(res["readout"], cpp)
                finals[r] = res["readout"]
                wrote_all[r] = wrote
                info[r] = (res["rounds"], res["evals"])
            PREV_NEXT = dict(finals)
            ref_lp = torch.log_softmax(lgs[0], -1)
            pol_lp = {p: torch.log_softmax(lgs[NATROW[p]], -1) for p in POLS}
            xnat = finals[0]
            ctl = {}
            if args.exact_ctl:
                h00, e00, _ = pre_row(0, t, tid)
                for ix, (it, b, m) in enumerate(ITEMS):
                    rc = V4.run_body(b, F_cand(t, e00, "ctl:" + it), PREV[0] if (b.warm and 0 in PREV) else h00, D,
                                     method=m, factory=fac)
                    klc, agc, _, _ = metrics(readout_cand(rc["readout"], t), ref_lp, nxt)
                    ctl[it] = (klc, agc, rel(rc["readout"], xnat))
            for r, (it, pol, ix) in enumerate(ROWS):
                kl, ag, nll, lp = metrics(lgs[r], ref_lp, nxt)
                klp, agp, _, _ = metrics(lgs[r], pol_lp[pol], nxt)
                lw = sorted(wrote_all[r])
                Kn, Vn = eng.Kcore[-1, :, 0, :, t].float(), eng.Vcore[-1, :, 0, :, t].float()
                Ka, Va = eng.Kcore[-1, :, r, :, t].float(), eng.Vcore[-1, :, r, :, t].float()
                term = D - 1 if (D - 1) in wrote_all[r] else (max(lw) if lw else None)
                row = {"uid": u, "group": SPLIT["group"][u], "ds": SPLIT["meta"][u]["ds"], "model": args.model,
                       "item": it, "policy": pol, "k": k, "pos": t, "rounds": info[r][0], "evals": info[r][1],
                       "kl": kl, "agree": ag, "nll": nll, "kl_pol": klp, "agree_pol": agp,
                       "hid_err": rel(finals[r], xnat), "terminal_executed": (D - 1) in wrote_all[r],
                       "depths_written": len(lw)}
                if r and term is not None:
                    row["k_err_term"] = rel(Ka[term], Kn[D - 1])
                    row["v_err_term"] = rel(Va[term], Vn[D - 1])
                    row["k_err_mean"] = sum(rel(Ka[i], Kn[i]) for i in lw) / len(lw)
                    if eng.n_post:
                        row["post_k_err"] = rel(eng.Kpost[-1, r, :, t].float(), eng.Kpost[-1, 0, :, t].float())
                if ix is not None and it in ctl and pol == IPOLS[0]:
                    row["kl_exact"], row["agree_exact"], row["hid_err_exact"] = ctl[it]
                rows.append(row)
            for r, (it, pol, ix) in enumerate(ROWS):  # realize the sharing read map for later tokens
                if pol != "full":
                    V4.apply_share(eng.Kcore, eng.Vcore, r, t, pol, D, wrote_all[r])
            PREV = PREV_NEXT
        eng.pos[:] = t + 1
    m = store.write(u, rows, expected_rows=len(rows),
                    extra={"sec": round(time.time() - t0w, 2), "P": P0, "G": len(g_ids), "ntok": n,
                           "eos_in_window": bool(len(g_ids) - 1 <= n), "calls": dict(CALLS),
                           "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    s = {}
    for rw in rows:
        e = s.setdefault(f"{rw['item']}|{rw['policy']}", [0.0, 0])
        e[0] += rw["kl"]
        e[1] += 1
    print(f"  {n_done + 1}/{len(prepared)} {u} P={P0} ntok={n} {m['sec']}s peak={m['peak_alloc_gb']}GB "
          + " ".join(f"{k_}:{v[0] / v[1]:.2e}" for k_, v in s.items()), flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
