"""policy-v1 own-cache teacher-forced replay = real reference-text PPL under each candidate's OWN committed KV.

Adapted from scripts/corrop_v5_replay.py (same engine, fill-mode F calls, bank maps, no fallback for a missing bank).
Per document (policy_v1 split; panel nat / sol / gen) the prompt is prefilled ONCE exactly at full depth and copied to
every row; then the target ids are fed sequentially. Every row computes the current token with its OWN schedule /
policy on its OWN committed history (every executed F call writes its own K/V; last evaluation is committed), the bank
map of the row's KV policy is realised after the token, and the next-token NLL of the ACTUAL target id is recorded.
  row 0                  native, all depths, full per-loop KV = original native (exact teacher forcing)
  nat|<policy>           native, all depths, own committed prefix with sharing = policy-consistent native
  <item>|<policy>        approximate item (corrop_v4 body or policy_v1 policy spec) x frozen method
Scoring mask: target index 0 is predicted by the exact shared prompt prefill (identical for every row; reported as
nll_first of row 0, not in the decode mask); targets 1..n are decode-scored with the row's own computation.
Per token and row: nll, KL / top-1 vs original native and vs the same-policy native row, rounds, lane evaluations and
(policy rows) the per-window K/S actions. Optional --exact_ctl: the item on the same-policy native row's cache at
the same position (exact mapped prefix; candidate calls, no writes) to separate token-local from history effects.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import stable_int  # noqa: E402
from loopfold.c1f import UidStore, config_hash  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402
from loopfold import corrop_v4 as V4  # noqa: E402
from loopfold import corrop_v5 as V5  # noqa: E402
from loopfold import policy_v1 as P  # noqa: E402
from loopfold import policy_v1_docs as PD  # noqa: E402
from loopfold import csr_v1 as CS  # noqa: E402,F401  (registers FeatOp for csr-v1 profiles)

ROOT = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--docset", required=True, choices=["nat", "gsm", "m500"])
ap.add_argument("--panel", required=True, choices=["nat", "sol", "gen"])
ap.add_argument("--role", required=True)
ap.add_argument("--n_docs", type=int, required=True)
ap.add_argument("--skip_docs", type=int, default=0)
ap.add_argument("--P", type=int, default=256)
ap.add_argument("--N", type=int, default=128)
ap.add_argument("--items", default="")
ap.add_argument("--pols", default="", help="'name=spec[|f][|t<L>];...' policy_v1 policies (x --methods)")
ap.add_argument("--methods", default="jac")
ap.add_argument("--policies", default="full", help="KV bank policies (corrop_v5.bank_map names)")
ap.add_argument("--item_policies", default="")
ap.add_argument("--exact_ctl", type=int, default=0)
ap.add_argument("--profile", default="")
ap.add_argument("--coef", default="")
ap.add_argument("--dep", default="")
ap.add_argument("--ref_tag", default="pv1ref")
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--exp", default="p1")
ap.add_argument("--tag", default="replay")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--split", default="pv1", choices=["pv1", "csr"], help="document split (csr-v1 fresh roles: csr)")
ap.add_argument("--ns", default="policy_v1", help="raw-store namespace (csr-v1 runs: csr_v1)")
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
SPLIT = json.load(open(f"{ROOT}/configs/policy_v1_splits/docs.json" if args.split == "pv1" else f"{ROOT}/configs/csr_v1/splits/docs.json"))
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
COEF = json.load(open(args.coef)) if args.coef else {}
DEP = json.load(open(args.dep)) if args.dep else {}
POLS = args.policies.split(",")
for p_ in POLS:
    V5.bank_map(p_, D)
METHODS = [m for m in args.methods.split(",") if m]
for m in METHODS:
    V4.make_method(m, PROFILE)


def fac(n):
    return V4.make_method(n, PROFILE)


def build_policy(nm, sp):
    c = COEF.get(nm, {})
    return P.make_policy(sp, dep=DEP.get(nm), coef=c.get("coef"), gain=c.get("gain"))


ITEMS = []  # (name, kind, payload, method)
for part in args.items.split(";"):
    if part.strip():
        nm, body = part.split("=", 1)
        b = V4.parse_body(body, D)
        if b.kind == "sched":
            for m in METHODS:
                ITEMS.append((f"{nm}|{m}", "body", b, m))
        else:
            ITEMS.append((f"{nm}|{b.kind}", "body", b, "jac"))
for part in args.pols.split(";"):
    if part.strip():
        nm, sp = part.split("=", 1)
        bits = sp.split("|")
        first = "f" in bits[1:]
        tail = next((int(x[1:]) for x in bits[1:] if x.startswith("t")), 0)
        build_policy(nm, bits[0])
        for m in METHODS:
            ITEMS.append((f"{nm}|{m}", "pol", (nm, bits[0], first, tail), m))
ROWS = [("native", "full", None)]
for p in POLS:
    if p != "full":
        ROWS.append(("nat", p, None))
IPOLS = args.item_policies.split(",") if args.item_policies else POLS
assert set(IPOLS) <= set(POLS)
for ii in range(len(ITEMS)):
    for p in IPOLS:
        ROWS.append((ITEMS[ii][0], p, ii))
NR = len(ROWS)
NATROW = {p: next(r for r, (it, pp, ix) in enumerate(ROWS) if ix is None and pp == p) for p in POLS}

docs = SPLIT["roles"][args.docset][args.role][args.skip_docs:args.n_docs]
k_sh, n_sh = map(int, args.shard.split("/"))
mine = [u for u in docs if stable_int(u) % n_sh == k_sh]
cfg = {k: v for k, v in vars(args).items() if k != "shard"}
cfg.update({"protocol": "policy-v1-replay", "bank_maps": {p: V5.bank_map(p, D) for p in POLS}, "revision": spec.revision,
            "profile_sha": PROF_SHA, "runner_version": 1, "split_sha": SPLIT["roles_sha256"][:16],
            "coef_sha": hashlib.sha256(open(args.coef, "rb").read()).hexdigest()[:16] if args.coef else None,
            "dep_sha": hashlib.sha256(open(args.dep, "rb").read()).hexdigest()[:16] if args.dep else None})
CH = config_hash(cfg)
store = UidStore(f"{RAW}/{args.ns}/{args.docset}_{args.panel}_{args.role}/{args.model}/{args.exp}_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u)]
print(json.dumps({"model": args.model, "rows": NR, "items": [i[0] for i in ITEMS], "policies": POLS, "todo": len(todo),
                  "store": store.root, "config_hash": CH}), flush=True)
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
prepared, maxlen = [], 0
for u in todo:
    ref = None
    if args.panel == "gen":
        ref = PD.load_ref(RAW, args.ref_tag, args.model, D, u)
        if ref is None:
            store.write(u, [], expected_rows=0, extra={"skipped": "no native reference"})
            continue
    p_ids, t_ids, info = PD.doc_ids(tok, u, args.panel, FAM, P=args.P, N=args.N + 1, ref=ref)
    if len(t_ids) < 8:
        store.write(u, [], expected_rows=0, extra={"skipped": "short target", "G": len(t_ids)})
        continue
    seed = ref["seed"] if (ref is not None and "seed" in ref) else stable_int(f"pv1seed|{u}") % (2 ** 31)
    prepared.append((u, p_ids, t_ids, seed, info))
    maxlen = max(maxlen, len(p_ids) + len(t_ids) + 1)
if not prepared:
    print("ALLDONE (all skipped)")
    sys.exit(0)
T_eng = maxlen + 4
if getattr(model, "freqs_cis", None) is not None:
    T_eng = min(T_eng, model.freqs_cis.shape[1])
eng = Engine(spec, model, B=NR, T=T_eng, D=D)
if args.ns != "policy_v1":  # csr-v1: skip-path statistics for FeatOp correctors (pure observation)
    CS.install(eng)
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


def F_cand(t, e_t, b=0):
    def F(i, X):
        return eng.cand_core(b, t, i, X.to(dt), e_t).float()
    return F


def readout_fill(h, cpp):
    ctx, posids, pe = cpp
    return eng.head(eng.post_hidden(h.view(1, 1, -1).to(dt), posids, ctx, pe)[0])[0].float()


def readout_cand(h, t, b):
    return eng.head(eng.cand_readout(b, t, h.view(1, -1).to(dt)))[0].float()


def run_item(ix, F, h0):
    _, kind, pay, m = ITEMS[ix]
    if kind == "body":
        r = V4.run_body(pay, F, h0, D, method=m, factory=fac)
        r["trace"] = None
        return r
    nm, sp, first, tail = pay
    return P.run_policy_body(F, h0, D, build_policy(nm, sp), m, fac, first=first, tail=tail)


def metrics(lg, ref_lp, nxt):
    lp = torch.log_softmax(lg, -1)
    return float((ref_lp.exp() * (ref_lp - lp)).sum()), int(lp.argmax() == ref_lp.argmax()), float(-lp[nxt])


t_all = time.time()
for n_done, (u, p_ids, t_ids, seed, info) in enumerate(prepared):
    t0w = time.time()
    ids = p_ids + t_ids
    P0 = len(p_ids)
    n = len(t_ids) - 1  # decode-scored targets 1..n (fed tokens t_ids[0..n-1])
    if FAM == "huginn":
        for r in range(NR):
            eng.set_s0(r, seed)
    with torch.no_grad():
        out = eng.prefill(0, torch.tensor(ids[:P0], dtype=torch.long), depth=D)
        nll_first = float(-torch.log_softmax(out["logits_last"].float(), -1)[ids[P0]])
        for r in range(1, NR):
            for buf in (eng.Kpre, eng.Vpre, eng.Kpost, eng.Vpost):
                buf[:, r, :, :P0] = buf[:, 0, :, :P0]
            eng.Kcore[:, :, r, :, :P0] = eng.Kcore[:, :, 0, :, :P0]
            eng.Vcore[:, :, r, :, :P0] = eng.Vcore[:, :, 0, :, :P0]
    rows = []
    CALLS.clear()
    for k in range(n):
        t = P0 + k
        tid, nxt = ids[t], ids[t + 1]
        with torch.no_grad():
            lgs, finals, wrote_all, info_r = {}, {}, {}, {}
            for r, (it, pol, ix) in enumerate(ROWS):
                h0, e0, cpp = pre_row(r, t, tid)
                wrote = set()
                F = F_fill(cpp, e0, f"{it}|{pol}", wrote)
                if ix is None:
                    res = V4.run_body(V4.Body("nat", "nat"), F, h0, D)
                    res["trace"] = None
                else:
                    res = run_item(ix, F, h0)
                lgs[r] = readout_fill(res["readout"], cpp)
                finals[r] = res["readout"]
                wrote_all[r] = wrote
                info_r[r] = res
            ref_lp = torch.log_softmax(lgs[0], -1)
            pol_lp = {p: torch.log_softmax(lgs[NATROW[p]], -1) for p in POLS}
            xnat = finals[0]
            ctl = {}
            if args.exact_ctl:
                h00, e00, _ = pre_row(0, t, tid)
                for ix in range(len(ITEMS)):
                    for pol in IPOLS:
                        bb = NATROW[pol]
                        rc = run_item(ix, F_cand(t, e00, b=bb), h00)
                        klc, agc, nllc = metrics(readout_cand(rc["readout"], t, bb), ref_lp, nxt)
                        ctl[(ITEMS[ix][0], pol)] = (klc, agc, nllc)
            for r, (it, pol, ix) in enumerate(ROWS):
                kl, ag, nll = metrics(lgs[r], ref_lp, nxt)
                klp, agp, _ = metrics(lgs[r], pol_lp[pol], nxt)
                res = info_r[r]
                row = {"uid": u, "model": args.model, "panel": args.panel, "item": it, "policy": pol, "k": k + 1,
                       "pos": t, "rounds": res["rounds"], "evals": res["evals"], "kl": kl, "agree": ag, "nll": nll,
                       "kl_pol": klp, "agree_pol": agp, "hid_err": float((finals[r] - xnat).norm() / xnat.norm()),
                       "terminal_executed": (D - 1) in wrote_all[r]}
                if res.get("trace"):
                    row["K"] = [w["K"] for w in res["trace"]]
                    row["S"] = [w["S"] for w in res["trace"]]
                    row["forced"] = sum(int(w["forced"]) for w in res["trace"])
                    row["err"] = len(res.get("errors", []))
                if ix is not None and (ITEMS[ix][0], pol) in ctl:
                    row["kl_exact"], row["agree_exact"], row["nll_exact"] = ctl[(ITEMS[ix][0], pol)]
                rows.append(row)
            for r, (it, pol, ix) in enumerate(ROWS):
                if pol != "full":
                    V5.apply_map(eng.Kcore, eng.Vcore, r, t, pol, D, wrote_all[r])
        eng.pos[:] = t + 1
    m = store.write(u, rows, expected_rows=len(rows),
                    extra={"sec": round(time.time() - t0w, 2), "P": P0, "G": len(t_ids), "n_scored": n,
                           "nll_first": nll_first, "calls": dict(CALLS), **info,
                           "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    s = {}
    for rw in rows:
        e = s.setdefault(f"{rw['item']}|{rw['policy']}", [0.0, 0.0, 0])
        e[0] += rw["kl"]
        e[1] += rw["nll"]
        e[2] += 1
    nat_ = s["native|full"][1] / s["native|full"][2]
    print(f"  {n_done + 1}/{len(prepared)} {u} P={P0} n={n} {m['sec']}s nat_nll={nat_:.3f} "
          + " ".join(f"{k_}:{v[0] / v[2]:.1e}/{v[1] / v[2] - nat_:+.1e}" for k_, v in list(s.items())[:14]), flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
