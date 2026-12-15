"""csr-v1 CSR3-KV: paired KV-mechanism interventions on a fixed teacher-forced reference stream (own committed cache).

One document = one prompt prefilled natively + N scored target tokens; every ROW below is an independent cache (engine
batch row) fed the SAME tokens; per token the row computes its recurrent depth with its own rule and writes its own
per-loop K/V (full per-loop banks unless a shared map is named). Rows:
  NAT         K0 native sequential, native full KV (reference)
  APX         K3 approximate schedule (frozen method), own per-loop KV, NO refresh  (actual rollout)
  APX_RT      K4 as APX + terminal-bank refresh: bank D-1 rewritten by F_{D-1}(committed x_{D-1}) (cache only)
  APX_RA      as APX + all-bank refresh: every bank i rewritten by F_i(committed x_i) (one extra parallel round)
  SW          approximate for scored tokens < k_sw, native sequential afterwards (persistence of accumulated history)
  FK          native everywhere except ONE approximate token k* (its stale own K/V persist)
  FK_NKV      FK + token k*'s core AND post banks replaced by native K/V (sanity: future must equal NAT)
  FK_RA       FK + all-bank refresh at k*
  FK_B<i>     FK + only bank group i replaced by native (first / middle / last loop; POST = coda / output block)
  NAT|<map>   K1 native sequential with a shared bank map (sharing-only control)
  APX|<map>   K5 approximate schedule with the shared map
Per token and row: KL(NAT || row), NLL of the reference target, top-1 agreement, final hidden error vs NAT, rounds.
Per token (candidate calls, no writes) the hidden/KV 2x2 (K6): approximate token on NAT history (hidden-only = K2),
native sequential token on APX / APX_RT / APX_RA history (KV-only); joint = APX itself; baseline = NAT.
Per token K/V relative error per loop bank (APX, APX_RA, FK at k*) vs NAT at the same position (post-RoPE K layout),
and the staleness of each bank: relative gap between the last evaluated lane input and the committed input.
No native state or KV is ever given to an approximate row except in the explicitly labelled FK_* replacement rows.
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
from loopfold import csr_v1 as CS  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--docset", required=True, choices=["nat", "gsm"])
ap.add_argument("--panel", required=True, choices=["nat", "sol"])
ap.add_argument("--role", required=True)
ap.add_argument("--split", default="csr", choices=["csr", "pv1"])
ap.add_argument("--n_docs", type=int, required=True)
ap.add_argument("--skip_docs", type=int, default=0)
ap.add_argument("--P", type=int, default=256)
ap.add_argument("--N", type=int, default=128)
ap.add_argument("--sched", required=True, help="static schedule (corrop_v3 grammar, e.g. 8:3+ or 1:1/3:2)")
ap.add_argument("--first", type=int, default=0, help="protected first loop (W1,K1 true call at depth 0)")
ap.add_argument("--method", default="jac")
ap.add_argument("--profile", default="")
ap.add_argument("--maps", default="", help="shared bank maps for NAT|map and APX|map rows")
ap.add_argument("--k_fork", type=int, default=48)
ap.add_argument("--pairs2x2", type=int, default=1)
ap.add_argument("--dtype", default="bf16", choices=["fp32", "bf16"])
ap.add_argument("--exp", default="kv")
ap.add_argument("--tag", default="x")
ap.add_argument("--shard", default="0/1")
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
SF = f"{ROOT}/configs/csr_v1/splits/docs.json" if args.split == "csr" else f"{ROOT}/configs/policy_v1_splits/docs.json"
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
V4.make_method(args.method, PROFILE)
MAPS = [m for m in args.maps.split(",") if m]
for m_ in MAPS:
    V5.bank_map(m_, D)
MID = sorted({D // 2 - 1, D // 2}) if D > 2 else [1]
GROUPS = {"B0": [0], "BM": MID, "BL": [D - 1]}
HAS_POST = FAM in ("huginn", "dory")
ROWS = ["NAT", "APX", "APX_RT", "APX_RA", "SW", "FK", "FK_NKV", "FK_RA"] + [f"FK_{g}" for g in GROUPS]
if HAS_POST:
    ROWS.append("FK_POST")
for m_ in MAPS:
    ROWS += [f"NAT|{m_}", f"APX|{m_}"]
NR = len(ROWS)
RI = {r: i for i, r in enumerate(ROWS)}


def fac(n):
    return V4.make_method(n, PROFILE)


docs = SPLIT["roles"][args.docset][args.role][args.skip_docs:args.n_docs]
k_sh, n_sh = map(int, args.shard.split("/"))
mine = [u for u in docs if stable_int(u) % n_sh == k_sh]
cfg = {k: v for k, v in vars(args).items() if k != "shard"}
cfg.update({"protocol": "csr-v1-kv", "revision": spec.revision, "profile_sha": PROF_SHA, "rows": ROWS,
            "split_sha": SPLIT["roles_sha256"][:16], "runner_version": 1})
CH = config_hash(cfg)
store = UidStore(f"{RAW}/csr_v1/{args.docset}_{args.panel}_{args.role}/{args.model}/{args.exp}_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u)]
print(json.dumps({"model": args.model, "rows": ROWS, "todo": len(todo), "store": store.root}), flush=True)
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
    p_ids, t_ids, info = PD.doc_ids(tok, u, args.panel, FAM, P=args.P, N=args.N + 1)
    if len(t_ids) < args.k_fork + 16:
        store.write(u, [], expected_rows=0, extra={"skipped": "short target", "G": len(t_ids)})
        continue
    prepared.append((u, p_ids, t_ids, stable_int(f"pv1seed|{u}") % (2 ** 31), info))
    maxlen = max(maxlen, len(p_ids) + len(t_ids) + 1)
if not prepared:
    print("ALLDONE (all skipped)")
    sys.exit(0)
T_eng = maxlen + 4
if getattr(model, "freqs_cis", None) is not None:
    T_eng = min(T_eng, model.freqs_cis.shape[1])
eng = Engine(spec, model, B=NR, T=T_eng, D=D)
CS.install(eng)
POL = P.make_policy(f"staticc:{args.sched}")


def row_ctx(r, t):
    posids = torch.tensor([[t]], dtype=torch.long, device=eng.dev)
    ctx = Ctx("fill", rows=slice(r, r + 1), posids=posids, kmax=t + 1, contig=False)
    ctx.masks = eng._masks(ctx, 1)
    return ctx, posids, eng._pe(eng._dummy(1, 1), posids)


def pre_row(r, t, tok_id):
    ctx, posids, pe = row_ctx(r, t)
    h, e = eng.pre(torch.tensor([[tok_id]], device=eng.dev), posids, ctx, pe)
    if FAM == "huginn":
        h = eng.s0[r, t][None, None]
    return h[0, 0].float(), (None if e is None else e[0, 0]), (ctx, posids, pe)


def F_fill(cpp, e_t, rec):
    ctx, posids, pe = cpp
    e = None if e_t is None else e_t.view(1, 1, -1)

    def F(i, X):
        rec["wrote"].add(i)
        rec["last_in"][i] = X[0].detach().clone()
        rec["calls"] += 1
        return eng.core(i, X.view(1, 1, -1).to(dt), e, posids, ctx, pe)[0].float()
    return F


def F_cand(t, e_t, b):
    def F(i, X):
        return eng.cand_core(b, t, i, X.to(dt), e_t).float()
    return F


def readout_fill(h, cpp):
    ctx, posids, pe = cpp
    return eng.head(eng.post_hidden(h.view(1, 1, -1).to(dt), posids, ctx, pe)[0])[0].float()


def readout_cand(h, t, b):
    return eng.head(eng.cand_readout(b, t, h.view(1, -1).to(dt)))[0].float()


def native(F, h0):
    x, hs = h0, [h0]
    for i in range(D):
        x = F(i, x[None])[0]
        hs.append(x)
    return x, hs


def approx(F, h0):
    res = P.run_policy_body(F, h0, D, POL, args.method, fac, first=bool(args.first))
    xs = {0: h0}  # committed input state of every depth; window anchors / protected calls fall back to their
    for dpt, st in res["commits"]:  # last evaluated input (an anchor lane input never changes within a window)
        xs[dpt] = st
    return res, xs


def kv_rel(r, t, banks=None):
    """per-loop relative K and V error of row r vs NAT at position t (all core layers pooled)."""
    out = {}
    for i in (banks if banks is not None else range(D)):
        k0, v0 = eng.Kcore[:, i, 0, :, t].float(), eng.Vcore[:, i, 0, :, t].float()
        k1, v1 = eng.Kcore[:, i, r, :, t].float(), eng.Vcore[:, i, r, :, t].float()
        out[i] = (float((k1 - k0).norm() / k0.norm().clamp_min(1e-30)), float((v1 - v0).norm() / v0.norm().clamp_min(1e-30)))
    return out


def copy_banks(r, t, banks, post=False):
    for i in banks:
        eng.Kcore[:, i, r, :, t] = eng.Kcore[:, i, 0, :, t]
        eng.Vcore[:, i, r, :, t] = eng.Vcore[:, i, 0, :, t]
    if post:
        eng.Kpost[:, r, :, t] = eng.Kpost[:, 0, :, t]
        eng.Vpost[:, r, :, t] = eng.Vpost[:, 0, :, t]


def metrics(lg, ref_lp, nxt):
    lp = torch.log_softmax(lg, -1)
    return float((ref_lp.exp() * (ref_lp - lp)).sum()), int(lp.argmax() == ref_lp.argmax()), float(-lp[nxt])


t_all = time.time()
for n_done, (u, p_ids, t_ids, seed, info) in enumerate(prepared):
    t0w = time.time()
    ids = p_ids + t_ids
    P0 = len(p_ids)
    n = len(t_ids) - 1
    if FAM == "huginn":
        for r in range(NR):
            eng.set_s0(r, seed)
    with torch.no_grad():
        eng.prefill(0, torch.tensor(ids[:P0], dtype=torch.long), depth=D)
        for r in range(1, NR):
            for buf in (eng.Kpre, eng.Vpre, eng.Kpost, eng.Vpost):
                buf[:, r, :, :P0] = buf[:, 0, :, :P0]
            eng.Kcore[:, :, r, :, :P0] = eng.Kcore[:, :, 0, :, :P0]
            eng.Vcore[:, :, r, :, :P0] = eng.Vcore[:, :, 0, :, :P0]
    rows = []
    for k in range(n):
        t = P0 + k
        tid, nxt = ids[t], ids[t + 1]
        with torch.no_grad():
            lgs, fin, rnd, kvinfo = {}, {}, {}, {}
            nat_hs = None
            for name in ROWS:
                r = RI[name]
                h0, e0, cpp = pre_row(r, t, tid)
                rec = {"wrote": set(), "last_in": {}, "calls": 0}
                F = F_fill(cpp, e0, rec)
                base = name.split("|")[0]
                use_apx = (base in ("APX", "APX_RT", "APX_RA") or (base == "SW" and k < args.k_fork)
                           or (base.startswith("FK") and k == args.k_fork))
                if use_apx:
                    res, xs = approx(F, h0)
                    x = res["readout"]
                    rnd[name] = res["rounds"]
                    refresh = None
                    if base in ("APX_RT", "APX_RA") or base == "FK_RA":
                        refresh = [D - 1] if base == "APX_RT" else list(range(D))
                    for i in range(D):
                        if i not in xs and i in rec["last_in"]:
                            xs[i] = rec["last_in"][i]
                    stale = {}
                    for i in range(D):
                        if i in xs and i in rec["last_in"]:
                            stale[i] = float((rec["last_in"][i] - xs[i]).norm() / xs[i].norm().clamp_min(1e-30))
                    if refresh:
                        for i in refresh:
                            if i in xs:
                                F(i, xs[i][None])
                        rnd[name] += 1
                    kvinfo[name] = {"stale": stale}
                else:
                    x, hs_ = native(F, h0)
                    rnd[name] = D
                    if name == "NAT":
                        nat_hs = hs_
                lgs[name] = readout_fill(x, cpp)
                fin[name] = x
                if "|" in name:
                    V5.apply_map(eng.Kcore, eng.Vcore, r, t, name.split("|")[1], D, rec["wrote"])
            # explicit bank replacements at the fork token (after the row's own writes)
            if k == args.k_fork:
                copy_banks(RI["FK_NKV"], t, range(D), post=HAS_POST)
                for g, bks in GROUPS.items():
                    copy_banks(RI[f"FK_{g}"], t, bks)
                if HAS_POST:
                    copy_banks(RI["FK_POST"], t, [], post=True)
            ref_lp = torch.log_softmax(lgs["NAT"], -1)
            xn = fin["NAT"]
            for name in ROWS:
                kl, ag, nll = metrics(lgs[name], ref_lp, nxt)
                row = {"uid": u, "model": args.model, "panel": args.panel, "row": name, "k": k + 1, "pos": t,
                       "kl": kl, "agree": ag, "nll": nll, "rounds": rnd[name],
                       "hid_err": float((fin[name] - xn).norm() / xn.norm().clamp_min(1e-30))}
                if name in kvinfo and (name in ("APX", "APX_RA", "APX_RT") or k == args.k_fork):
                    kr = kv_rel(RI[name], t)
                    row["kv_k"] = [round(kr[i][0], 6) for i in range(D)]
                    row["kv_v"] = [round(kr[i][1], 6) for i in range(D)]
                    row["stale"] = [round(kvinfo[name]["stale"].get(i, -1.0), 6) for i in range(D)]
                if HAS_POST and name in ("APX", "FK") and (name == "APX" or k == args.k_fork):
                    kp0 = eng.Kpost[:, 0, :, t].float()
                    row["kv_post_k"] = float((eng.Kpost[:, RI[name], :, t].float() - kp0).norm() / kp0.norm().clamp_min(1e-30))
                rows.append(row)
            if args.pairs2x2:
                h00, e00, _ = pre_row(0, t, tid)
                cells = {}
                rc, _ = approx(F_cand(t, e00, 0), h00)
                cells["hid_only"] = readout_cand(rc["readout"], t, 0)
                for src in ("APX", "APX_RT", "APX_RA"):
                    b = RI[src]
                    hb, eb, _ = pre_row(b, t, tid)
                    xb, _ = native(F_cand(t, eb, b), hb)
                    cells[f"kv_only_{src}"] = readout_cand(xb, t, b)
                for cn, lg in cells.items():
                    kl, ag, nll = metrics(lg, ref_lp, nxt)
                    rows.append({"uid": u, "model": args.model, "panel": args.panel, "row": f"2x2:{cn}", "k": k + 1,
                                 "pos": t, "kl": kl, "agree": ag, "nll": nll})
        eng.pos[:] = t + 1
    m = store.write(u, rows, expected_rows=len(rows),
                    extra={"sec": round(time.time() - t0w, 2), "P": P0, "n_scored": n, "k_fork": args.k_fork, **info,
                           "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    s = {}
    for rw in rows:
        e = s.setdefault(rw["row"], [0.0, 0.0, 0])
        e[0] += rw["kl"]
        e[1] += rw["nll"]
        e[2] += 1
    nat_ = s["NAT"][1] / s["NAT"][2]
    print(f"  {n_done + 1}/{len(prepared)} {u} n={n} {m['sec']}s " +
          " ".join(f"{k_}:{v[0] / v[2]:.1e}/{v[1] / v[2] - nat_:+.1e}" for k_, v in s.items()), flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
