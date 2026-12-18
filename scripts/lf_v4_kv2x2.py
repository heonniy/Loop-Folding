"""lf_v4 Phase 1: hidden trajectory vs KV history (matched counterfactuals on the physical engine, own-cache TF).

Engines (b rows each, identical tokens / positions / map):
  N    native full-KV reference (KL target)
  Ge   EXACT same-map history: every token runs the exact sequential path and commits it          (refKV)
  Ga   the deployable arm's OWN approximate history: the arm runs and commits its own K/V           (apxKV)
  Gc   arm hidden path, but every token commits the K/V of the exact conditional evaluation of the same token under
       Gc's own history (the KV a correct sequential pass would write; isolates stale-lane-input KV)  (condKV)
  mixes (exact hidden path on a mixed history, copied per position from Ge / Ga after each commit):
       Kapx  K from Ga, V from Ge;  Vapx  V from Ga, K from Ge;  bank<p>  core bank p from Ga, the rest from Ge;
       post  output-section (coda / Dory output layers) banks from Ga, the rest from Ge
  Gs   exact history except every --swap-th scored position, which holds Ga's K/V (single-position persistence)
Cells per token (KL vs N, NLL, top-1 vs N, final hidden error vs N):
  ee = exact hidden / exact KV  (Ge seq)          aa = arm hidden / own approximate KV (Ga arm)
  ea = exact hidden / approx KV (Ga seq)          ae = arm hidden / exact KV (Ge arm)
  ac = arm hidden / condKV history (Gc arm)       mix_* = exact hidden on the mixed history,  sw = Gs exact hidden
  (+ 'dsw' = scored positions since the last swapped position, for the persistence curve)
No additive KL attribution is implied; the cells are reported as matched pairs.
python scripts/lf_v4_kv2x2.py --model ouro14t --panel nat --role fit --n_docs 16 --arm_sched 1:1/3:1 --tag kv1
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import stable_int  # noqa: E402
from loopfold.c1f import config_hash  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402
from loopfold import policy_v1_docs as PD  # noqa: E402
from loopfold.lf_v3_engine import PhysEngine, parse_map  # noqa: E402
from loopfold.lf_v4_rig import Arm4, Rig4, expand4, check_map  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--panel", required=True, choices=["nat", "sol"])
ap.add_argument("--role", default="fit")
ap.add_argument("--n_docs", type=int, default=16)
ap.add_argument("--skip_docs", type=int, default=0)
ap.add_argument("--P", type=int, default=256)
ap.add_argument("--N", type=int, default=256)
ap.add_argument("--map", default="primary")
ap.add_argument("--arm_sched", required=True)
ap.add_argument("--arm", default="jac=jac")
ap.add_argument("--profile", default="")
ap.add_argument("--swap", type=int, default=32)
ap.add_argument("--bd", type=int, default=8)
ap.add_argument("--exp", default="p1")
ap.add_argument("--tag", required=True)
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
SPLIT = json.load(open(f"{ROOT}/configs/lf_v4/splits/docs.json"))
docs = SPLIT["roles"]["nat" if args.panel == "nat" else "gsm"][args.role][args.skip_docs:args.skip_docs + args.n_docs]
PRIMARY = {"huginn": "last", "ouro": "0_1_3_3", "dory": "last"}
MAPL = parse_map(PRIMARY[FAM] if args.map == "primary" else args.map, D, FAM)
asegs = expand4(args.arm_sched, D)
check_map(asegs, MAPL)
PROF = {"kv": {}, "hid": {}}
for pf in [p for p in args.profile.split(",") if p]:
    q = torch.load(os.path.expandvars(pf), map_location="cpu", weights_only=False)
    for k in PROF:
        PROF[k].update(q.get(k, {}))
cfg = dict(vars(args), protocol="lf-v4-kv2x2", revision=spec.revision, split_sha=SPLIT["roles_sha256"][:16], map_list=MAPL,
           arm_segs=asegs, runner_version=1)
CH = config_hash(cfg)
OUT = f"{RAW}/lf_v4/{args.exp}/{args.model}/{args.panel}_{args.role}/{args.tag}"
os.makedirs(OUT, exist_ok=True)
json.dump(cfg, open(f"{OUT}/config_{CH}.json", "w"), indent=1, sort_keys=True)
from loopfold.engine import Engine, load_native  # noqa: E402

model, tok = load_native(spec, depth=D, dtype=torch.bfloat16)
model.requires_grad_(False)
V.set_norm(model.model.norm.weight.float() if FAM == "ouro" else
           (model.transformer.core_block[-1].norm_4.weight.float() if FAM == "huginn" else None))
for grp in PROF["kv"].values():
    grp["coef"] = grp["coef"].float().cuda()
PROF["hid"] = {k: v.float().cuda() for k, v in PROF["hid"].items()}

prepared = []
for u in docs:
    p, t, _ = PD.doc_ids(tok, u, args.panel, FAM, P=args.P, N=args.N + 1)
    if len(t) >= 24:
        prepared.append((u, p, t))
prepared.sort(key=lambda r: len(r[2]))
batches = [prepared[i:i + args.bd] for i in range(0, len(prepared), args.bd)]
P_ = len(sorted(set(MAPL)))
MIX = ["Kapx", "Vapx"] + [f"bank{p}" for p in range(P_)] + ["post"]
CELLS = ["ee", "aa", "ea", "ae", "ac", "sw"] + [f"mix_{m}" for m in MIX]


def seq(rig, h0, e, pos, kmax):
    h = h0
    for i in range(D):
        h = rig.group(i, h[None], e, pos, kmax, oracle=True)[0]
    return h


def copy_pos(dst, src, pos, kinds):
    """copy position pos (per row) of the banks named in kinds: subsets of
    {'preK','preV','postK','postV'} and ('core', p, 'K'|'V')"""
    ar = torch.arange(dst.B, device=dst.dev)
    for kd in kinds:
        if kd in ("preK", "preV", "postK", "postV"):
            x, y = getattr(dst, ("K" if kd[-1] == "K" else "V") + kd[:-1]), getattr(src, ("K" if kd[-1] == "K" else "V") + kd[:-1])
            x[:, ar, :, pos] = y[:, ar, :, pos]
        else:
            _, p, w = kd
            x, y = (dst.Kb, src.Kb) if w == "K" else (dst.Vb, src.Vb)
            x[:, p, ar, :, pos] = y[:, p, ar, :, pos]


ALLK = ["preK", "preV", "postK", "postV"] + [("core", p, w) for p in range(P_) for w in "KV"]


def mix_kinds(m):
    """(from Ga, from Ge) kinds for a mix engine"""
    if m == "Kapx":
        a = [k for k in ALLK if (k[-1] == "K" if isinstance(k, str) else k[2] == "K")]
    elif m == "Vapx":
        a = [k for k in ALLK if (k[-1] == "V" if isinstance(k, str) else k[2] == "V")]
    elif m == "post":
        a = ["postK", "postV"]
    else:
        p = int(m[4:])
        a = [("core", p, "K"), ("core", p, "V")]
    return a, [k for k in ALLK if k not in a]


t_all = time.time()
for bi, batch in enumerate(batches):
    fn = f"{OUT}/b{bi:03d}_{CH}.npz"
    if os.path.exists(fn):
        continue
    t0 = time.time()
    b = len(batch)
    n_tok = max(len(t) for _, _, t in batch) - 1
    T = max(len(p) for _, p, _ in batch) + n_tok + 3
    torch.cuda.empty_cache()
    mk = lambda: PhysEngine(spec, model, B=b, T=T, D=D, bank_map=MAPL)  # noqa: E731
    N = Engine(spec, model, B=b, T=T, D=D)
    for q_ in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost):
        q_.zero_()
    Ge, Ga, Gc, Gs = mk(), mk(), mk(), mk()
    GM = {m: mk() for m in MIX}
    ENG = [Ge, Ga, Gc, Gs] + list(GM.values())
    seg1 = [(0, 1, 1, 1)]
    R = {n: Rig4(E, seg1, [Arm4("x=jac")], profile=PROF) for n, E in zip(["e", "a", "c", "s"] + MIX, ENG)}
    A = {n: Rig4(E, asegs, [Arm4(args.arm)], profile=PROF) for n, E in (("e", Ge), ("a", Ga), ("c", Gc))}
    plen = torch.tensor([len(p) for _, p, _ in batch], device="cuda")
    tgt = torch.zeros(b, n_tok + 1, dtype=torch.long)
    val = torch.zeros(b, n_tok, dtype=torch.bool)
    for d_, (_, p, t) in enumerate(batch):
        tgt[d_, :len(t)] = torch.tensor(t)
        val[d_, :len(t) - 1] = True
    tgt, val = tgt.cuda(), val.cuda()
    out = {c: {q: torch.zeros(b, n_tok, device="cuda") for q in ("kl", "nll", "agree", "hidf")} for c in CELLS}
    out_nat = torch.zeros(b, n_tok, device="cuda")
    dsw = np.zeros((b, n_tok), np.int32)
    with torch.no_grad():
        for d_, (u, p, _) in enumerate(batch):
            seed = stable_int(f"pv1seed|{u}") % (2 ** 31)
            N.set_s0(d_, seed)
            for E in ENG:
                E.set_s0(d_, seed)
            N.prefill(d_, torch.tensor(p), depth=D)
        Lp = int(plen.max())
        ptok = torch.zeros(b, Lp, dtype=torch.long, device="cuda")
        for d_, (_, p, _) in enumerate(batch):
            ptok[d_, :len(p)] = torch.tensor(p)
        prevs = None
        for s in range(Lp):  # identical exact same-map prefill for every engine (Ge's, copied)
            act = plen > s
            _, hsp = Ge.step(ptok[:, s], kmax=s + 1, active=act, capture=True)
            last = (plen - 1 == s)
            prevs = hsp.float() if prevs is None else torch.where(last[None, :, None], hsp.float(), prevs)
        for E in ENG[1:]:
            for x, y in ((E.Kpre, Ge.Kpre), (E.Vpre, Ge.Vpre), (E.Kpost, Ge.Kpost), (E.Vpost, Ge.Vpost), (E.Kb, Ge.Kb), (E.Vb, Ge.Vb)):
                x.copy_(y)
            E.pos.copy_(Ge.pos)
        for r in A.values():
            r.prev = prevs.clone()
        last_sw = np.full(b, -10 ** 6)
        for k in range(n_tok):
            pos = plen + k
            kmax = int(pos.max()) + 1
            ids, nxt, w = tgt[:, k], tgt[:, k + 1], val[:, k]
            if not bool(w.any()):
                break
            lpn = torch.log_softmax(N.decode(ids, capture=True)[0].float(), -1)
            res = {}

            def cell(name, rig, h, c):
                lp = torch.log_softmax(rig.readout(h, c).float(), -1)
                res[name] = (lp, h)

            # Ge: arm first (cell ae), then exact (cell ee) -> commit exact scratch
            h0, e, c = R["e"].begin(ids, pos, kmax)
            cell("ae", A["e"], A["e"].run(h0, e, pos, kmax)["final"], c)
            cell("ee", R["e"], seq(R["e"], h0, e, pos, kmax), c)
            # Ga: exact (cell ea) then arm (cell aa) -> commit the arm's own K/V
            h0a, ea_, ca = R["a"].begin(ids, pos, kmax)
            cell("ea", R["a"], seq(R["a"], h0a, ea_, pos, kmax), ca)
            ra = A["a"].run(h0a, ea_, pos, kmax)
            cell("aa", A["a"], ra["final"], ca)
            # Gc: arm (cell ac, its coda K/V written by the readout), then the exact conditional pass -> commit its core K/V
            h0c, ec, cc = R["c"].begin(ids, pos, kmax)
            rc = A["c"].run(h0c, ec, pos, kmax)
            seq(R["c"], h0c, ec, pos, kmax)
            cell("ac", A["c"], rc["final"], cc)
            # mixes and the single-position swap engine: exact hidden path on their (mixed) histories
            for m in MIX + ["s"]:
                E = GM[m] if m in GM else Gs
                h0m, em, cm = R[m].begin(ids, pos, kmax)
                cell(f"mix_{m}" if m in GM else "sw", R[m], seq(R[m], h0m, em, pos, kmax), cm)
            # commits (each engine's own scratch), then the per-position copies for the mixes / swap engine
            for E in ENG:
                E.commit()
                E.pos += 1
            for m, E in GM.items():
                fa, fe = mix_kinds(m)
                copy_pos(E, Ga, pos, fa)
                copy_pos(E, Ge, pos, fe)
            if k % args.swap == 0:
                copy_pos(Gs, Ga, pos, ALLK)
                last_sw[:] = k
            else:
                copy_pos(Gs, Ge, pos, ALLK)
            dsw[:, k] = k - last_sw
            for nm, (lp, h) in res.items():
                o = out[nm]
                o["kl"][:, k] = (lpn.exp() * (lpn - lp)).sum(-1)
                o["nll"][:, k] = -lp.gather(-1, nxt[:, None])[:, 0]
                o["agree"][:, k] = (lp.argmax(-1) == lpn.argmax(-1)).float()
                o["hidf"][:, k] = (h - res["ee"][1]).norm(dim=-1) / res["ee"][1].norm(dim=-1).clamp_min(1e-30)
            out_nat[:, k] = -lpn.gather(-1, nxt[:, None])[:, 0]
    npz = {f"{c}_{q}": v.cpu().numpy() for c, d_ in out.items() for q, v in d_.items()}
    npz.update(nat_nll=out_nat.cpu().numpy(), valid=val.cpu().numpy(), dsw=dsw, uids=np.array([u for u, _, _ in batch]),
               cells=np.array(CELLS), sec=time.time() - t0)
    np.savez_compressed(fn + ".tmp.npz", **npz)
    os.replace(fn + ".tmp.npz", fn)
    v_ = npz["valid"]
    print(f"[{bi + 1}/{len(batches)}] b={b} n={n_tok} {time.time() - t0:.0f}s " +
          " ".join(f"{c}:{npz[c + '_kl'][v_].mean():.2e}" for c in CELLS), flush=True)
    for E in ENG:
        E.close()
    del N, Ge, Ga, Gc, Gs, GM, ENG, R, A
    torch.cuda.empty_cache()
json.dump({"sec": time.time() - t_all}, open(f"{OUT}/done_{CH}.json", "w"))
print("ALLDONE", round(time.time() - t_all, 1), flush=True)
