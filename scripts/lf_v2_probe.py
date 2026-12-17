"""lf_v2 offline probes on the ACTUAL repeated-approximation trajectories (oracle / diagnostic F calls only).

A driver engine E runs one static schedule for a few arms (rows = arms x docs) exactly like lf_v2_kv.py; a probe engine Q
(rows = variants x docs) holds a copy of ONE arm's own history (--hist own) or the native history (--hist native) and
evaluates sequential suffixes from states of the current token. Q never feeds anything back into E.

--mode dir     (SR-07) at commit boundaries b: suffix from h_b + scale * v / ||v|| for real error directions v (jac, ret, ...
               commit errors P_b - h_b of every arm), their sign flip, random, radial (h_b) and native-update directions, all
               matched to rel. magnitudes --eps plus the natural magnitude. -> err norm after 1..R loops, terminal KL
--mode fork    (CW-08) at every window start a of the driver: windows of --W lanes from the ACTUAL inherited anchor, for every
               K<=Kmax and every S<=W: sequential suffix from X_S -> terminal KL vs native, and vs the suffix from the same
               anchor (local conditional KL)
--mode recfit  (CW-07) commit boundaries: responses of the terminal state to the hidden commit features; accumulates normal
               equations of the local loss and of the downstream loss (same basis, same parameter count)
"""
import argparse
import hashlib
import gc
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
from loopfold import lf_v2_kv as LK  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["dir", "fork", "recfit"])
ap.add_argument("--model", required=True)
ap.add_argument("--panel", required=True, choices=["nat", "sol"])
ap.add_argument("--role", required=True)
ap.add_argument("--n_docs", type=int, required=True)
ap.add_argument("--P", type=int, default=256)
ap.add_argument("--N", type=int, default=128)
ap.add_argument("--sched", required=True)
ap.add_argument("--warm", type=int, default=0)
ap.add_argument("--arms", required=True)
ap.add_argument("--hist", default="own", choices=["own", "native"])
ap.add_argument("--src", type=int, default=0, help="driver arm whose history / anchors the probe uses")
ap.add_argument("--bd", type=int, default=8)
ap.add_argument("--every", type=int, default=4)
ap.add_argument("--start", type=int, default=8)
ap.add_argument("--eps", default="0.01,0.03,0.1,0.3")
ap.add_argument("--W", type=int, default=8)
ap.add_argument("--Kmax", type=int, default=3)
ap.add_argument("--corr", default="jac", help="fork mode: ';'-separated corrector specs of the forked windows")
ap.add_argument("--profile", default="")
ap.add_argument("--rel", type=float, default=0.03, help="recfit: perturbation size relative to the state norm")
ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
ap.add_argument("--out", default="", help="recfit: moment file")
ap.add_argument("--exp", required=True)
ap.add_argument("--tag", required=True)
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
SPLIT = json.load(open(f"{ROOT}/configs/lf_v2/splits/docs.json"))
docs = SPLIT["roles"]["nat" if args.panel == "nat" else "gsm"][args.role][:args.n_docs]
ARMS = [LK.Arm(s) for s in args.arms.split(";") if s]
A = len(ARMS)
segs = V.expand_sched(V.parse_sched(args.sched, D), D)
CORR = [LK.CorrSpec(c) for c in args.corr.split(";")]
PROF, psha = {"kv": {}, "hid": {}, "lr": {}}, None
if args.profile:
    q = torch.load(args.profile, map_location="cpu", weights_only=False)
    psha = hashlib.sha256(open(args.profile, "rb").read()).hexdigest()[:16]
    for k in PROF:
        PROF[k].update(q.get(k, {}))
    for g in PROF["kv"].values():
        g["coef"] = g["coef"].float().cuda()
        g["mu"] = None if g.get("mu") is None else g["mu"].float().cuda()
    PROF["hid"] = {k: v.float().cuda() for k, v in PROF["hid"].items()}
cfg = dict(vars(args), protocol="lf-v2-probe", revision=spec.revision, split_sha=SPLIT["roles_sha256"][:16], profile_sha=psha, segs=segs, runner_version=1)
CH = config_hash(cfg)
OUT = f"{RAW}/lf_v2/{args.exp}/{args.model}/{args.panel}_{args.role}/{args.tag}"
os.makedirs(OUT, exist_ok=True)
json.dump(cfg, open(f"{OUT}/config_{CH}.json", "w"), indent=1, sort_keys=True)
from loopfold.engine import Engine, load_native  # noqa: E402

dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
model, tok = load_native(spec, depth=D, dtype=dt)
model.requires_grad_(False)
V.set_norm(model.model.norm.weight.float() if FAM == "ouro" else (model.transformer.core_block[-1].norm_4.weight.float() if FAM == "huginn" else None))
ret = (LK.load_ret if FAM == "ouro" else LK.load_lin)(f"{RAW}/corrop/v3/profiles/{args.model}_a.pt") if any(a.cs.prior for a in ARMS) or any(c.prior for c in CORR) else None
EPSL = [float(x) for x in args.eps.split(",")]
BND = sorted({a + S for a, W, K, S in segs if a + S < D} | ({D // 4, D // 2, 3 * D // 4} if args.mode == "dir" else set()))
MH = len(LK.HFEATS)
if args.mode == "dir":
    DIRS = [f"err_{a.name}" for a in ARMS] + ["neg_" + ARMS[0].name, "rand", "radial", "update"]
    NV = 1 + len(DIRS) * (len(EPSL) + 1)  # 0: no injection (native suffix on this history)
elif args.mode == "fork":
    NV = args.W + 1
else:
    NV = MH + 2
prepared = []
for u in docs:
    p, t, _ = PD.doc_ids(tok, u, args.panel, FAM, P=args.P, N=args.N + 1)
    if len(t) >= 24:
        prepared.append((u, p, t))
prepared.sort(key=lambda r: len(r[2]))
batches = [prepared[i:i + args.bd] for i in range(0, len(prepared), args.bd)]
acc = None
t_all = time.time()


def cp_hist(Q, src, rows, pos, upto=None):
    """copy one token (or the prefix) of src rows -> all variants of Q"""
    r = torch.arange(Q.B, device="cuda")
    sr = rows.repeat(Q.B // len(rows))
    p = pos.repeat(Q.B // len(rows))
    for x, y in ((Q.Kpre, src.Kpre), (Q.Vpre, src.Vpre), (Q.Kpost, src.Kpost), (Q.Vpost, src.Vpost)):
        if x.shape[0]:
            if upto is None:
                x[:, r, :, p] = y[:, sr, :, p]
            else:
                x[:, :, :, :upto] = y[:, sr, :, :upto]
    for x, y in ((Q.Kcore, src.Kcore), (Q.Vcore, src.Vcore)):
        if upto is None:
            x[:, :, r, :, p] = y[:, :, sr, :, p]
        else:
            x[:, :, :, :, :upto] = y[:, :, sr, :, :upto]


for bi, batch in enumerate(batches):
    fn = f"{OUT}/b{bi:03d}_{CH}.npz"
    if os.path.exists(fn) and args.mode != "recfit":
        continue
    t0, b = time.time(), len(batch)
    n_tok = max(len(t) for _, _, t in batch) - 1
    T = max(len(p) for _, p, _ in batch) + n_tok + 2
    E = N = Q = rig = g_ = q_ = x = y = None  # release the previous batch before allocating
    gc.collect()
    torch.cuda.empty_cache()
    E, N, Q = (Engine(spec, model, B=B_, T=T, D=D) for B_ in (A * b, b, NV * b))
    for g_ in (E, N, Q):
        for q_ in (g_.Kpre, g_.Vpre, g_.Kcore, g_.Vcore, g_.Kpost, g_.Vpost):
            q_.zero_()
    rig = LK.Rig(E, N, segs, ARMS, warm=bool(args.warm), profile=PROF, ret=ret, dtype=dt)
    rq = LK.Rig(Q, N, segs, [LK.Arm("x=none|stale")] * NV, dtype=dt)
    pos0 = torch.tensor([len(p) for _, p, _ in batch], device="cuda")
    tgt, val = torch.zeros(b, n_tok + 1, dtype=torch.long), torch.zeros(b, n_tok, dtype=torch.bool)
    for d_, (_, p, t) in enumerate(batch):
        tgt[d_, :len(t)] = torch.tensor(t)
        val[d_, :len(t) - 1] = True
    tgt, val = tgt.cuda(), val.cuda()
    for d_, (u, p, _) in enumerate(batch):
        N.set_s0(d_, stable_int(f"pv1seed|{u}") % (2 ** 31))
        N.prefill(d_, torch.tensor(p), depth=D)
    for g_, n_ in ((E, A), (Q, NV)):
        if FAM == "huginn":
            for r in range(g_.B):
                g_.s0[r] = N.s0[r % b]
        cp_hist(g_, N, torch.arange(b, device="cuda"), pos0, upto=int(pos0.max()))
    rows_src = torch.arange(b, device="cuda") + (args.src * b if args.hist == "own" else 0)
    src = E if args.hist == "own" else N
    rec, rk = [], []
    with torch.no_grad():
        for k in range(n_tok):
            pos = pos0 + k
            kmax = int(pos.max()) + 1
            ids, w = tgt[:, k], val[:, k]
            if not bool(w.any()):
                break
            h0n, en, cn = rig.begin(N, ids, pos, kmax)
            hsn = rig.native(N, h0n, en, cn)
            h0, e, c = rig.begin(E, ids.repeat(A), pos.repeat(A), kmax)
            rig.set_rope(c[1])
            feats = {}

            def col(a, S, hf, X):
                feats[a + S] = (hf[:, S - 1].clone(), X[S].clone())
            res = rig.run(h0, e, pos.repeat(A), kmax, nat_hs=hsn, hcol=col)
            rig.readout(E, res["final"], c)
            lgn = rig.readout(N, hsn[-1], cn)  # every token: the coda layers of the native engine keep their own K/V history
            if k >= args.start and k % args.every == 0:
                posq = pos.repeat(NV)
                _, eq, cq = rq.begin(Q, ids.repeat(NV), posq, kmax)
                lpn = torch.log_softmax(lgn, -1)
                kl = lambda lg, ref: (ref.exp() * (ref - torch.log_softmax(lg, -1).view(-1, b, ref.shape[-1]))).sum(-1)  # noqa: E731

                def suffix(x, i0, keep=0):
                    """sequential F_{i0}.. from x [NV*b,H]; returns terminal state and the first `keep` states"""
                    ks = []
                    for i in range(i0, D):
                        x = Q.core(i, x[:, None].to(Q.dtype), eq, cq[1], cq[0], cq[2])[:, 0].float()
                        if len(ks) < keep:
                            ks.append(x)
                    return x, ks
                out = {}
                if args.mode == "dir":
                    xc = res["xc"].view(D + 1, A, b, -1)
                    for bd in BND:
                        h = hsn[bd]
                        hn = h.norm(dim=-1, keepdim=True)
                        dirs = [xc[bd, n] - h for n in range(A)]
                        g = torch.Generator("cuda").manual_seed(1000 * k + bd)
                        nat_mag = [d_.norm(dim=-1, keepdim=True) for d_ in dirs]
                        rd = torch.randn(h.shape, generator=g, device="cuda")
                        dirs += [-dirs[0], rd, h, hsn[bd] - hsn[bd - 1]]
                        nat_mag += [nat_mag[0]] * 4  # controls at the first arm's natural magnitude
                        X = [h]
                        for d_, nm in zip(dirs, nat_mag):
                            u_ = d_ / d_.norm(dim=-1, keepdim=True).clamp_min(1e-30)
                            X += [h + ep * hn * u_ for ep in EPSL] + [h + nm * u_]
                        # which depth the boundary was committed at matters only for the arms' natural errors
                        xT, ks = suffix(torch.stack(X).flatten(0, 1), bd, keep=min(8, D - bd))
                        base = [z.view(NV, b, -1)[0] for z in ks]
                        er = torch.stack([(z.view(NV, b, -1) - b_[None]).norm(dim=-1) / b_.norm(dim=-1) for z, b_ in zip(ks, base)])
                        e0 = (torch.stack(X) - h[None]).norm(dim=-1) / hn[None, :, 0]
                        lg = rq.readout(Q, xT, cq)
                        l0_ = torch.log_softmax(lg.view(NV, b, -1)[0], -1)
                        pad = torch.full((8 - len(ks), NV, b), float("nan"), device="cuda")
                        out[f"err_{bd}"] = torch.cat([e0[None], er, pad])
                        out[f"kl_{bd}"] = kl(lg, l0_)
                elif args.mode == "fork":
                    xc = res["xc"].view(D + 1, A, b, -1)[:, args.src]
                    for a in sorted({s_[0] for s_ in segs}):
                        W = min(args.W, D - a)
                        seq, sks = suffix(xc[a].repeat(NV, 1), a)  # same-anchor sequential terminal
                        lz = torch.log_softmax(rq.readout(Q, seq, cq).view(NV, b, -1)[0], -1)
                        out[f"klz_{a}"] = kl(rq.readout(Q, seq, cq), lpn)[0]
                        for ci, cs in enumerate(CORR):
                            X = xc[a][None].repeat(W + 1, 1, 1)
                            prev = None
                            for kk in range(min(args.Kmax, W)):
                                # grouped lanes of the window, evaluated on variants 0..W-1 of lane-specific banks (one call per lane)
                                Y = torch.stack([Q.core(a + j, X[j].repeat(NV, 1)[:, None].to(Q.dtype), eq, cq[1], cq[0], cq[2])[:b, 0].float() for j in range(W)])
                                if cs.jac:
                                    Xn = torch.cat([X[:1], Y])
                                else:
                                    al, M = (None, None) if not cs.prior else ret["anchors"].get(a, ret["fallback"])
                                    Xn = LK.aform_update(X, Y, a, prev, al, M, cs)
                                rs = (Y - X[1:]).norm(dim=-1) / Y.norm(dim=-1)
                                prev, X = Y - X[:-1], Xn
                                ks, kz = torch.full((args.W, b), float("nan"), device="cuda"), torch.full((args.W, b), float("nan"), device="cuda")
                                # suffixes of S=1..W: start each variant at its own depth, entering the batch when the depth is reached
                                x = X[1].repeat(NV, 1).view(NV, b, -1).clone()
                                for i in range(a + 1, D):
                                    y = Q.core(i, x.flatten(0, 1)[:, None].to(Q.dtype), eq, cq[1], cq[0], cq[2])[:, 0].float().view(NV, b, -1)
                                    x = y
                                    if i + 1 <= a + W:
                                        x[i - a:] = X[i + 1 - a]  # variants with S >= i+1-a (index S-1) restart from their committed state
                                lg = rq.readout(Q, x.flatten(0, 1), cq)
                                ks[:W], kz[:W] = kl(lg, lpn)[:W], kl(lg, lz)[:W]
                                out[f"kl_{a}_{ci}_{kk + 1}"], out[f"klc_{a}_{ci}_{kk + 1}"] = ks, kz
                                out[f"res_{a}_{ci}_{kk + 1}"] = torch.cat([rs, torch.full((args.W - W, b), float("nan"), device="cuda")])
                else:
                    if acc is None:
                        acc = {m: torch.zeros(D + 1, MH + 1, MH + 1, dtype=torch.float64, device="cuda") for m in ("local", "down", "logit")}
                    r = slice(args.src * b, (args.src + 1) * b)
                    for bd in BND + [D]:
                        hf, x = feats[bd]
                        hf, x = hf[:, r], x[r]
                        tg = hsn[bd] - x
                        Z = torch.cat([hf, tg[None]]) * w[None, :, None]
                        acc["local"][bd] += torch.einsum("mbh,nbh->mn", Z.double(), Z.double())
                        if bd == D:
                            continue
                        # central scale: each feature perturbs with norm min(its own, --rel * ||x||) (first-order response, rescaled)
                        nz = Z.norm(dim=-1, keepdim=True)
                        sc = (args.rel * x.norm(dim=-1)[None, :, None] / nz.clamp_min(1e-12)).clamp(max=1.0)
                        V_ = torch.cat([x[None], x[None] + sc * Z])
                        xT, _ = suffix(V_.flatten(0, 1), bd)
                        xT = xT.view(NV, b, -1)
                        dT = ((xT[1:] - xT[:1]) / sc) * w[None, :, None]
                        dT = dT / hsn[-1].norm(dim=-1)[None, :, None]
                        acc["down"][bd] += torch.einsum("mbh,nbh->mn", dT.double(), dT.double())
                        lg = rq.readout(Q, xT.flatten(0, 1), cq).view(NV, b, -1)
                        pr = torch.softmax(lg[0], -1)
                        dl = ((lg[1:] - lg[:1]) / sc) * w[None, :, None]
                        dl = dl - (pr * dl).sum(-1, keepdim=True)  # Fisher metric of the readout: KL ~ 1/2 sum p dl^2
                        acc["logit"][bd] += torch.einsum("mbv,bv,nbv->mn", dl.double(), pr.double(), dl.double())
                if out:
                    rec.append({q_: v.half().cpu().numpy() if v.dtype == torch.float32 and not q_.startswith("kl") else v.float().cpu().numpy() for q_, v in out.items()})
                    rk.append(k)
            nat = rig.native_banks(pos)
            ref = rig.oracle_banks(res["xc"][:D], e, pos.repeat(A), kmax, res["ver"])[0] if rig.need_ref else None
            rig.commit(k, pos.repeat(A), res, e, nat=nat, ref=ref)
            cp_hist(Q, src, rows_src, pos)
    if rec:
        o = {q_: np.stack([r_[q_] for r_ in rec]) for q_ in rec[0]}
        np.savez_compressed(fn + ".tmp.npz", tok=np.array(rk), valid=val[:, rk].cpu().numpy(), uids=np.array([u for u, _, _ in batch]),
                            dirs=np.array(DIRS if args.mode == "dir" else []), eps=np.array(EPSL), bnd=np.array(BND), **o)
        os.replace(fn + ".tmp.npz", fn)
    print(f"[{bi + 1}/{len(batches)}] b={b} n={n_tok} {time.time() - t0:.0f}s mem={torch.cuda.max_memory_allocated() / 1e9:.0f}G", flush=True)
    del E, N, Q, rig, rq
    torch.cuda.empty_cache()
if args.mode == "recfit":
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({k: v.cpu() for k, v in acc.items()} | {"cfg": cfg, "feats": LK.HFEATS}, args.out)
json.dump({"sec": time.time() - t_all}, open(f"{OUT}/done_{CH}.json", "w"))
print("ALLDONE", round(time.time() - t_all, 1), flush=True)
