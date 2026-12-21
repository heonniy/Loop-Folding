"""lf_v6 O1 (copy of scripts/lf_v4_recover.py, V6 split / namespace / Rig6 executors): self-recovery characterisation (paired perturbation / exact continuation under a FIXED history C).

Definition (docs/LF_V4 section 1). At a scored token with history C (the committed caches of the analysis engine G), the
reference trajectory h_0..h_D is the exact sequential same-map evaluation. For a perturbation delta at depth d,
  h~_d = h_d + delta,  h~_{d+r} = F_{d+r-1}( ... F_d(h~_d) ... )   (same token, same history C, same map)
  G(d, r, delta; C) = ||h~_{d+r} - h_{d+r}|| / ||delta||
Every variant is a separate row of G with an identical copy of C, so the reference (variant 0, delta = 0) runs in the same
batch with the same kernels; its spread over rows is the numerical floor. G < 1 is empirical recovery on sampled states,
not a contraction proof.

--hist exact   C = exact same-map history (G commits the reference pass)
--hist apx     C = the deployable arm's OWN approximate history (G commits the arm's pass, actual approximate KV)
               V6: the arm may carry '@kx=K|V|KV[:a-b]' (Rig6): its committed source-bank K/V (layers a..b) is replaced by the
               exact conditional values of the same token -> approximate history with exact last-bank K, V or both
--map full     exact full-map history (every loop its own bank)
Directions at depth d (one variant per (direction, magnitude)):
  act     actual approximation error of the deployable arm at depth d under the SAME history: xc_arm[d] - h_d
          (normalised to eps*||h_d||; 'actS' at its actual scale)
  inp     V6: error of the INPUT the arm actually evaluated at loop d: evin_arm[d] - h_d ('inpS' at its actual scale;
          for the 2-round D4 executor at d = 3 this is p3 - h3, the deployed displacement of the final lane)
  rnd     isotropic Gaussian;  tan  native update h_{d+1} - h_d;  rad  radial h_d;  orth  random orthogonal to {h_d, tan, act}
  dom     dominant one-step response direction at depth d (finite-difference power iteration on F_d, 6 iterations)
  floor   isotropic at eps 1e-3 (below BF16 resolution of the state: measures the numerical floor)
--inter   mechanism interventions applied to BOTH reference and perturbed rows during the continuation:
  none | inj<a> (input-injection scaled by a: Huginn adapter's e, Dory e) | nohist (attention sees only the token's own K/V)
--trace   record the perturbation norm after every submodule of the first continuation loop (component attribution)
Output: one npz per document batch, per analysed token: diff [b,nd,V,D+1] (||h~_k - h_k|| at every depth k >= d),
href [b,D+1] (||h_k||), cosd [b,nd,V,D+1] (cos(h~_k - h_k, delta)), kl / flip / dnll [b,nd,V] at the final readout,
dact [b,D+1] (actual arm error norms), arm_kl / ref_kl (vs native full) [b], trace dicts.
python scripts/lf_v4_recover.py --model huginn --panel nat --role fit --n_docs 8 --arm_sched 8:2+ --hist apx --tag g1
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
from loopfold import lf_v3_engine as LE  # noqa: E402
from loopfold.lf_v3_engine import PhysEngine, parse_map  # noqa: E402
from loopfold.lf_v4_engine import PhysEngine4  # noqa: E402
from loopfold.lf_v4_rig import expand4, check_map  # noqa: E402
from loopfold.lf_v6_rig import Arm6 as Arm4, Rig6 as Rig4  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--panel", required=True, choices=["nat", "sol"])
ap.add_argument("--role", default="fit")
ap.add_argument("--n_docs", type=int, default=8)
ap.add_argument("--skip_docs", type=int, default=0)
ap.add_argument("--P", type=int, default=256)
ap.add_argument("--N", type=int, default=128)
ap.add_argument("--every", type=int, default=8, help="analyse every n-th scored token")
ap.add_argument("--map", default="primary")
ap.add_argument("--arm_sched", required=True, help="deployable arm schedule (cold Jacobi under the map)")
ap.add_argument("--arm", default="jac=jac")
ap.add_argument("--hist", default="apx", choices=["exact", "apx"])
ap.add_argument("--depths", default="")
ap.add_argument("--dirs", default="act,actS,rnd,tan,rad,orth,dom,floor")
ap.add_argument("--eps", default="0.01,0.1")
ap.add_argument("--inter", default="none")
ap.add_argument("--trace", type=int, default=0)
ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"], help="fp32: smooth-map mechanism analysis (below the BF16 rounding floor)")
ap.add_argument("--bd", type=int, default=4)
ap.add_argument("--exp", default="p1")
ap.add_argument("--tag", required=True)
ap.add_argument("--xslots", type=int, default=0)
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
SPLIT = json.load(open(f"{ROOT}/configs/lf_v6/splits/docs.json"))
docs = SPLIT["roles"]["nat" if args.panel == "nat" else "gsm"][args.role][args.skip_docs:args.skip_docs + args.n_docs]
PRIMARY = {"huginn": "last", "ouro": "0_1_3_3", "dory": "last"}
MAPL = parse_map(PRIMARY[FAM] if args.map == "primary" else args.map, D, FAM)
asegs = expand4(args.arm_sched, D)
check_map(asegs, MAPL)
ARM = Arm4(args.arm)
from loopfold import lf_v2_kv as LK  # noqa: E402
DEP = [int(x) for x in args.depths.split(",")] if args.depths else ([0, 4, 8, 16, 24, 28, 31] if D == 32 else list(range(D)))
EPS = [float(x) for x in args.eps.split(",")]
VAR = [("ref", 0.0)]
for dn in args.dirs.split(","):
    if dn in ("actS", "inpS"):
        VAR.append((dn, 0.0))
    elif dn == "floor":
        VAR.append(("floor", 1e-3))
    else:
        VAR += [(dn, e) for e in EPS]
NV = len(VAR)
cfg = dict(vars(args), protocol="lf-v6-recover", revision=spec.revision, split_sha=SPLIT["roles_sha256"][:16], map_list=MAPL,
           arm_segs=asegs, variants=VAR, depths=DEP, runner_version=1)
CH = config_hash(cfg)
OUT = f"{RAW}/lf_v6/{args.exp}/{args.model}/{args.panel}_{args.role}/{args.tag}"
os.makedirs(OUT, exist_ok=True)
json.dump(cfg, open(f"{OUT}/config_{CH}.json", "w"), indent=1, sort_keys=True)
print(json.dumps({"store": OUT, "hash": CH, "variants": len(VAR), "depths": DEP}), flush=True)
from loopfold.engine import Engine, load_native  # noqa: E402

model, tok = load_native(spec, depth=D, dtype=torch.float32 if args.dtype == "fp32" else torch.bfloat16)
model.requires_grad_(False)
V.set_norm(model.model.norm.weight.float() if FAM == "ouro" else
           (model.transformer.core_block[-1].norm_4.weight.float() if FAM == "huginn" else None))

RET = None
if ARM.cs is not None and ARM.cs.prior:  # V2 'ret' prior (corrop v3 anchors), as in the rollout runner
    RET = (LK.load_ret if FAM == "ouro" else LK.load_lin)(f"{RAW}/corrop/v3/profiles/{args.model}_a.pt")
    cv = lambda t: (torch.as_tensor(t[0]).cuda().float(), t[1].cuda().float())  # noqa: E731
    RET = {"anchors": {k: cv(v) for k, v in RET["anchors"].items()}, "fallback": cv(RET["fallback"])}

# ------------------------------------------------------------------------------------------------ interventions
INTER = {"inj": None, "nohist": False}
if args.inter.startswith("inj"):
    INTER["inj"] = float(args.inter[3:])
elif args.inter == "nohist":
    INTER["nohist"] = True
_orig_attend = PhysEngine._attend


def _attend_nohist(self, q, k, v, Kh, Vh, pos, kmax, scale, win):
    if getattr(self, "_nohist", False):
        pos = torch.zeros_like(pos)  # no visible history: the lane attends only to its own current key/value
    return _orig_attend(self, q, k, v, Kh, Vh, pos, kmax, scale, win)


PhysEngine._attend = _attend_nohist

# ------------------------------------------------------------------------------------------------ submodule trace
TR = {"on": False, "rec": []}


def _hook(name):
    def f(mod, inp, out):
        if TR["on"]:
            o = out[0] if isinstance(out, tuple) else out
            TR["rec"].append((name, o.detach().float().reshape(o.shape[0], -1)))
    return f


if args.trace:
    if FAM == "huginn":
        tb = model.transformer
        tb.adapter.register_forward_hook(_hook("adapter"))
        for l, blk in enumerate(tb.core_block):
            blk.attn.proj.register_forward_hook(_hook(f"L{l}.attn"))
            blk.norm_2.register_forward_hook(_hook(f"L{l}.post_attn_res"))
            blk.mlp.register_forward_hook(_hook(f"L{l}.mlp"))
            blk.norm_4.register_forward_hook(_hook(f"L{l}.out"))
    else:
        L0 = 0 if FAM == "ouro" else model.config.n_input_layers
        Lc = model.config.num_hidden_layers if FAM == "ouro" else model.config.n_recurrent_layers
        for l in range(L0, L0 + Lc):
            ly = model.model.layers[l]
            ly.self_attn.register_forward_hook(_hook(f"L{l - L0}.attn"))
            ly.mlp.register_forward_hook(_hook(f"L{l - L0}.mlp"))
            ly.register_forward_hook(_hook(f"L{l - L0}.out"))
        model.model.norm.register_forward_hook(_hook("final_norm"))


# ------------------------------------------------------------------------------------------------ helpers
def core_call(rig, i, X, e, pos, kmax):
    """one loop at depth i for all rows (X [B,H] float) with the active interventions -> [B,H] float"""
    E = rig.E
    if INTER["inj"] is not None and e is not None:
        e = e * INTER["inj"]
    E._nohist = INTER["nohist"]
    try:
        return rig.group(i, X[None], e, pos, kmax, oracle=True)[0]
    finally:
        E._nohist = False


def trajectory(rig, h, d0, e, pos, kmax, inter=False):
    """states h_{d0}..h_D from h at depth d0 (list of [B,H]); interventions only if inter"""
    out = [h]
    for i in range(d0, D):
        if inter:
            out.append(core_call(rig, i, out[-1], e, pos, kmax))
        else:
            out.append(rig.group(i, out[-1][None], e, pos, kmax, oracle=True)[0])
    return out


def rand_like(x, gen):
    return torch.randn(x.shape, generator=gen, device=x.device, dtype=torch.float32)


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)


def doc_ids(u):
    return PD.doc_ids(tok, u, args.panel, FAM, P=args.P, N=args.N + 1)


prepared = []
for u in docs:
    p, t, _ = doc_ids(u)
    if len(t) >= 24:
        prepared.append((u, p, t))
prepared.sort(key=lambda r: len(r[2]))
batches = [prepared[i:i + args.bd] for i in range(0, len(prepared), args.bd)]
gen = torch.Generator(device="cuda").manual_seed(stable_int(f"lfv6rec|{args.tag}") % (2 ** 31))
t_all = time.time()

for bi, batch in enumerate(batches):
    fn = f"{OUT}/b{bi:03d}_{CH}.npz"
    if os.path.exists(fn):
        continue
    t0 = time.time()
    b = len(batch)
    n_tok = max(len(t) for _, _, t in batch) - 1
    T = max(len(p) for _, p, _ in batch) + n_tok + 3
    B = b * NV  # row = variant * b + doc
    torch.cuda.empty_cache()
    G = PhysEngine4(spec, model, B=B, T=T, D=D + args.xslots, bank_map=MAPL + [MAPL[-1]] * args.xslots)
    Pf = PhysEngine(spec, model, B=b, T=T, D=D, bank_map=MAPL)
    N = Engine(spec, model, B=b, T=T, D=D)
    for q_ in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost):
        q_.zero_()
    rig = Rig4(G, [(0, 1, 1, 1)], [Arm4("x=jac")])
    rig.D, rig.evin = D, [None] * D
    arig = Rig4(G, asegs, [ARM], ret=RET)
    arig.Bd = B
    arig.D, arig.evin = D, [None] * D
    plen = torch.tensor([len(p) for _, p, _ in batch], device="cuda")
    tgt = torch.zeros(b, n_tok + 1, dtype=torch.long)
    val = torch.zeros(b, n_tok, dtype=torch.bool)
    for d_, (_, p, t) in enumerate(batch):
        tgt[d_, :len(t)] = torch.tensor(t)
        val[d_, :len(t) - 1] = True
    tgt, val = tgt.cuda(), val.cuda()
    recs = []
    with torch.no_grad():
        for d_, (u, p, _) in enumerate(batch):
            seed = stable_int(f"pv1seed|{u}") % (2 ** 31)
            N.set_s0(d_, seed)
            Pf.set_s0(d_, seed)
            N.prefill(d_, torch.tensor(p), depth=D)
        Lp = int(plen.max())
        ptok = torch.zeros(b, Lp, dtype=torch.long, device="cuda")
        for d_, (_, p, _) in enumerate(batch):
            ptok[d_, :len(p)] = torch.tensor(p)
        prevs = None
        for s in range(Lp):
            act = plen > s
            _, hsp = Pf.step(ptok[:, s], kmax=s + 1, active=act, capture=True)
            last = (plen - 1 == s)
            prevs = hsp.float() if prevs is None else torch.where(last[None, :, None], hsp.float(), prevs)
        for v in range(NV):
            for d_ in range(b):
                r = v * b + d_
                if FAM == "huginn":
                    G.s0[r] = Pf.s0[d_]
                for x, y in ((G.Kpre, Pf.Kpre), (G.Vpre, Pf.Vpre), (G.Kpost, Pf.Kpost), (G.Vpost, Pf.Vpost), (G.Kb, Pf.Kb), (G.Vb, Pf.Vb)):
                    x[..., r:r + 1, :, :int(plen[d_]), :] = y[..., d_:d_ + 1, :, :int(plen[d_]), :]
        G.pos.copy_(plen.repeat(NV))
        arig.prev = prevs.repeat(1, NV, 1)
        Pf.close()
        del Pf
        for k in range(n_tok):
            pos = plen + k
            posG = pos.repeat(NV)
            kmax = int(pos.max()) + 1
            ids, nxt, w = tgt[:, k], tgt[:, k + 1], val[:, k]
            if not bool(w.any()):
                break
            lgn = N.decode(ids)
            lpn = torch.log_softmax(lgn.float(), -1)
            h0, e, c = rig.begin(ids.repeat(NV), posG, kmax)
            analyse = k % args.every == 0
            if analyse:
                ref = trajectory(rig, h0, 0, e, posG, kmax)  # [D+1] x [B,H]
                _pv = (arig.prev, arig.prev2)
                ares = arig.run_arm(h0, e, posG, kmax)  # deployable arm under the same history (scratch only)
                arig.prev, arig.prev2 = _pv  # the commit pass below re-runs the arm for this token
                xa = ares["xc"]  # [D+1,B,H]
                ev = [x if x is not None else xa[i] for i, x in enumerate(arig.evin)] + [xa[D]]
                Href = torch.stack(ref)  # [D+1,B,H]
                lpr = torch.log_softmax(rig.readout(ref[-1], c).float(), -1)
                lpa = torch.log_softmax(rig.readout(xa[-1], c).float(), -1)
                rec = {"k": k, "w": w.cpu().numpy(),
                       "href": Href[:, :b].norm(dim=-1).T.cpu().numpy(),
                       "dact": (xa[:, :b] - Href[:, :b]).norm(dim=-1).T.cpu().numpy(),
                       "floor_rows": (Href[:, b:] - Href[:, :b].repeat(1, NV - 1, 1)).norm(dim=-1).max().item() if NV > 1 else 0.0,
                       "ref_kl": (lpn.exp() * (lpn - lpr[:b])).sum(-1).cpu().numpy(),
                       "arm_kl": (lpn.exp() * (lpn - lpa[:b])).sum(-1).cpu().numpy(),
                       "arm_dnll": (-lpa[:b].gather(-1, nxt[:, None])[:, 0] + lpr[:b].gather(-1, nxt[:, None])[:, 0]).cpu().numpy()}
                diff = np.zeros((b, len(DEP), NV, D + 1), np.float32)
                cosd = np.zeros((b, len(DEP), NV, D + 1), np.float32)
                dnorm = np.zeros((b, len(DEP), NV), np.float32)
                kl = np.zeros((b, len(DEP), NV), np.float32)
                flip = np.zeros((b, len(DEP), NV), np.float32)
                dnll = np.zeros((b, len(DEP), NV), np.float32)
                traces = {}
                acos = np.zeros((b, len(DEP), 6), np.float32)  # cos(act|inp error, tan / radial / dominant-response direction)
                for di, d in enumerate(DEP):
                    hd = Href[d][:b]  # [b,H]
                    tanv = (Href[d + 1][:b] - hd) if d < D else hd
                    actv = xa[d][:b] - hd
                    inpv = ev[d][:b] - hd
                    dom = unit(rand_like(hd, gen))
                    if "dom" in args.dirs:
                        for _ in range(6):  # FD power iteration on F_d at h_d (eta = 1e-2 ||h_d||, BF16-safe)
                            eta = 1e-2 * hd.norm(dim=-1, keepdim=True)
                            Xp = torch.cat([hd + eta * dom, hd], 0)
                            Yp = rig.group(d, torch.cat([Xp, Xp[:0].new_zeros((B - 2 * b, Xp.shape[-1]))], 0)[None], e, posG, kmax, oracle=True)[0] \
                                if 2 * b <= B else None
                            dom = unit(Yp[:b] - Yp[b:2 * b]) if d < D else dom
                    cz = lambda a_, b_: torch.nn.functional.cosine_similarity(a_, b_ + 1e-30, dim=-1)  # noqa: E731
                    acos[:, di] = torch.stack([cz(actv, tanv), cz(actv, hd), cz(actv, dom), cz(inpv, tanv), cz(inpv, hd), cz(inpv, dom)], -1).cpu().numpy()
                    dl = torch.zeros(B, hd.shape[-1], device="cuda")
                    for vi, (nm, ep) in enumerate(VAR):
                        sc = ep * hd.norm(dim=-1, keepdim=True)
                        if nm == "ref":
                            v = torch.zeros_like(hd)
                        elif nm in ("inp", "inpS"):
                            v = inpv if nm == "inpS" else unit(inpv) * sc
                            v = torch.where(inpv.norm(dim=-1, keepdim=True) > 0, v, torch.zeros_like(v))
                        elif nm in ("act", "actS"):
                            v = actv if nm == "actS" else unit(actv) * sc
                            v = torch.where(actv.norm(dim=-1, keepdim=True) > 0, v, torch.zeros_like(v))
                        elif nm in ("rnd", "floor"):
                            v = unit(rand_like(hd, gen)) * sc
                        elif nm == "tan":
                            v = unit(tanv) * sc
                        elif nm == "rad":
                            v = unit(hd) * sc
                        elif nm == "orth":
                            Q = torch.stack([unit(hd), unit(tanv), unit(actv + 1e-30)], 1)  # [b,3,H]
                            Q, _ = torch.linalg.qr(Q.transpose(1, 2))
                            z = rand_like(hd, gen)
                            z = z - torch.einsum("bhk,bk->bh", Q, torch.einsum("bhk,bh->bk", Q, z))
                            v = unit(z) * sc
                        elif nm == "dom":
                            v = dom * sc
                        dl[vi * b:(vi + 1) * b] = v
                    if d == D:
                        continue
                    TR["on"] = bool(args.trace)
                    TR["rec"] = []
                    inter = INTER["inj"] is not None or INTER["nohist"]
                    base = Href[d]
                    tr_p = trajectory(rig, base + dl, d, e, posG, kmax, inter=True)  # perturbed rows (and v0 = reference)
                    TR["on"] = False
                    P_ = torch.stack(tr_p)  # [D-d+1,B,H]
                    R0 = P_[:, :b].repeat(1, NV, 1)  # reference continuation under the same intervention = variant 0
                    df = (P_ - R0)
                    nrm = df.norm(dim=-1)  # [D-d+1,B]
                    cs = torch.nn.functional.cosine_similarity(df, dl[None].expand_as(df), dim=-1)
                    lpp = torch.log_softmax(rig.readout(P_[-1], c).float(), -1)
                    lp0 = lpp[:b].repeat(NV, 1)
                    klv = (lp0.exp() * (lp0 - lpp)).sum(-1)
                    flp = (lpp.argmax(-1) != lp0.argmax(-1)).float()
                    dn = -lpp.gather(-1, nxt.repeat(NV)[:, None])[:, 0] + lp0.gather(-1, nxt.repeat(NV)[:, None])[:, 0]
                    diff[:, di, :, d:] = nrm.view(D - d + 1, NV, b).permute(2, 1, 0).cpu().numpy()
                    cosd[:, di, :, d:] = cs.view(D - d + 1, NV, b).permute(2, 1, 0).cpu().numpy()
                    dnorm[:, di] = dl.norm(dim=-1).view(NV, b).T.cpu().numpy()
                    kl[:, di] = klv.view(NV, b).T.cpu().numpy()
                    flip[:, di] = flp.view(NV, b).T.cpu().numpy()
                    dnll[:, di] = dn.view(NV, b).T.cpu().numpy()
                    if args.trace and TR["rec"]:
                        out = []
                        stop = "final_norm" if FAM == "ouro" else f"L{G.L - 1}.out"
                        for nm_, z in TR["rec"]:  # first continuation loop only
                            if z.shape[0] != B:
                                continue
                            z0 = z[:b].repeat(NV, 1)
                            out.append((nm_, (z - z0).norm(dim=-1).view(NV, b).T.cpu().numpy(), z0.norm(dim=-1)[:b].cpu().numpy()))
                            if nm_ == stop:
                                break
                        traces[d] = out
                rec.update(diff=diff, cosd=cosd, dnorm=dnorm, kl=kl, flip=flip, dnll=dnll, traces=traces, acos=acos)
                recs.append(rec)
            # commit pass: history stays identical over the variant rows
            if args.hist == "exact":
                ref = trajectory(rig, h0, 0, e, posG, kmax)
                G.commit()
            else:
                ares = arig.run_arm(h0, e, posG, kmax)
                arig.commit(ares, e, c[1])
            G.pos += 1
    torch.save({"recs": recs, "uids": [u for u, _, _ in batch], "variants": VAR, "depths": DEP, "sec": time.time() - t0},
               fn + ".tmp")
    os.replace(fn + ".tmp", fn)
    if recs:
        g = np.stack([r["diff"] for r in recs])  # [n,b,nd,V,D+1]
        dn_ = np.stack([r["dnorm"] for r in recs])
        hr = np.stack([r["href"] for r in recs])  # [n,b,D+1]
        msg = []
        for vi, (nm, ep) in enumerate(VAR[1:], 1):
            gains = []
            for di, d in enumerate(DEP):
                if d >= D:
                    continue
                with np.errstate(divide="ignore", invalid="ignore"):  # relative gain: (||dh_D||/||h_D||) / (||delta||/||h_d||)
                    gg = (g[:, :, di, vi, D] / hr[:, :, D]) / (dn_[:, :, di, vi] / hr[:, :, d])
                gains.append(np.nanmedian(gg[np.isfinite(gg)]) if np.isfinite(gg).any() else np.nan)
            msg.append(f"{nm}{ep:g}:" + ",".join(f"{x:.2f}" for x in gains))
        print(f"[{bi + 1}/{len(batches)}] b={b} n={n_tok} {time.time() - t0:.0f}s analysed={len(recs)} "
              f"floor={max(r['floor_rows'] for r in recs):.1e} relG_final(by depth) " + " ".join(msg), flush=True)
    G.close()
    del G, N, rig, arig
    torch.cuda.empty_cache()
json.dump({"sec": time.time() - t_all}, open(f"{OUT}/done_{CH}.json", "w"))
print("ALLDONE", round(time.time() - t_all, 1), flush=True)
