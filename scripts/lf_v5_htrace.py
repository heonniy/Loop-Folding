"""lf_v5 Q1/Q2/Q4a: Huginn injection geometry, trajectory attraction, late output sensitivity and multi-start lane traces.

Fixed history C per analysed token (same-map exact history, or the deployable arm's own approximate history), Huginn map
'last' (every loop is the same function G_e(h; C) = core(adapter([h; e]); C), adapter affine: W_h h + W_e e (+ b)).
All rows of one token share C; each row is a separate full trajectory (one grouped call per loop, all rows).

T rows  (e-mode, start) for e-mode in EMODES, start in {s0, s0b, pf}; 32 loops from depth 0 under that e-mode
        e-modes  orig | x0 | x0.5 | x2 (scaled e) | prevn (previous token's e of the same document, rescaled to ||e||:
                 a real prelude vector of the right norm but the wrong token) | rot (isotropic direction, ||e||)
        starts   s0 (pinned native start), s0b (independent draw of the same s0 distribution: the s0 table entry of the
                 previous position), pf (the previous token's committed final state: the 'warm start' predictor)
        Same history and same e-mode for every start, so start-pairs measure ATTRACTION / re-joining of trajectories
        (||h^a_k - h^b_k|| over k) under each e-mode, without a synthetic delta; e-mode drift vs the original reference
        measures damage (final KL vs native, ||h_32^mode - h_32||).
L rows  late sensitivity (orig e): at depth d in LDEP the state is replaced by h_d + delta (isotropic, eps ||h_d||)
        and continued to depth 32 -> propagated error Delta_32 and its final KL; plus the matched control
        h_32 + (isotropic, ||Delta_32||) read out directly (same norm, random direction: is the propagated error more or
        less output-sensitive than a random error of equal size?).
dup     a duplicate (orig, s0) row: numerical floor of the trajectory comparison.
Geometry of the reference trajectory (orig, s0): per depth i, norms of W_h h_i, W_e e, b, adapter output; cosines of the
native update u_i = h_{i+1} - h_i and of the remaining error r_i = h_i - h_32 with e, W_e e, W_h h_i, h_i, W_e e_prev (other
token) and an isotropic direction; explained energy of u_i in span{W_e e} and span{e}. (Vectors compared are all in the
H-dim residual stream of the core: state h, prelude e and the adapter output share coordinates; W_e e is the adapter-space
image. The comparison of states with adapter-space vectors is a coordinate comparison, reported as such.)
Saved per analysed token (every --every): curves, cosines, KLs; and every --save_every analysed token the fp16 trajectories
of the orig-e rows (3 starts) for offline lane-information analysis.
python scripts/lf_v5_htrace.py --role fit --panel nat --n_docs 8 --hist exact --dtype fp32 --tag q1x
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
ap.add_argument("--model", default="huginn")
ap.add_argument("--panel", required=True, choices=["nat", "sol"])
ap.add_argument("--role", default="fit")
ap.add_argument("--n_docs", type=int, default=8)
ap.add_argument("--skip_docs", type=int, default=0)
ap.add_argument("--P", type=int, default=256)
ap.add_argument("--N", type=int, default=128)
ap.add_argument("--every", type=int, default=8)
ap.add_argument("--save_every", type=int, default=2, help="save fp16 trajectories every n-th analysed token")
ap.add_argument("--hist", default="exact", choices=["exact", "apx"])
ap.add_argument("--arm_sched", default="s22/1:1+", help="deployable arm for --hist apx (Huginn r10 serial, map last)")
ap.add_argument("--emodes", default="orig,x0,x0.5,x2,prevn,rot")
ap.add_argument("--save_modes", default="orig", help="e-modes whose trajectories (all starts) are saved in fp16")
ap.add_argument("--ldep", default="8,16,24,28,31")
ap.add_argument("--leps", type=float, default=0.05)
ap.add_argument("--dtype", default="fp32", choices=["bf16", "fp32"])
ap.add_argument("--bd", type=int, default=2)
ap.add_argument("--exp", default="q1")
ap.add_argument("--tag", required=True)
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
assert FAM == "huginn"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
SPLIT = json.load(open(f"{ROOT}/configs/lf_v5/splits/docs.json"))
docs = SPLIT["roles"]["nat" if args.panel == "nat" else "gsm"][args.role][args.skip_docs:args.skip_docs + args.n_docs]
MAPL = parse_map("last", D, FAM)
asegs = expand4(args.arm_sched, D)
check_map(asegs, MAPL)
EM = args.emodes.split(",")
assert EM[0] == "orig"
STARTS = ["s0", "s0b", "pf"]
LDEP = [int(x) for x in args.ldep.split(",")]
ROWS = [("T", m, s, None) for m in EM for s in STARTS] + [("L", "orig", "s0", d) for d in LDEP] + [("dup", "orig", "s0", None)]
NR = len(ROWS)
RI = {(k, m, s, d): i for i, (k, m, s, d) in enumerate(ROWS)}
cfg = dict(vars(args), protocol="lf-v5-htrace", revision=spec.revision, split_sha=SPLIT["roles_sha256"][:16], rows=ROWS,
           arm_segs=asegs, runner_version=2)
CH = config_hash(cfg)
OUT = f"{RAW}/lf_v5/{args.exp}/{args.model}/{args.panel}_{args.role}/{args.tag}"
os.makedirs(OUT, exist_ok=True)
json.dump(cfg, open(f"{OUT}/config_{CH}.json", "w"), indent=1, sort_keys=True)
print(json.dumps({"store": OUT, "hash": CH, "rows": NR}), flush=True)
from loopfold.engine import Engine, load_native  # noqa: E402

model, tok = load_native(spec, depth=D, dtype=torch.float32 if args.dtype == "fp32" else torch.bfloat16)
model.requires_grad_(False)
V.set_norm(model.transformer.core_block[-1].norm_4.weight.float())
Wad = model.transformer.adapter.weight.float()  # [H, 2H] acting on [h; e]
H = Wad.shape[0]
Wh, We = Wad[:, :H], Wad[:, H:]
bad = model.transformer.adapter.bias
bad = None if bad is None else bad.float()
sv_h = torch.linalg.svdvals(Wh).cpu().numpy()
sv_e = torch.linalg.svdvals(We).cpu().numpy()
np.savez(f"{OUT}/adapter_{CH}.npz", sv_h=sv_h, sv_e=sv_e, bias_norm=0.0 if bad is None else float(bad.norm()),
         fro_h=float(Wh.norm()), fro_e=float(We.norm()))
print(f"adapter: ||W_h||2={sv_h[0]:.3f} fro={float(Wh.norm()):.1f} | ||W_e||2={sv_e[0]:.3f} fro={float(We.norm()):.1f} | "
      f"bias={'none' if bad is None else f'{float(bad.norm()):.3f}'}", flush=True)


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)


def cos(a, b):
    return (unit(a) * unit(b)).sum(-1)


def kl(lp_ref, lp):
    return (lp_ref.exp() * (lp_ref - lp)).sum(-1)


def doc_ids(u):
    return PD.doc_ids(tok, u, args.panel, FAM, P=args.P, N=args.N + 1)


prepared = []
for u in docs:
    p, t, _ = doc_ids(u)
    if len(t) >= 24:
        prepared.append((u, p, t))
prepared.sort(key=lambda r: len(r[2]))
batches = [prepared[i:i + args.bd] for i in range(0, len(prepared), args.bd)]
gen = torch.Generator(device="cuda").manual_seed(stable_int(f"lfv5ht|{args.tag}") % (2 ** 31))
t_all = time.time()

for bi, batch in enumerate(batches):
    fn = f"{OUT}/b{bi:03d}_{CH}.pt"
    if os.path.exists(fn):
        continue
    t0 = time.time()
    b = len(batch)
    n_tok = max(len(t) for _, _, t in batch) - 1
    T = max(len(p) for _, p, _ in batch) + n_tok + 3
    B = b * NR  # row = rowtype * b + doc
    torch.cuda.empty_cache()
    G = PhysEngine(spec, model, B=B, T=T, D=D, bank_map=MAPL)
    Pf = PhysEngine(spec, model, B=b, T=T, D=D, bank_map=MAPL)
    N = Engine(spec, model, B=b, T=T, D=D)
    for q_ in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost):
        q_.zero_()
    rig = Rig4(G, [(0, 1, 1, 1)], [Arm4("x=jac")])
    arig = Rig4(G, asegs, [Arm4("x=jac")])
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
        for v in range(NR):
            for d_ in range(b):
                r = v * b + d_
                G.s0[r] = Pf.s0[d_]
                for x, y in ((G.Kpre, Pf.Kpre), (G.Vpre, Pf.Vpre), (G.Kpost, Pf.Kpost), (G.Vpost, Pf.Vpost), (G.Kb, Pf.Kb), (G.Vb, Pf.Vb)):
                    x[..., r:r + 1, :, :int(plen[d_]), :] = y[..., d_:d_ + 1, :, :int(plen[d_]), :]
        G.pos.copy_(plen.repeat(NR))
        prev_final = prevs[D].clone()  # [b,H] previous token's committed final state
        arig.prev = prevs.repeat(1, NR, 1)
        Pf.close()
        del Pf
        e_prev = None
        na = 0
        for k in range(n_tok):
            pos = plen + k
            posG = pos.repeat(NR)
            kmax = int(pos.max()) + 1
            ids, nxt, w = tgt[:, k], tgt[:, k + 1], val[:, k]
            if not bool(w.any()):
                break
            lgn = N.decode(ids)
            lpn = torch.log_softmax(lgn.float(), -1)
            h0, e, c = rig.begin(ids.repeat(NR), posG, kmax)  # e [B,1,H] (row-replicated)
            e1 = e[:b, 0].float()  # [b,H]
            analyse = k % args.every == 0 and e_prev is not None
            if analyse:
                # ---- per-row e and start
                en = e1.norm(dim=-1, keepdim=True)
                emode = {"orig": e1, "prevn": unit(e_prev) * en, "rot": unit(torch.randn(e1.shape, generator=gen, device="cuda")) * en}
                for m in EM:
                    if m.startswith("x"):
                        emode[m] = e1 * float(m[1:])
                s0 = h0[:b]
                s0b = G.s0[torch.arange(b, device="cuda"), pos - 1].float()
                st = {"s0": s0, "s0b": s0b, "pf": prev_final}
                X = torch.zeros(B, H, device="cuda")
                Er = torch.zeros(B, 1, H, device="cuda")
                for i_, (kd, m, s_, d) in enumerate(ROWS):
                    X[i_ * b:(i_ + 1) * b] = st[s_]
                    Er[i_ * b:(i_ + 1) * b, 0] = emode[m]
                Er = Er.to(e.dtype)
                ref = RI[("T", "orig", "s0", None)]
                rs = slice(ref * b, (ref + 1) * b)
                traj = [X.clone()]
                Lrows = [(RI[("L", "orig", "s0", d)], d) for d in LDEP]
                delt = {}
                for i in range(D):
                    for (ri, d) in Lrows:
                        if d == i:
                            hd = X[rs]
                            dl = unit(torch.randn(hd.shape, generator=gen, device="cuda")) * args.leps * hd.norm(dim=-1, keepdim=True)
                            delt[d] = dl
                            X[ri * b:(ri + 1) * b] = hd + dl
                    X = rig.group(i, X[None], Er, posG, kmax, oracle=True)[0]
                    traj.append(X.clone())
                Tr = torch.stack(traj)  # [D+1,B,H]
                Tv = Tr.view(D + 1, NR, b, H)
                hr = Tv[:, ref]  # [D+1,b,H] reference (orig, s0)
                # ---- readouts of final states (all rows) + direct-final controls for the L rows
                lpf = torch.log_softmax(rig.readout(Tr[-1], c).float(), -1).view(NR, b, -1)
                lpr = lpf[ref]
                rec = {"k": k, "w": w.cpu().numpy(), "href": hr.norm(dim=-1).T.cpu().numpy()}
                rec["kl_nat"] = {f"{m}|{s_}": kl(lpn, lpf[RI[('T', m, s_, None)]]).cpu().numpy() for m in EM for s_ in STARTS}
                rec["kl_ref"] = {f"{m}|{s_}": kl(lpr, lpf[RI[('T', m, s_, None)]]).cpu().numpy() for m in EM for s_ in STARTS}
                rec["top1_ref"] = {f"{m}|{s_}": (lpf[RI[('T', m, s_, None)]].argmax(-1) == lpr.argmax(-1)).float().cpu().numpy()
                                   for m in EM for s_ in STARTS}
                # attraction curves: distance between starts under the same e-mode, and drift from the orig reference
                att, drift = {}, {}
                for m in EM:
                    a0 = Tv[:, RI[("T", m, "s0", None)]]
                    for s_ in ("s0b", "pf"):
                        att[f"{m}|{s_}"] = ((Tv[:, RI[("T", m, s_, None)]] - a0).norm(dim=-1) / a0.norm(dim=-1).clamp_min(1e-30)).T.cpu().numpy()
                    drift[m] = ((a0 - hr).norm(dim=-1) / hr.norm(dim=-1).clamp_min(1e-30)).T.cpu().numpy()
                rec["att"], rec["drift"] = att, drift
                dup = RI[("dup", "orig", "s0", None)]
                rec["floor"] = ((Tv[:, dup] - hr).norm(dim=-1) / hr.norm(dim=-1).clamp_min(1e-30)).max().item()
                # late sensitivity
                late = {}
                ctl = []
                for (ri, d) in Lrows:
                    dlt = Tv[-1, ri] - hr[-1]  # propagated error at depth D
                    ctl.append(hr[-1] + unit(torch.randn(dlt.shape, generator=gen, device="cuda")) * dlt.norm(dim=-1, keepdim=True))
                # direct-final controls: readout in chunks of the row width (the readout attends the coda cache of row r)
                lpc = []
                for j_, (ri, d) in enumerate(Lrows):
                    Z = Tr[-1].clone()
                    Z[ri * b:(ri + 1) * b] = ctl[j_]
                    lpc.append(torch.log_softmax(rig.readout(Z, c).float(), -1).view(NR, b, -1)[ri])
                for j_, (ri, d) in enumerate(Lrows):
                    dlt = Tv[-1, ri] - hr[-1]
                    late[d] = {"g": (dlt.norm(dim=-1) / delt[d].norm(dim=-1)).cpu().numpy(),
                               "g_rel": ((dlt.norm(dim=-1) / hr[-1].norm(dim=-1)) / (delt[d].norm(dim=-1) / hr[d].norm(dim=-1))).cpu().numpy(),
                               "kl_prop": kl(lpr, lpf[ri]).cpu().numpy(), "kl_rand": kl(lpr, lpc[j_]).cpu().numpy(),
                               "flip_prop": (lpf[ri].argmax(-1) != lpr.argmax(-1)).float().cpu().numpy(),
                               "flip_rand": (lpc[j_].argmax(-1) != lpr.argmax(-1)).float().cpu().numpy(),
                               "cos_delta": cos(dlt, delt[d]).cpu().numpy(),
                               "cos_u_last": cos(dlt, hr[-1] - hr[-2]).cpu().numpy(),
                               "rel": (dlt.norm(dim=-1) / hr[-1].norm(dim=-1)).cpu().numpy()}
                rec["late"] = late
                # geometry of the reference trajectory
                ae = e1 @ We.T  # [b,H]
                aep = e_prev @ We.T
                rnd = torch.randn(e1.shape, generator=gen, device="cuda")
                geo = {k_: np.zeros((b, D + 1), np.float32) for k_ in
                       ("n_Whh", "n_Wee", "n_ad", "n_h", "cos_Whh_Wee",
                        "u_e", "u_Wee", "u_Whh", "u_h", "u_Weep", "u_rnd", "Eu_Wee", "Eu_e",
                        "r_e", "r_Wee", "r_Whh", "r_rnd", "r_Weep", "rem_Wee", "rem_e", "rem_u")}
                geo["n_Wee"][:] = ae.norm(dim=-1)[:, None].cpu().numpy()
                for i in range(D + 1):
                    hi = hr[i]
                    ah = hi @ Wh.T
                    ad = ah + ae + (0 if bad is None else bad)
                    geo["n_Whh"][:, i] = ah.norm(dim=-1).cpu().numpy()
                    geo["n_ad"][:, i] = ad.norm(dim=-1).cpu().numpy()
                    geo["n_h"][:, i] = hi.norm(dim=-1).cpu().numpy()
                    geo["cos_Whh_Wee"][:, i] = cos(ah, ae).cpu().numpy()
                    ri_ = hi - hr[-1]  # remaining error of a depth-i truncation
                    for nm, vv in (("e", e1), ("Wee", ae), ("Whh", ah), ("rnd", rnd), ("Weep", aep)):
                        geo[f"r_{nm}"][:, i] = cos(ri_, vv).cpu().numpy()
                    if i < D:
                        u = hr[i + 1] - hi
                        for nm, vv in (("e", e1), ("Wee", ae), ("Whh", ah), ("h", hi), ("Weep", aep), ("rnd", rnd)):
                            geo[f"u_{nm}"][:, i] = cos(u, vv).cpu().numpy()
                        geo["Eu_Wee"][:, i] = (cos(u, ae) ** 2).cpu().numpy()
                        geo["Eu_e"][:, i] = (cos(u, e1) ** 2).cpu().numpy()
                        # error removal of one loop on the r10-like truncation error, signed along W_e e, e, and the update
                        rem = (hi - hr[-1]) - (hr[i + 1] - hr[-1])  # = -u (same trajectory): kept as a consistency check
                        geo["rem_Wee"][:, i] = cos(rem, ae).cpu().numpy()
                        geo["rem_e"][:, i] = cos(rem, e1).cpu().numpy()
                        geo["rem_u"][:, i] = cos(rem, -u).cpu().numpy()
                rec["geo"] = geo
                if na % args.save_every == 0:
                    sv = torch.stack([Tv[:, RI[("T", "orig", s_, None)]] for s_ in STARTS])  # [3,D+1,b,H]
                    rec["traj16"] = sv.half().cpu()
                    rec["trajm16"] = {m: torch.stack([Tv[:, RI[("T", m, s_, None)]] for s_ in STARTS]).half().cpu()
                                      for m in args.save_modes.split(",") if m != "orig" and m in EM}
                    rec["e16"] = e1.half().cpu()
                    rec["lpn_top"] = lpn.topk(64, -1)  # native top-64 (values, ids) for offline KL proxies
                    rec["lpn_top"] = (rec["lpn_top"].values.cpu(), rec["lpn_top"].indices.cpu())
                recs.append(rec)
                na += 1
            e_prev = e1.clone()
            # commit pass (history identical across rows). The readout of the committed final state writes this position's
            # coda K/V (Huginn coda attends its own cache): without it later readouts would see an empty coda history.
            if args.hist == "exact":
                X = h0
                for i in range(D):
                    X = rig.group(i, X[None], e, posG, kmax, oracle=True)[0]
                G.commit()
                fin = X
            else:
                ares = arig.run(h0, e, posG, kmax)
                arig.commit(ares, e, c[1])
                fin = ares["final"]
            rig.readout(fin, c)
            prev_final = fin[:b].clone()
            G.pos += 1
    torch.save({"recs": recs, "uids": [u for u, _, _ in batch], "rows": ROWS, "sec": time.time() - t0}, fn + ".tmp")
    os.replace(fn + ".tmp", fn)
    if recs:
        def med(key, sub):
            x = np.concatenate([r[key][sub].reshape(-1, r[key][sub].shape[-1]) if r[key][sub].ndim > 1 else r[key][sub][:, None] for r in recs])
            return x
        a = {m: np.median(np.concatenate([r["att"][f"{m}|s0b"] for r in recs]), 0) for m in EM}
        kln = {m: np.mean(np.concatenate([r["kl_nat"][f"{m}|s0"] for r in recs])) for m in EM}
        msg = " ".join(f"{m}:att8={a[m][8]:.2f},att16={a[m][16]:.3f},att32={a[m][32]:.3f},KLnat={kln[m]:.2e}" for m in EM)
        lt = " ".join(f"d{d}:g={np.median(np.concatenate([r['late'][d]['g_rel'] for r in recs])):.2f}"
                      f"/klP={np.mean(np.concatenate([r['late'][d]['kl_prop'] for r in recs])):.1e}"
                      f"/klR={np.mean(np.concatenate([r['late'][d]['kl_rand'] for r in recs])):.1e}" for d in LDEP)
        print(f"[{bi + 1}/{len(batches)}] b={b} n={n_tok} {time.time() - t0:.0f}s analysed={len(recs)} floor={max(r['floor'] for r in recs):.1e} "
              f"{msg} | late {lt}", flush=True)
    G.close()
    del G, N, rig, arig
    torch.cuda.empty_cache()
json.dump({"sec": time.time() - t_all}, open(f"{OUT}/done_{CH}.json", "w"))
print("ALLDONE", round(time.time() - t_all, 1), flush=True)
