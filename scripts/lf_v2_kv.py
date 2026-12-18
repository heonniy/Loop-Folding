"""lf_v2 Phase 1: batched own-cache teacher-forced rollouts of commit-time KV / hidden corrections (KV-00..KV-15).

Every arm (configs: 'name=<hidden>|<kv>|<corrector>;...', grammar in loopfold.lf_v2_kv) owns an independent cache; the
prompt is prefilled natively once and copied; afterwards every arm reads and writes ONLY its own history. All arms of
one process share one static schedule (so paired arms see identical batching). Outputs one atomic npz per doc batch:
  kl, nll, agree [A,b,N]; hid [A,b,N,D+1] relative committed-state error (boundary i, pre-coda) ; nat_nll [b,N];
  valid [b,N]; kverr [A,b,D,L,2,2] (sum ||err||^2, sum ||native||^2 of the COMMITTED banks, K then V)
Optional:
  --kvonly 1     KL/NLL of a native sequential token on each arm's OWN history (isolates the KV path) -> kl_kv, nll_kv
  --moments P    save channelwise moments of arm 0 (feature / target second moments; offline fitting, KV and hidden)
  --ao P         attention-output response moments (first order) of arm 0 for the KV features
  --decomp 1     stale / approximate-state / historical-map decomposition of arm 0's bank error (two oracle passes)
  --lrdump P     per-(depth, layer) feature / target samples for the low-rank fits
python scripts/lf_v2_kv.py --model ouro14t --panel nat --role dev --n_docs 16 --sched 1:1/3:2 --arms 'stale=none|stale' --tag smoke
"""
import argparse
import hashlib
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
ap.add_argument("--model", required=True)
ap.add_argument("--panel", required=True, choices=["nat", "sol"])
ap.add_argument("--role", required=True)
ap.add_argument("--n_docs", type=int, required=True)
ap.add_argument("--skip_docs", type=int, default=0)
ap.add_argument("--split", default="lf_v2", choices=["lf_v2", "csr_v1", "lf_v3", "lf_v4"])
ap.add_argument("--ns", default="lf_v2", help="raw output namespace under $LF_RAW (lf_v3 runs reuse this rollout code)")
ap.add_argument("--P", type=int, default=256)
ap.add_argument("--N", type=int, default=256)
ap.add_argument("--sched", required=True)
ap.add_argument("--warm", type=int, default=0)
ap.add_argument("--arms", required=True)
ap.add_argument("--bd", type=int, default=8, help="documents per batch")
ap.add_argument("--profile", default="")
ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
ap.add_argument("--kvonly", type=int, default=0)
ap.add_argument("--moments", default="")
ap.add_argument("--xfeats", type=int, default=0, help="moments include the projected unseen input change 'xp'")
ap.add_argument("--ao", default="")
ap.add_argument("--decomp", type=int, default=0)
ap.add_argument("--ktok", type=int, default=0, help="store the rounds used per token and window (adaptive arms)")
ap.add_argument("--traj", type=int, default=0, help="inherited / new / history decomposition at every boundary (Phase 2)")
ap.add_argument("--trace", type=int, default=0, help="lane x round propagation trace on every <n>-th scored token (Phase 3)")
ap.add_argument("--lrdump", default="")
ap.add_argument("--lrfeats", default="s1,cp,xd")
ap.add_argument("--reftgt", type=int, default=0, help="also store G(committed input) as a second moment target")
ap.add_argument("--exp", default="p1")
ap.add_argument("--tag", required=True)
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
SPLIT = json.load(open(f"{ROOT}/configs/{args.split}/splits/docs.json"))
docs = SPLIT["roles"]["nat" if args.panel == "nat" else "gsm"][args.role][args.skip_docs:args.skip_docs + args.n_docs]
ARMS = [LK.Arm(s) for s in args.arms.split(";") if s]
assert len({a.name for a in ARMS}) == len(ARMS)
segs = LK.expand(args.sched, D)
assert segs[0][0] == 0 or not (args.traj or args.ao or args.lrdump or args.decomp or args.trace), "diagnostics need every loop"
psha = None
PROF = {"kv": {}, "hid": {}, "lr": {}}
for pf in [p for p in args.profile.split(",") if p]:
    q = torch.load(pf, map_location="cpu", weights_only=False)
    for k in PROF:
        PROF[k].update(q.get(k, {}))
    psha = (psha or "") + hashlib.sha256(open(pf, "rb").read()).hexdigest()[:16] + ","
cfg = dict(vars(args), protocol="lf-v2-kv", revision=spec.revision, split_sha=SPLIT["roles_sha256"][:16], profile_sha=psha,
           segs=segs, rounds=sum(s[2] for s in segs), lane_evals=sum(s[1] * s[2] for s in segs),
           oracle_arms=[a.name for a in ARMS if a.oracle], runner_version=1)
cfg.pop("dry_run")
if args.ns == "lf_v2":  # keep the config hashes of every earlier lf_v2 run
    cfg.pop("ns")
CH = config_hash(cfg)
OUT = f"{RAW}/{args.ns}/{args.exp}/{args.model}/{args.panel}_{args.role}/{args.tag}"
print(json.dumps({"store": OUT, "hash": CH, "segs": segs, "arms": [a.name for a in ARMS], "docs": len(docs)}), flush=True)
if args.dry_run:
    sys.exit(0)
os.makedirs(OUT, exist_ok=True)
json.dump(cfg, open(f"{OUT}/config_{CH}.json", "w"), indent=1, sort_keys=True)
from loopfold.engine import Engine, load_native  # noqa: E402

dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
model, tok = load_native(spec, depth=D, dtype=dt)
model.requires_grad_(False)
V.set_norm(model.model.norm.weight.float() if FAM == "ouro" else
           (model.transformer.core_block[-1].norm_4.weight.float() if FAM == "huginn" else None))
ret = (LK.load_ret if FAM == "ouro" else LK.load_lin)(f"{RAW}/corrop/v3/profiles/{args.model}_a.pt") if any(a.cs.prior for a in ARMS) else None
for grp in PROF["kv"].values():
    grp["coef"] = grp["coef"].float().cuda()
    grp["mu"] = None if grp.get("mu") is None else grp["mu"].float().cuda()
PROF["hid"] = {k: v.float().cuda() for k, v in PROF["hid"].items()}
for grp in PROF["lr"].values():
    grp["maps"] = {k: (u.float().cuda(), w.float().cuda()) for k, (u, w) in grp["maps"].items()}
A = len(ARMS)
prepared, short = [], []
for u in docs:
    p, t, info = PD.doc_ids(tok, u, args.panel, FAM, P=args.P, N=args.N + 1)
    (prepared if len(t) >= 24 else short).append((u, p, t))
prepared.sort(key=lambda r: len(r[2]))  # batch by target length (metrics are masked per document)
batches = [prepared[i:i + args.bd] for i in range(0, len(prepared), args.bd)]
KF = (LK.KFEATS, LK.KFEATS_X, LK.KFEATS_F)[args.xfeats]
MF, MH = len(KF), len(LK.HFEATS)
acc = {"kv": None, "hid": None, "ao": None, "dec": None}
lrd = []
NQ = 2 if args.reftgt else 1
t_all = time.time()
done_tok = 0
for bi, batch in enumerate(batches):
    fn = f"{OUT}/b{bi:03d}_{CH}.npz"
    if os.path.exists(fn) and not (args.moments or args.ao or args.lrdump or args.decomp):
        continue
    t0 = time.time()
    b = len(batch)
    n_tok = max(len(t) for _, _, t in batch) - 1
    T = max(len(p) for _, p, _ in batch) + n_tok + 2  # finished documents keep stepping (masked), so size by the longest prompt
    E = N = rig = tap = eng_ = q_ = None  # release the previous batch before allocating
    torch.cuda.empty_cache()
    E = Engine(spec, model, B=A * b, T=T, D=D)
    N = Engine(spec, model, B=b, T=T, D=D)
    for eng_ in (E, N):  # masked slots still enter 0 * value: recycled memory may hold NaN, so clear the buffers
        for q_ in (eng_.Kpre, eng_.Vpre, eng_.Kcore, eng_.Vcore, eng_.Kpost, eng_.Vpost):
            q_.zero_()
    rig = LK.Rig(E, N, segs, ARMS, warm=bool(args.warm), profile=PROF, ret=ret, dtype=dt)
    tap = LK.QueryTap(N) if args.ao else None
    pos0 = torch.tensor([len(p) for _, p, _ in batch], device="cuda")
    tgt = torch.zeros(b, n_tok + 1, dtype=torch.long)
    val = torch.zeros(b, n_tok, dtype=torch.bool)
    for d_, (_, p, t) in enumerate(batch):
        tgt[d_, :len(t)] = torch.tensor(t)
        val[d_, :len(t) - 1] = True
    tgt, val = tgt.cuda(), val.cuda()
    for d_, (u, p, _) in enumerate(batch):
        seed = stable_int(f"pv1seed|{u}") % (2 ** 31)
        N.set_s0(d_, seed)
        N.prefill(d_, torch.tensor(p), depth=D)
        for n in range(A):
            r = n * b + d_
            if FAM == "huginn":
                E.s0[r] = N.s0[d_]
            for x, y in ((E.Kpre, N.Kpre), (E.Vpre, N.Vpre), (E.Kpost, N.Kpost), (E.Vpost, N.Vpost)):
                x[:, r, :, :len(p)] = y[:, d_, :, :len(p)]
            E.Kcore[:, :, r, :, :len(p)] = N.Kcore[:, :, d_, :, :len(p)]
            E.Vcore[:, :, r, :, :len(p)] = N.Vcore[:, :, d_, :, :len(p)]
    R = {k: torch.zeros(A, b, n_tok, device="cuda") for k in ("kl", "nll", "agree", "kl_kv", "nll_kv")}
    R["hid"] = torch.zeros(A, b, n_tok, D + 1, device="cuda")
    if args.traj:
        R["traj"] = torch.zeros(A, b, n_tok, D + 1, 10, device="cuda")
    R["nat_nll"] = torch.zeros(b, n_tok, device="cuda")
    kverr = torch.zeros(A, b, D, rig.L, 2, 2, device="cuda", dtype=torch.float64)
    geo = torch.zeros(b, n_tok, D, 3, device="cuda")  # arm 0: ||d||/||x^c||, cos(d, round secant), cos(d, span2)
    kused, trc = torch.zeros(len(segs), A, b, device="cuda"), []
    if args.ktok:
        R["ktok"] = torch.zeros(A, b, n_tok, len(segs), device="cuda")
    hist = None
    if args.ao:  # feature history of arm 0 for the attention-output objective
        C = rig.kch
        hist = torch.zeros(MF + 1, 2, D, rig.L, b, E.nkv, n_tok, E.hd, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        for k in range(n_tok):
            pos, posE = pos0 + k, (pos0 + k).repeat(A)
            kmax = int(pos.max()) + 1
            ids, nxt, w = tgt[:, k], tgt[:, k + 1], val[:, k]
            if not bool(w.any()):
                break
            h0n, en, cn = rig.begin(N, ids, pos, kmax)
            if tap:
                tap.on, tap.q = True, []
            hsn = rig.native(N, h0n, en, cn)
            if tap:
                tap.on = False
            lpn = torch.log_softmax(rig.readout(N, hsn[-1], cn), -1)
            pn = lpn.exp()
            h0, e, c = rig.begin(E, ids.repeat(A), posE, kmax)
            rig.set_rope(c[1])

            def met(lg):
                lp = torch.log_softmax(lg, -1).view(A, b, -1)
                return ((pn * (lpn - lp)).sum(-1), -lp.gather(-1, nxt.view(1, b, 1).expand(A, b, 1))[..., 0],
                        (lp.argmax(-1) == lpn.argmax(-1)).float())
            if args.kvonly:  # native sequential token on the rows' own history (banks of this token are rewritten below)
                x = rig.native(E, h0, e, c)[-1]
                R["kl_kv"][:, :, k], R["nll_kv"][:, :, k], _ = met(rig.readout(E, x, c))
            col = None
            if args.moments:
                def col(a, S, hf, X):  # hidden moments of arm 0: features vs (native - Jacobi/raw committed state)
                    if acc["hid"] is None:
                        acc["hid"] = torch.zeros(D + 1, E.H, MH + 2, MH + 2, dtype=torch.float64, device="cuda")
                    r = rig.sl(0)
                    for j in range(1, S + 1):
                        acc["hid"][a + j] += LK.moments(hf[:, j - 1, r], (hsn[a + j] - X[j, r])[None], w=w)
            rig.tr = [] if args.trace and k % args.trace == 0 else None
            res = rig.run(h0, e, posE, kmax, nat_hs=hsn, hcol=col)
            kused += rig.kused.view(len(segs), A, b) * w[None, None]
            if args.ktok:
                R["ktok"][:, :, k] = rig.kused.view(len(segs), A, b).permute(1, 2, 0)
            if rig.tr:
                trc.append((k, [(si_, kr, z.view(z.shape[0], z.shape[1], A, b).half().cpu().numpy()) for si_, kr, z in rig.tr]))
            R["kl"][:, :, k], R["nll"][:, :, k], R["agree"][:, :, k] = met(rig.readout(E, res["final"], c))
            R["nat_nll"][:, k] = -lpn.gather(-1, nxt[:, None])[:, 0]
            R["hid"][:, :, k] = ((res["xc"].view(D + 1, A, b, -1) - hsn[:, None]).norm(dim=-1) / hsn[:, None].norm(dim=-1).clamp_min(1e-30)).permute(1, 2, 0)
            nat = rig.native_banks(pos)
            ref = nin = None
            if rig.need_ref or args.reftgt or args.decomp:
                ref, _ = rig.oracle_banks(res["xc"][:D], e, posE, kmax, res["ver"])
            if rig.need_nin or args.decomp:
                nin, _ = rig.oracle_banks(hsn[:D].repeat(1, A, 1), e, posE, kmax, res["ver"])
            if args.kvonly and ref is None and nin is None:
                pass  # the schedule rewrote every bank of this token already
            if args.traj:
                R["traj"][:, :, k] = rig.decompose(res, hsn, e, c, posE).view(D + 1, A, b, 10).permute(1, 2, 0, 3)
            kf = rig.kfeats(res["ver"], res["xc"], e, max(args.xfeats, rig.need_xp))
            com = rig.commit(k, posE, res, e, nat=nat, ref=ref, nin=nin, kf=kf)
            wd = w.double()
            er = (com.view(2, D, rig.L, A, b, -1) - nat[:, :, :, None]).double().pow(2).sum(-1)
            kverr[..., 0] += er.permute(3, 4, 1, 2, 0) * wd[None, :, None, None, None]
            kverr[..., 1] += (nat.double().pow(2).sum(-1).permute(3, 1, 2, 0) * wd[:, None, None, None])[None]
            r0 = rig.sl(0)
            for i in range(D):
                v = res["ver"][i]
                d_ = res["xc"][i][r0] - v[-1][0][r0]
                geo[:, k, i, 0] = d_.norm(dim=-1) / res["xc"][i][r0].norm(dim=-1).clamp_min(1e-30)
                if len(v) > 1:
                    v1 = v[-1][0][r0] - v[-2][0][r0]
                    geo[:, k, i, 1] = torch.nan_to_num((d_ * v1).sum(-1) / (d_.norm(dim=-1) * v1.norm(dim=-1)))
            B0, F = kf
            if args.moments:
                Fm = torch.stack([F[q][:, :, :, r0] for q in KF])
                Tm = torch.stack([nat - B0[:, :, :, r0]] + ([ref[:, :, :, r0] - B0[:, :, :, r0]] if args.reftgt else []))
                if segs[0][0]:  # skipped loops have no bank to correct
                    Fm[:, :, :segs[0][0]] = 0
                    Tm[:, :, :segs[0][0]] = 0
                acc["kv"] = LK.moments(Fm, Tm, acc["kv"], w=w)
            if args.decomp:
                b0 = B0[:, :, :, r0]
                z = torch.stack([ref[:, :, :, r0] - b0, nin[:, :, :, r0] - ref[:, :, :, r0], nat - nin[:, :, :, r0], nat]).double()
                z = z * wd[None, None, None, None, :, None]
                G = torch.einsum("awdlbc,ewdlbc->wdlae", z, z)
                acc["dec"] = G if acc["dec"] is None else acc["dec"] + G
            if args.lrdump:
                ph = []
                b0_ = B0[:, :, :, r0]
                for nm in args.lrfeats.split(","):
                    if nm != "xd":
                        ph.append(F[nm][:, :, :, r0])
                xd = torch.stack([res["xc"][i][r0] - res["ver"][i][-1][0][r0] for i in range(D)])
                lrd.append({"F": torch.stack(ph).half().cpu() if ph else None, "xd": xd.half().cpu(), "T": (nat - b0_).half().cpu(), "w": w.cpu()})
            if args.ao:
                Tn = nat - B0[:, :, :, r0]
                Fm = torch.cat([torch.stack([F[q][:, :, :, r0] for q in KF]), Tn[None]])  # [M+1,2,D,L,b,C]
                if acc["ao"] is None:
                    acc["ao"] = torch.zeros(D, rig.L, 2 * (MF + 1), 2 * (MF + 1), dtype=torch.float64, device="cuda")
                if k >= 8 and k % 2 == 0:  # response of the NATIVE query of this token to earlier scored tokens' banks
                    lay = [bk.attn.proj for bk in model.transformer.core_block] if FAM == "huginn" else [l_.self_attn.o_proj for l_ in model.model.layers]
                    for i in range(D):
                        for l_ in range(rig.L):
                            q_ = tap.q[i * rig.L + l_]
                            idx = pos0[:, None] + torch.arange(k, device="cuda")[None]
                            kmx = int(pos.max())
                            Kh = N.Kcore[l_, i, :, :, :kmx].float()
                            Vh = N.Vcore[l_, i, :, :, :kmx].float()
                            sc = q_.shape[-1] ** -0.5
                            lg = torch.einsum("bhd,bhtd->bht", q_, Kh) * sc
                            msk = torch.arange(kmx, device="cuda")[None] < pos[:, None]
                            at = torch.softmax(lg.masked_fill(~msk[:, None], -1e30), -1)
                            o = torch.einsum("bht,bhtd->bhd", at, Vh)
                            ai = at.gather(2, idx[:, None].expand(-1, at.shape[1], -1))  # attention on scored tokens
                            Vi = Vh.gather(2, idx[:, None, :, None].expand(-1, Vh.shape[1], -1, Vh.shape[3]))
                            dK = hist[:, 0, i, l_, :, :, :k].float()
                            dV = hist[:, 1, i, l_, :, :, :k].float()
                            dz = torch.einsum("bhd,mbhtd->mbht", q_, dK) * sc
                            OK = torch.einsum("bht,mbht,bhtd->mbhd", ai, dz, Vi) - torch.einsum("bht,mbht->mbh", ai, dz)[..., None] * o[None]
                            OV = torch.einsum("bht,mbhtd->mbhd", ai, dV)
                            Z = torch.cat([OK, OV]).flatten(-2)  # [2(M+1),b,H]
                            Z = torch.nn.functional.linear(Z, lay[l_].weight.float()).double() * wd[None, :, None]
                            acc["ao"][i, l_] += torch.einsum("mbh,nbh->mn", Z, Z)
                kk = torch.stack([rig.rot(Fm[m, 0].unflatten(-1, (E.nkv, E.hd)), rows=r0) for m in range(MF + 1)])
                hist[:, 0, :, :, :, :, k] = kk.bfloat16()
                hist[:, 1, :, :, :, :, k] = Fm[:, 1].unflatten(-1, (E.nkv, E.hd)).bfloat16()
            done_tok += int(w.sum())
    out = {q: v.float().cpu().numpy() for q, v in R.items() if args.kvonly or not q.endswith("_kv")}
    out["kused"] = kused.cpu().numpy()
    if trc:
        keys = sorted({(si_, kr) for _, t_ in trc for si_, kr, _ in t_})
        out["trace_tok"] = np.array([k_ for k_, _ in trc])
        for si_, kr in keys:
            out[f"trace_{si_}_{kr}"] = np.stack([next(z for x_, y_, z in t_ if (x_, y_) == (si_, kr)) for _, t_ in trc])  # [tok,stat,W,A,b]
    out["kl"] = out["kl"].astype(np.float32)
    out["hid"] = out["hid"].astype(np.float16) if FAM == "huginn" else out["hid"]
    out.update(valid=val.cpu().numpy(), kverr=kverr.cpu().numpy(), geo=geo.cpu().numpy().astype(np.float16), uids=np.array([u for u, _, _ in batch]),
               arms=np.array([a.name for a in ARMS]), nF=rig.nF, nF_oracle=rig.nF_oracle, n_tok=n_tok, sec=time.time() - t0)
    np.savez_compressed(fn + ".tmp.npz", **out)
    os.replace(fn + ".tmp.npz", fn)
    v_ = out["valid"]
    assert np.isfinite(out["nat_nll"][v_]).all() and np.isfinite(out["kl"][0][v_]).all(), "non-finite reference or first arm"
    s = " ".join(f"{a.name}:{out['kl'][n][v_].mean():.2e}/{(out['nll'][n] - out['nat_nll'])[v_].mean():+.1e}" for n, a in enumerate(ARMS))
    print(f"[{bi + 1}/{len(batches)}] b={b} n={n_tok} {time.time() - t0:.0f}s mem={torch.cuda.max_memory_allocated() / 1e9:.0f}G F/tok={rig.nF / n_tok:.2f} {s}", flush=True)
    assert rig.nF == sum(x[2] for x in segs) * n_tok or not bool(val[:, -1].any()), "unexpected number of deployable F calls"
    del E, N, rig, hist
    torch.cuda.empty_cache()
for k, pth in (("kv", args.moments), ("ao", args.ao)):
    if pth:
        os.makedirs(os.path.dirname(pth), exist_ok=True)
        torch.save({"S": acc[k].cpu(), "S_hid": None if acc["hid"] is None else acc["hid"].cpu(), "cfg": cfg, "n": done_tok, "feats": KF}, pth)
if args.decomp:
    torch.save({"G": acc["dec"].cpu(), "cfg": cfg}, f"{OUT}/decomp_{CH}.pt")
if args.lrdump:
    torch.save({"d": lrd, "cfg": cfg}, args.lrdump)
json.dump({"short_docs": [u for u, _, _ in short], "sec": time.time() - t_all, "tokens": done_tok}, open(f"{OUT}/done_{CH}.json", "w"))
print("ALLDONE", round(time.time() - t_all, 1), "tokens", done_tok, flush=True)
