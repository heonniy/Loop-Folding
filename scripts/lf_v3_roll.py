"""lf_v3 own-cache teacher-forced rollouts on the PHYSICAL shared-KV engine (K0 / C1 / C3-C6 closed-loop quality).

Every arm owns an independent physical cache under the job's KV map. Prefill conventions (docs section 2):
  mapseq  (primary) the prompt is processed token by token with every loop under the map (exact native same-map
          semantics); the retained banks are the decoding history
  natx    one native chunk per prompt (every loop attends to its own K/V inside the chunk, = Dory native 'last_loop'),
          only the source depths are stored (reproducibility control)
References: N = native full-KV model (KL, hidden error vs h^full), M = native same-map model (exact sequential F under the
same map: KL / hidden error vs h^map). Outputs one atomic npz per document batch:
  kl, klm, nll, agree, agreem [A,b,n]; hid, hidm [A,b,n,D+1] relative error of committed states; nat_nll, map_nll [b,n];
  valid [b,n]; optional trace vectors (--trace).
python scripts/lf_v3_roll.py --model ouro14t --panel nat --role dev --n_docs 4 --sched 1:1/3:2 --arms 'jac=jac;sec=ps.ext.sec' --tag smoke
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
from loopfold.lf_v3_engine import PhysEngine, parse_map  # noqa: E402
from loopfold.lf_v3_rig import Arm3, Rig3, expand  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--panel", required=True, choices=["nat", "sol"])
ap.add_argument("--role", required=True)
ap.add_argument("--n_docs", type=int, required=True)
ap.add_argument("--skip_docs", type=int, default=0)
ap.add_argument("--P", type=int, default=256)
ap.add_argument("--N", type=int, default=256)
ap.add_argument("--sched", required=True)
ap.add_argument("--map", default="primary")
ap.add_argument("--prefill", default="mapseq", choices=["mapseq", "natx"])
ap.add_argument("--arms", required=True)
ap.add_argument("--bd", type=int, default=8)
ap.add_argument("--profile", default="")
ap.add_argument("--impl", default="fused", choices=["fused", "math", "gather", "triton"])
ap.add_argument("--adapt", default="", help="lf_v3_fit_bank adapter for the deployable engine (the references stay native)")
ap.add_argument("--adapt_kv", default="KV")
ap.add_argument("--trace", type=int, default=0, help="store lane x round vectors of the first --trace_docs docs every n-th token")
ap.add_argument("--trace_docs", type=int, default=4)
ap.add_argument("--trace_arms", default="0")
ap.add_argument("--exp", default="dev")
ap.add_argument("--tag", required=True)
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
SPLIT = json.load(open(f"{ROOT}/configs/lf_v3/splits/docs.json"))
docs = SPLIT["roles"]["nat" if args.panel == "nat" else "gsm"][args.role][args.skip_docs:args.skip_docs + args.n_docs]
ARMS = [Arm3(s) for s in args.arms.split(";") if s]
assert len({a.name for a in ARMS}) == len(ARMS)
segs = expand(args.sched, D)
MAPL = parse_map(args.map, D, FAM)
psha = None
PROF = {"kv": {}, "hid": {}}
for pf in [p for p in args.profile.split(",") if p]:
    q = torch.load(os.path.expandvars(pf), map_location="cpu", weights_only=False)
    for k in PROF:
        PROF[k].update(q.get(k, {}))
    psha = (psha or "") + hashlib.sha256(open(os.path.expandvars(pf), "rb").read()).hexdigest()[:16] + ","
asha = hashlib.sha256(open(os.path.expandvars(args.adapt), "rb").read()).hexdigest()[:16] if args.adapt else None
cfg = dict(vars(args), protocol="lf-v3-roll", revision=spec.revision, split_sha=SPLIT["roles_sha256"][:16], profile_sha=psha, adapt_sha=asha,
           segs=segs, map_list=MAPL, rounds=sum(s[2] for s in segs), lane_evals=sum(s[1] * s[2] for s in segs),
           oracle_arms=[a.name for a in ARMS if a.oracle], runner_version=1)
cfg.pop("dry_run")
CH = config_hash(cfg)
OUT = f"{RAW}/lf_v3/{args.exp}/{args.model}/{args.panel}_{args.role}/{args.tag}"
print(json.dumps({"store": OUT, "hash": CH, "segs": segs, "map": MAPL, "arms": [a.name for a in ARMS], "docs": len(docs)}), flush=True)
if args.dry_run:
    sys.exit(0)
os.makedirs(OUT, exist_ok=True)
json.dump(cfg, open(f"{OUT}/config_{CH}.json", "w"), indent=1, sort_keys=True)
from loopfold.engine import Engine, load_native  # noqa: E402

model, tok = load_native(spec, depth=D, dtype=torch.bfloat16)
model.requires_grad_(False)
V.set_norm(model.model.norm.weight.float() if FAM == "ouro" else
           (model.transformer.core_block[-1].norm_4.weight.float() if FAM == "huginn" else None))
ret = None
if any(a.cs is not None and a.cs.prior for a in ARMS):
    ret = (LK.load_ret if FAM == "ouro" else LK.load_lin)(f"{RAW}/corrop/v3/profiles/{args.model}_a.pt")
    cv = lambda t: (torch.as_tensor(t[0]).cuda().float(), t[1].cuda().float())  # noqa: E731
    ret = {"anchors": {k: cv(v) for k, v in ret["anchors"].items()}, "fallback": cv(ret["fallback"])}
for grp in PROF["kv"].values():
    grp["coef"] = grp["coef"].float().cuda()
PROF["hid"] = {k: v.float().cuda() for k, v in PROF["hid"].items()}
A = len(ARMS)
prepared, short = [], []
for u in docs:
    p, t, info = PD.doc_ids(tok, u, args.panel, FAM, P=args.P, N=args.N + 1)
    (prepared if len(t) >= 24 else short).append((u, p, t))
prepared.sort(key=lambda r: len(r[2]))
batches = [prepared[i:i + args.bd] for i in range(0, len(prepared), args.bd)]
TA = [int(x) for x in args.trace_arms.split(",") if x != ""]
t_all = time.time()
done_tok = 0


def copy_rows(dst, src, rows_dst, d_src, L):
    for x, y in ((dst.Kpre, src.Kpre), (dst.Vpre, src.Vpre), (dst.Kpost, src.Kpost), (dst.Vpost, src.Vpost), (dst.Kb, src.Kb), (dst.Vb, src.Vb)):
        x[..., rows_dst, :, :L, :] = y[..., d_src:d_src + 1, :, :L, :]


for bi, batch in enumerate(batches):
    fn = f"{OUT}/b{bi:03d}_{CH}.npz"
    if os.path.exists(fn):
        continue
    t0 = time.time()
    b = len(batch)
    n_tok = max(len(t) for _, _, t in batch) - 1
    T = max(len(p) for _, p, _ in batch) + n_tok + 3  # + trash slot T-1 for inactive rows
    E = N = M = rig = None
    torch.cuda.empty_cache()
    E = PhysEngine(spec, model, B=A * b, T=T, D=D, bank_map=MAPL, impl=args.impl)
    if args.adapt:
        E.load_adapter(os.path.expandvars(args.adapt), kv=args.adapt_kv)
    M = PhysEngine(spec, model, B=b, T=T, D=D, bank_map=MAPL, impl=args.impl)
    N = Engine(spec, model, B=b, T=T, D=D)
    for q_ in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost):
        q_.zero_()
    rig = Rig3(E, segs, ARMS, profile=PROF, ret=ret)
    plen = torch.tensor([len(p) for _, p, _ in batch], device="cuda")
    tgt = torch.zeros(b, n_tok + 1, dtype=torch.long)
    val = torch.zeros(b, n_tok, dtype=torch.bool)
    for d_, (_, p, t) in enumerate(batch):
        tgt[d_, :len(t)] = torch.tensor(t)
        val[d_, :len(t) - 1] = True
    tgt, val = tgt.cuda(), val.cuda()
    with torch.no_grad():
        for d_, (u, p, _) in enumerate(batch):
            seed = stable_int(f"pv1seed|{u}") % (2 ** 31)
            N.set_s0(d_, seed)
            M.set_s0(d_, seed)
            N.prefill(d_, torch.tensor(p), depth=D)
            if args.prefill == "natx":
                M.prefill(d_, torch.tensor(p))
        if args.prefill == "mapseq":  # token by token, all rows in lockstep, rows past their prompt idle (trash slot)
            Lp = int(plen.max())
            ptok = torch.zeros(b, Lp, dtype=torch.long, device="cuda")
            for d_, (_, p, _) in enumerate(batch):
                ptok[d_, :len(p)] = torch.tensor(p)
            prevs = None
            for s in range(Lp):
                act = plen > s
                _, hsp = M.step(ptok[:, s], kmax=s + 1, active=act, capture=True)
                last = (plen - 1 == s)
                prevs = hsp.float() if prevs is None else torch.where(last[None, :, None], hsp.float(), prevs)
            assert torch.equal(M.pos, plen)
        for n in range(A):
            for d_ in range(b):
                r = n * b + d_
                if FAM == "huginn":
                    E.s0[r] = M.s0[d_]
                copy_rows(E, M, slice(r, r + 1), d_, int(plen[d_]))
        E.pos.copy_(plen.repeat(A))
        if args.prefill == "mapseq":  # warm-start predictors: the last prompt token's committed same-map states
            rig.prev = prevs.repeat(1, A, 1)
        R = {k: torch.zeros(A, b, n_tok, device="cuda") for k in ("kl", "klm", "nll", "agree", "agreem")}
        R["hid"] = torch.zeros(A, b, n_tok, D + 1, device="cuda")
        R["hidm"] = torch.zeros(A, b, n_tok, D + 1, device="cuda")
        R["nat_nll"] = torch.zeros(b, n_tok, device="cuda")
        R["map_nll"] = torch.zeros(b, n_tok, device="cuda")
        R["map_kl"] = torch.zeros(b, n_tok, device="cuda")
        trc = []
        for k in range(n_tok):
            pos = plen + k
            posE = pos.repeat(A)
            kmax = int(pos.max()) + 1
            ids, nxt, w = tgt[:, k], tgt[:, k + 1], val[:, k]
            if not bool(w.any()):
                break
            lgn, hsn = N.decode(ids, capture=True)
            lgm, hsm = M.step(ids, kmax=kmax, capture=True)
            hsn, hsm = hsn.float(), hsm.float()
            lpn = torch.log_softmax(lgn, -1)
            pn = lpn.exp()
            lpm = torch.log_softmax(lgm, -1)
            h0, e, c = rig.begin(ids.repeat(A), posE, kmax)
            rig.tr = [] if args.trace and k % args.trace == 0 else None
            res = rig.run(h0, e, posE, kmax)
            lp = torch.log_softmax(rig.readout(res["final"], c), -1).view(A, b, -1)
            R["kl"][:, :, k] = (pn * (lpn - lp)).sum(-1)
            R["klm"][:, :, k] = (lpm.exp() * (lpm - lp)).sum(-1)
            R["nll"][:, :, k] = -lp.gather(-1, nxt.view(1, b, 1).expand(A, b, 1))[..., 0]
            R["agree"][:, :, k] = (lp.argmax(-1) == lpn.argmax(-1)).float()
            R["agreem"][:, :, k] = (lp.argmax(-1) == lpm.argmax(-1)).float()
            R["nat_nll"][:, k] = -lpn.gather(-1, nxt[:, None])[:, 0]
            R["map_nll"][:, k] = -lpm.gather(-1, nxt[:, None])[:, 0]
            R["map_kl"][:, k] = (pn * (lpn - lpm)).sum(-1)
            xc = res["xc"].view(D + 1, A, b, -1)
            R["hid"][:, :, k] = ((xc - hsn[:, None]).norm(dim=-1) / hsn[:, None].norm(dim=-1).clamp_min(1e-30)).permute(1, 2, 0)
            R["hidm"][:, :, k] = ((xc - hsm[:, None]).norm(dim=-1) / hsm[:, None].norm(dim=-1).clamp_min(1e-30)).permute(1, 2, 0)
            if rig.tr:
                nd = min(args.trace_docs, b)
                rows = [n * b + d_ for n in TA for d_ in range(nd)]
                st = []
                for z in rig.tr:
                    st.append({q: (z[q][:, rows].half().cpu().numpy() if z[q] is not None else None) for q in ("X", "Y", "Xn", "Z")} | {"si": z["si"], "k": z["k"], "a": z["a"]})
                trc.append({"k": k, "rounds": st, "hsn": hsn[:, :nd].half().cpu().numpy(), "hsm": hsm[:, :nd].half().cpu().numpy(),
                            "xc": xc[:, TA, :nd].half().cpu().numpy(), "w": w[:nd].cpu().numpy()})
            rig.commit(res, e, c[1])
            E.pos += 1
            done_tok += int(w.sum())
    out = {q: v.float().cpu().numpy() for q, v in R.items()}
    out["hid"] = np.clip(out["hid"], 0, 6e4).astype(np.float16)
    out["hidm"] = np.clip(out["hidm"], 0, 6e4).astype(np.float16)
    out.update(valid=val.cpu().numpy(), uids=np.array([u for u, _, _ in batch]), arms=np.array([a.name for a in ARMS]),
               nF=rig.nF, nF_oracle=rig.nF_oracle, lane_evals=rig.lane_evals, n_tok=n_tok, sec=time.time() - t0)
    np.savez_compressed(fn + ".tmp.npz", **out)
    os.replace(fn + ".tmp.npz", fn)
    if trc:
        torch.save(trc, f"{OUT}/trace_b{bi:03d}_{CH}.pt")
    v_ = out["valid"]
    assert np.isfinite(out["nat_nll"][v_]).all() and np.isfinite(out["kl"][0][v_]).all(), "non-finite reference or first arm"
    s = " ".join(f"{a.name}:{out['kl'][n][v_].mean():.2e}/{out['klm'][n][v_].mean():.2e}/{(out['nll'][n] - out['nat_nll'])[v_].mean():+.1e}" for n, a in enumerate(ARMS))
    print(f"[{bi + 1}/{len(batches)}] b={b} n={n_tok} {time.time() - t0:.0f}s mem={torch.cuda.max_memory_allocated() / 1e9:.0f}G "
          f"F/tok={rig.nF / n_tok:.2f} mapKL={out['map_kl'][v_].mean():.2e} {s}", flush=True)
    assert rig.nF == sum(x[2] for x in segs) * n_tok or not bool(val[:, -1].any()), "unexpected number of deployable F calls"
    E.close()
    M.close()
    del E, N, M, rig
    torch.cuda.empty_cache()
json.dump({"short_docs": [u for u, _, _ in short], "sec": time.time() - t_all, "tokens": done_tok}, open(f"{OUT}/done_{CH}.json", "w"))
print("ALLDONE", round(time.time() - t_all, 1), "tokens", done_tok, flush=True)
