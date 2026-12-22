"""lf_v6 own-cache teacher-forced rollouts (V6 split, lf_v6 namespace, lf_v6_rig.Rig6 executors) on the physical KV engine.
Copy of scripts/lf_v5_roll.py with identical protocol; additions: --xslots (extra scratch slots reading the last bank, Ouro o2
arms), per-token causal features res (last actual residual ||x_D - x_{D-1}|| / ||x_{D-1}||) and enorm (||e||) for robustness bins,
--net (learned predictor module of the training gate).

Same protocol as scripts/lf_v3_roll.py (own cache per arm, same-map token-by-token 'mapseq' prefill of the deployable
engine, native full-KV reference N, native same-map full-depth reference M), with:
  --depth R     the deployable engine runs R loops with its own map over those loops (native depth-R / selected-depth
                paths; the references stay at the model's full depth). Huginn s0 is the same pinned table.
  --map         any lf_v3 map string over the deployable depth ('full', 'last', '0_1_3_3', ...)
  --sched       lf_v3 grammar or 'path:i,j,..' (selected depths); the map may only read evaluated depths (checked)
  --exec        full (all lanes, lf_v4_rig.Rig4.run) | pruned (Rig4.run_pruned: the executor lf_v4_bench times; one arm)
  panels        nat / sol (V4 split roles fit, dev, test) and nat role 'long' (composite multi-document prompts, --P 2048)
Outputs one npz per document batch: kl, klm, nll, agree, agreem [A,b,n]; hidf [A,b,n] final-state relative error vs native
full; hid / hidm [A,b,n,D+1] per committed depth (only when --depth equals the model depth); nat_nll, map_nll, map_kl [b,n];
stats (later-window secant size, live lanes).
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
from loopfold.lf_v3_engine import parse_map  # noqa: E402
from loopfold.lf_v4_engine import PhysEngine4 as PhysEngine  # noqa: E402
from loopfold.lf_v4_rig import r2_to, expand4, check_map
from loopfold.lf_v6_rig import Arm6 as Arm4, Rig6 as Rig4  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--panel", required=True, choices=["nat", "sol"])
ap.add_argument("--role", required=True)
ap.add_argument("--n_docs", type=int, required=True)
ap.add_argument("--skip_docs", type=int, default=0)
ap.add_argument("--P", type=int, default=256)
ap.add_argument("--N", type=int, default=256)
ap.add_argument("--depth", type=int, default=0)
ap.add_argument("--sched", required=True)
ap.add_argument("--map", default="primary")
ap.add_argument("--arms", required=True)
ap.add_argument("--exec", default="full", choices=["full", "pruned", "gpruned"])
ap.add_argument("--refm", type=int, default=1, help="run the same-map full-depth reference M (klm, hidm)")
ap.add_argument("--bd", type=int, default=8)
ap.add_argument("--profile", default="")
ap.add_argument("--impl", default="fused", choices=["fused", "math", "gather", "triton"])
ap.add_argument("--exp", default="p0")
ap.add_argument("--tag", required=True)
ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"], help="fp32: oracle / mechanism diagnostics only")
ap.add_argument("--xslots", type=int, default=0, help="extra scratch slots on the last bank (o2 arms)")
ap.add_argument("--net", default="", help="learned predictor checkpoint (training gate)")
ap.add_argument("--lx_gain", default="", help="'gK,gV': scale the lx(e) profile coefficients of K and V (H4 sweep)")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
DREF, FAM = spec.d_ref, spec.family
D = args.depth or DREF
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
SPLIT = json.load(open(f"{ROOT}/configs/lf_v6/splits/docs.json"))
docs = SPLIT["roles"]["nat" if args.panel == "nat" else "gsm"][args.role][args.skip_docs:args.skip_docs + args.n_docs]
ARMS = [Arm4(s) for s in args.arms.split(";") if s]
assert len({a.name for a in ARMS}) == len(ARMS)
assert args.exec == "full" or len(ARMS) == 1, "--exec (g)pruned runs one arm per job"
segs = expand4(args.sched, D)
PRIMARY = {"huginn": "last", "ouro": "0_1_3_3", "dory": "last"}  # V4 primary maps (Ouro: first two + last)
MAPL = parse_map(PRIMARY[FAM] if args.map == "primary" else args.map, D, FAM)
MAPM = parse_map(PRIMARY[FAM] if args.map == "primary" and D == DREF else (args.map if D == DREF else PRIMARY[FAM]), DREF, FAM)
check_map(segs, MAPL)
psha = None
PROF = {"kv": {}, "hid": {}, "r2": {}, "d4": {}}
for pf in [p for p in args.profile.split(",") if p]:
    q = torch.load(os.path.expandvars(pf), map_location="cpu", weights_only=False)
    for k in PROF:
        PROF[k].update(q.get(k, {}))
    psha = (psha or "") + hashlib.sha256(open(os.path.expandvars(pf), "rb").read()).hexdigest()[:16] + ","
NETSHA = hashlib.sha256(open(os.path.expandvars(args.net), "rb").read()).hexdigest()[:16] if args.net else None
cfg = dict(vars(args), net_sha=NETSHA, protocol="lf-v6-roll", revision=spec.revision, split_sha=SPLIT["roles_sha256"][:16], profile_sha=psha,
           segs=segs, map_list=MAPL, map_ref=MAPM, depth_eff=D, rounds=sum(s[2] for s in segs),
           lane_evals=sum(s[1] * s[2] for s in segs), runner_version=1,
           code_sha=hashlib.sha256(open(os.path.join(ROOT, "src/loopfold/lf_v6_rig.py"), "rb").read()).hexdigest()[:16])
cfg.pop("dry_run")
CH = config_hash(cfg)
DUMP = []
OUT = f"{RAW}/lf_v6/{args.exp}/{args.model}/{args.panel}_{args.role}/{args.tag}"
print(json.dumps({"store": OUT, "hash": CH, "segs": segs, "map": MAPL, "mapM": MAPM, "depth": D, "arms": [a.name for a in ARMS],
                  "docs": len(docs)}), flush=True)
if args.dry_run:
    sys.exit(0)
os.makedirs(OUT, exist_ok=True)
json.dump(cfg, open(f"{OUT}/config_{CH}.json", "w"), indent=1, sort_keys=True)
from loopfold.engine import Engine, load_native  # noqa: E402

model, tok = load_native(spec, depth=DREF, dtype=torch.float32 if args.dtype == "fp32" else torch.bfloat16)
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
r2_to(PROF)
A = len(ARMS)
_H = {}
NET = None
if args.net:
    from loopfold.lf_v6_net import load_net  # noqa: E402
    NET = load_net(os.path.expandvars(args.net)).cuda()


def doc_ids(u):
    if not u.startswith("long:"):
        return PD.doc_ids(tok, u, args.panel, FAM, P=args.P, N=args.N + 1)
    if not _H:
        _H.update(PD.hotpot_docs())
    text = "\n\n".join(_H[m]["text"] for m in u[5:].split("+"))
    ids = tok(text, add_special_tokens=True).input_ids
    if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
        ids = [tok.bos_token_id] + ids
    return ids[:args.P], ids[args.P:args.P + args.N + 1], {"doc_tokens": len(ids)}


prepared, short = [], []
for u in docs:
    p, t, info = doc_ids(u)
    (prepared if len(t) >= 24 and len(p) == args.P or args.panel == "sol" and len(t) >= 24 else short).append((u, p, t))
prepared.sort(key=lambda r: len(r[2]))
batches = [prepared[i:i + args.bd] for i in range(0, len(prepared), args.bd)]
t_all = time.time()
done_tok = 0


def copy_rows(dst, src, rows_dst, d_src, L):
    for x, y in ((dst.Kpre, src.Kpre), (dst.Vpre, src.Vpre), (dst.Kpost, src.Kpost), (dst.Vpost, src.Vpost)):
        x[..., rows_dst, :, :L, :] = y[..., d_src:d_src + 1, :, :L, :]
    for x, y in ((dst.Kb, src.Kb), (dst.Vb, src.Vb)):
        x[..., rows_dst, :, :L, :] = y[..., d_src:d_src + 1, :, :L, :]


for bi, batch in enumerate(batches):
    fn = f"{OUT}/b{bi:03d}_{CH}.npz"
    if os.path.exists(fn):
        continue
    t0 = time.time()
    b = len(batch)
    n_tok = max(len(t) for _, _, t in batch) - 1
    T = max(len(p) for _, p, _ in batch) + n_tok + 3
    torch.cuda.empty_cache()
    E = PhysEngine(spec, model, B=A * b, T=T, D=D + args.xslots, bank_map=MAPL + [MAPL[-1]] * args.xslots, impl=args.impl)
    Pf = PhysEngine(spec, model, B=b, T=T, D=D, bank_map=MAPL, impl=args.impl)  # same-map prefill of the deployable engine
    M = PhysEngine(spec, model, B=b, T=T, D=DREF, bank_map=MAPM, impl=args.impl) if args.refm else None
    N = Engine(spec, model, B=b, T=T, D=DREF)
    for q_ in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost):
        q_.zero_()
    rig = Rig4(E, segs, ARMS, profile=PROF, ret=ret)
    rig.D, rig.evin = D, [None] * D
    if args.lx_gain and rig._lx is not None:
        rig._lx = rig._lx * torch.tensor([float(g) for g in args.lx_gain.split(",")], device=rig._lx.device)[:, None]
    rig.net = NET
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
            for eng in (N, M, Pf):
                if eng is not None:
                    eng.set_s0(d_, seed)
            N.prefill(d_, torch.tensor(p), depth=DREF)
        Lp = int(plen.max())
        ptok = torch.zeros(b, Lp, dtype=torch.long, device="cuda")
        for d_, (_, p, _) in enumerate(batch):
            ptok[d_, :len(p)] = torch.tensor(p)
        prevs = None
        for s in range(Lp):  # same-map token-by-token prefill (deployable map, deployable depth) and reference M
            act = plen > s
            _, hsp = Pf.step(ptok[:, s], kmax=s + 1, active=act, capture=True)
            if M is not None:
                M.step(ptok[:, s], kmax=s + 1, active=act)
            last = (plen - 1 == s)
            prevs = hsp.float() if prevs is None else torch.where(last[None, :, None], hsp.float(), prevs)
        for n in range(A):
            for d_ in range(b):
                r = n * b + d_
                if FAM == "huginn":
                    E.s0[r] = Pf.s0[d_]
                copy_rows(E, Pf, slice(r, r + 1), d_, int(plen[d_]))
        E.pos.copy_(plen.repeat(A))
        rig.prev = prevs.repeat(1, A, 1)
        Pf.close()
        del Pf
        R = {k: torch.zeros(A, b, n_tok, device="cuda") for k in ("kl", "klm", "nll", "agree", "agreem", "hidf", "res")}
        R["enorm"] = torch.zeros(b, n_tok, device="cuda")
        full_d = D == DREF
        if full_d:
            R["hid"] = torch.zeros(A, b, n_tok, D + 1, device="cuda")
            R["hidm"] = torch.zeros(A, b, n_tok, D + 1, device="cuda")
        for q in ("nat_nll", "map_nll", "map_kl"):
            R[q] = torch.zeros(b, n_tok, device="cuda")
        live = 0
        for k in range(n_tok):
            pos = plen + k
            posE = pos.repeat(A)
            kmax = int(pos.max()) + 1
            ids, nxt, w = tgt[:, k], tgt[:, k + 1], val[:, k]
            if not bool(w.any()):
                break
            lgn, hsn = N.decode(ids, capture=True)
            hsn = hsn.float()
            lpn = torch.log_softmax(lgn, -1)
            pn = lpn.exp()
            if M is not None:
                lgm, hsm = M.step(ids, kmax=kmax, capture=True)
                hsm = hsm.float()
                lpm = torch.log_softmax(lgm, -1)
            h0, e, c = rig.begin(ids.repeat(A), posE, kmax)
            res = rig.run_arm(h0, e, posE, kmax, args.exec)
            live += res.get("live", 0)
            if "dump" in res:  # [D+1,A*b,H] executor states + native per-loop states, valid tokens only (offline fits)
                wm = w.bool()
                DUMP.append({"x": res["dump"].view(res["dump"].shape[0], A, b, -1)[:, 0][:, wm].half().cpu(), "nat": hsn[:, wm].half().cpu(),
                             "uid": [batch[j][0] for j in range(b) if bool(wm[j])], "k": k})
            lp = torch.log_softmax(rig.readout(res["final"], c), -1).view(A, b, -1)
            R["kl"][:, :, k] = (pn * (lpn - lp)).sum(-1)
            R["nll"][:, :, k] = -lp.gather(-1, nxt.view(1, b, 1).expand(A, b, 1))[..., 0]
            R["agree"][:, :, k] = (lp.argmax(-1) == lpn.argmax(-1)).float()
            R["nat_nll"][:, k] = -lpn.gather(-1, nxt[:, None])[:, 0]
            xc = res["xc"].view(D + 1, A, b, -1)
            R["hidf"][:, :, k] = (xc[-1] - hsn[-1][None]).norm(dim=-1) / hsn[-1][None].norm(dim=-1).clamp_min(1e-30)
            R["res"][:, :, k] = (xc[-1] - xc[-2]).norm(dim=-1) / xc[-2].norm(dim=-1).clamp_min(1e-30)
            if e is not None:
                R["enorm"][:, k] = e.float().view(A, b, -1)[0].norm(dim=-1)
            if M is not None:
                R["klm"][:, :, k] = (lpm.exp() * (lpm - lp)).sum(-1)
                R["agreem"][:, :, k] = (lp.argmax(-1) == lpm.argmax(-1)).float()
                R["map_nll"][:, k] = -lpm.gather(-1, nxt[:, None])[:, 0]
                R["map_kl"][:, k] = (pn * (lpn - lpm)).sum(-1)
            if full_d:
                R["hid"][:, :, k] = ((xc - hsn[:, None]).norm(dim=-1) / hsn[:, None].norm(dim=-1).clamp_min(1e-30)).permute(1, 2, 0)
                if M is not None:
                    R["hidm"][:, :, k] = ((xc - hsm[:, None]).norm(dim=-1) / hsm[:, None].norm(dim=-1).clamp_min(1e-30)).permute(1, 2, 0)
            rig.commit(res, e, c[1])
            E.pos += 1
            done_tok += int(w.sum())
    out = {q: v.float().cpu().numpy() for q, v in R.items()}
    for q in ("hid", "hidm"):
        if q in out:
            out[q] = np.clip(out[q], 0, 6e4).astype(np.float16)
    st = {k_: float(v_) for k_, v_ in rig.stats.items()}
    out.update(valid=val.cpu().numpy(), uids=np.array([u for u, _, _ in batch]), arms=np.array([a.name for a in ARMS]),
               nF=rig.nF, lane_evals=rig.lane_evals, live=live, n_tok=n_tok, sec=time.time() - t0, stats=json.dumps(st))
    if DUMP:
        torch.save(DUMP, fn[:-4] + "_dump.pt")
        DUMP.clear()
    np.savez_compressed(fn + ".tmp.npz", **out)
    os.replace(fn + ".tmp.npz", fn)
    v_ = out["valid"]
    assert np.isfinite(out["nat_nll"][v_]).all() and np.isfinite(out["kl"][0][v_]).all(), "non-finite reference or first arm"
    s = " ".join(f"{a.name}:{out['kl'][n][v_].mean():.2e}/{(out['nll'][n] - out['nat_nll'])[v_].mean():+.1e}" for n, a in enumerate(ARMS))
    print(f"[{bi + 1}/{len(batches)}] b={b} n={n_tok} {time.time() - t0:.0f}s mem={torch.cuda.max_memory_allocated() / 1e9:.0f}G "
          f"F/tok={rig.nF / n_tok:.2f} live/tok={live / max(n_tok, 1):.2f} mapKL={out['map_kl'][v_].mean():.2e} {s} {st if st else ''}", flush=True)
    E.close()
    if M is not None:
        M.close()
    del E, N, M, rig
    torch.cuda.empty_cache()
json.dump({"short_docs": [u for u, _, _ in short], "sec": time.time() - t_all, "tokens": done_tok}, open(f"{OUT}/done_{CH}.json", "w"))
print("ALLDONE", round(time.time() - t_all, 1), "tokens", done_tok, flush=True)
