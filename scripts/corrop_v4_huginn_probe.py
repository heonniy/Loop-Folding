"""corrop-v4 B1/B2: Huginn architecture-aware correction-direction inventory and local mechanism probes.

At teacher-forced positions t (exact native prefix KV, FP32, TF32 off) windows (a, W) are solved by Jacobi from the
constant (anchor) predictor with an EXACT native anchor h*_a. On-policy pairs of lane j (depth i = a + j), round k:
  x_k = lane input, y_k = F_i(x_k), d_k = x_{k+1} - x_k (actual applied correction), T_k = y_{k+1} - y_k  (exact,
  offline label: needs the next round's F), u = y_k - x_k, r = y_k - x^{lane j+1}_k.
For every pair the Gram matrix of a candidate direction set + T is stored (float32), so any subset's oracle projection
energy, leave-one-out / cumulative gains and fixed-coefficient (deployable) fits are computed offline. Groups:
  G0 v3 basis     d, u, r, x, x_k - x_{k-1}, y_k - y_{k-1}                                 (observable)
  G1 prelude      e_t, scaled embedding, prelude block-1 update, block-2 update             (observable, fixed per token)
  G2 adapter      W_h d (exact adapter perturbation for fixed e), W_h x, W_e e, adapter out (observable; W_h d costs a matvec)
  G3 core block   per block b=1..4 of F_i(x_k): attention branch, MLP branch, block update  (observable hooks of executed F)
  G4 history      previous-lane d, previous token final state, previous token same-depth state, previous token e
                                                                                           (causal under native prefix)
  G5 coda         previous token coda output; top-8 right singular directions of lm_head*ln_f (offline weight sketch)
  R  random       8 fixed Gaussian directions (rank-matched control)
Raw vectors (d, T, u, x, W_h d, e) are kept (fp16, raw store, not Git) for offline G6 bases / reduced-rank maps.
B2 (subsample --b2_lanes per window-round): FD centered J d, frozen-nonlinearity responses (RMSNorm scales, softmax,
SiLU gate frozen at x_k; all frozen = exact linear map M_x d), per-block branch differences, final-norm radial share.
G5 oracle (subsample --g5_lanes per window): downstream Fisher sensitivity of T, its G0+G2 projection and the residual
through depths i+1..D-1 + coda + head (centered FD at the native state) = is the unexplained part output-relevant?

python scripts/corrop_v4_huginn_probe.py --split_file configs/corrop_v3_splits/split_huginn.json --split policy \
   --n_problems 1 --npos 1 --windows 0:8,24:8 --K 4 --exp b1 --tag smoke
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import load, build_prompt, stable_int  # noqa: E402
from loopfold.c1f import UidStore, config_hash  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
C1F = json.load(open(f"{ROOT}/configs/c1f_plan.json"))
ap = argparse.ArgumentParser()
ap.add_argument("--split_file", required=True)
ap.add_argument("--split", required=True)
ap.add_argument("--n_problems", type=int, required=True)
ap.add_argument("--skip_problems", type=int, default=0)
ap.add_argument("--npos", type=int, default=2)
ap.add_argument("--windows", default="0:8,8:8,16:8,24:8,0:32")
ap.add_argument("--K", type=int, default=8)
ap.add_argument("--b2_lanes", type=int, default=2)
ap.add_argument("--g5_lanes", type=int, default=1)
ap.add_argument("--save_raw", type=int, default=1)
ap.add_argument("--exp", default="b1")
ap.add_argument("--tag", default="probe")
ap.add_argument("--shard", default="0/1")
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
MODEL = "huginn"
spec = MODELS[MODEL]
D = spec.d_ref
SF = args.split_file if os.path.isabs(args.split_file) else f"{ROOT}/{args.split_file}"
SPLIT = json.load(open(SF))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
WIN = [tuple(int(v) for v in w.split(":")) for w in args.windows.split(",")]
NAMES = (["d", "u", "r", "x", "px", "py"] + ["e", "emb", "pre1", "pre2"] + ["Whd", "Whx", "Wee", "adp"]
         + [f"b{b}_{n}" for b in range(4) for n in ("attn", "mlp", "upd")]
         + ["dprev_lane", "hD_prev", "hi_prev", "e_prev"] + ["coda_prev"] + [f"lmsv{q}" for q in range(8)]
         + [f"rand{q}" for q in range(8)])
GROUPS = {"G0": NAMES[0:6], "G1": NAMES[6:10], "G2": NAMES[10:14], "G3": NAMES[14:26], "G4": NAMES[26:30],
          "G5": NAMES[30:39], "R": NAMES[39:47]}
NV = len(NAMES)

uids = SPLIT["roles"][args.split]
by_ds = {}
for u in sorted(uids, key=lambda u: stable_int(f"{C1F['seeds']['selection']}|order|{u}")):
    by_ds.setdefault(SPLIT["meta"][u]["ds"], []).append(u)
order = []
while any(by_ds.values()):
    for d_ in sorted(by_ds):
        if by_ds.get(d_):
            order.append(by_ds[d_].pop(0))
order = order[args.skip_problems:args.n_problems]
k_sh, n_sh = map(int, args.shard.split("/"))
mine = [u for u in order if stable_int(u) % n_sh == k_sh]
cfg = {k: v for k, v in vars(args).items() if k != "shard"}
cfg.update({"protocol": "corrop-v4-huginn-probe", "revision": spec.revision, "runner_version": 1, "names": NAMES,
            "split_sha": hashlib.sha256(open(SF, "rb").read()).hexdigest()[:16]})
CH = config_hash(cfg)
sname = os.path.basename(os.path.dirname(os.path.abspath(SF))).replace("corrop_", "")
store = UidStore(f"{RAW}/corrop/v4/{sname}_{args.split}/{MODEL}/{args.exp}_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u)]
print(json.dumps({"todo": len(todo), "store": store.root, "config_hash": CH, "nv": NV}), flush=True)
json.dump(cfg, open(f"{store.root}/config_{CH}.json", "w"), indent=1, sort_keys=True)
if not todo:
    print("ALLDONE (nothing to do)")
    sys.exit(0)

from loopfold.engine import Engine, load_native  # noqa: E402

dt = torch.float32
model, tok = load_native(spec, depth=D, dtype=dt)
for p_ in model.parameters():
    p_.requires_grad_(False)
TR = model.transformer
W_ad = TR.adapter.weight.float()  # [H, 2H], input cat([h, e])
Hd = W_ad.shape[0]
W_h, W_e = W_ad[:, :Hd], W_ad[:, Hd:]
g = torch.Generator(device="cuda").manual_seed(20261209)
RAND = torch.randn(8, Hd, device="cuda", generator=g)
_, _, Vsv = torch.svd_lowrank(model.lm_head.weight.float() * TR.ln_f.weight.float()[None], q=16, niter=4)
LMSV = Vsv[:, :8].T.contiguous()  # [8, H]
items = {}
for d_ in {SPLIT["meta"][u]["ds"] for u in todo}:
    for it in load(d_):
        items[it["uid"]] = it


# ------------------------------------------------------------------------------------------- functional blocks
def rms(mod, z, name, cap, frz):
    s = torch.rsqrt(z.float().pow(2).mean(-1, keepdim=True) + mod.eps)
    if frz is not None and name in frz:
        s = frz[name]
    if cap is not None:
        cap[name] = s
    return (z.float() * s).type_as(z) * mod.weight


def hblock(blk, x, freqs, Kp, Vp, key, cap=None, frz=None, acts=None):
    """x [R,1,E]; Kp/Vp [nkv, t, hd] fixed prefix of this block/depth; own current-token K/V appended (cand mode)."""
    a = blk.attn
    R = x.shape[0]
    hh = rms(blk.norm_1, x, key + "n1", cap, frz)
    q, k, v = a.Wqkv(hh).split(a.chunks, dim=2)
    q = q.view(R, 1, a.n_head, a.head_dim)
    k = k.view(R, 1, a.n_kv_heads, a.head_dim)
    v = v.view(R, 1, a.n_kv_heads, a.head_dim)
    if a.config.qk_bias:
        qb, kb = a.qk_bias.split(1, dim=0)
        q, k = (q + qb).to(q.dtype), (k + kb).to(q.dtype)
    q, k = eng.rope(q, k, freqs_cis=freqs)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # [R, nh, 1, hd]
    K = torch.cat([Kp[None].expand(R, -1, -1, -1), k], dim=2)
    Vv = torch.cat([Vp[None].expand(R, -1, -1, -1), v], dim=2)
    s = (q @ K.transpose(-1, -2)).float() / math.sqrt(a.head_dim)
    P = torch.softmax(s, -1)
    if frz is not None and key + "P" in frz:
        P = frz[key + "P"]
    if cap is not None:
        cap[key + "P"] = P
    y = (P.to(Vv.dtype) @ Vv).transpose(1, 2).reshape(R, 1, -1)
    attn = a.proj(y)
    x2 = rms(blk.norm_2, attn + x, key + "n2", cap, frz)
    f1, f2 = blk.mlp.fc(rms(blk.norm_3, x2, key + "n3", cap, frz)).chunk(2, dim=-1)
    gte = blk.mlp.nonlin(f1)
    if frz is not None and key + "g" in frz:
        gte = frz[key + "g"]
    if cap is not None:
        cap[key + "g"] = gte
    mlp = blk.mlp.proj(gte * f2)
    out = rms(blk.norm_4, mlp + x2, key + "n4", cap, frz)
    if acts is not None:
        acts.append((attn[:, 0], mlp[:, 0], (out - x)[:, 0]))
    return out


class Pos:
    """per-position closures: F_i on R candidate states with exact native prefix [0,t) of row 0"""

    def __init__(self, t, freqs, e_t):
        self.t, self.freqs, self.e = t, freqs, e_t

    def F(self, i, X, cap=None, frz=None, acts=None):
        R = X.shape[0]
        h = TR.adapter(torch.cat([X, self.e[None].expand(R, -1)], -1))[:, None]
        for l, blk in enumerate(TR.core_block):
            h = hblock(blk, h, self.freqs, eng.Kcore[l, i, 0, :, :self.t], eng.Vcore[l, i, 0, :, :self.t], f"c{l}",
                       cap, frz, acts)
        return h[:, 0]


def freqs_at(t, R=1):
    return eng._pe(eng._dummy(1, R), torch.full((R, 1), t, dtype=torch.long, device="cuda"))


def gram(vecs, T):
    M = torch.cat([vecs, T[None]], 0).double()
    return (M @ M.T).float().cpu()


def fisher_norm(dz, lp):
    p = lp.exp()
    mu = (p * dz).sum()
    return float(((p * (dz - mu) ** 2).sum()).clamp_min(0).sqrt())


# ------------------------------------------------------------------------------------------- run
prepared, maxlen = [], 0
for u in todo:
    pi = SPLIT["positions"][u]
    sp_ = pi.get("ref_split")
    ds = SPLIT["meta"][u]["ds"]
    ref = None
    for f in sorted(glob.glob(f"{RAW}/e01/{pi['ref_tag']}/{MODEL}/d{D}/{ds}_{sp_}*.jsonl")):
        for l in open(f):
            if u in l:
                r = json.loads(l)
                if r["uid"] == u:
                    ref = r
    ids = build_prompt(tok, items[u], "huginn") + list(ref["gen_ids"])
    rng = __import__("random").Random(stable_int(f"v4probe|{u}"))
    cand = [t for t in pi["pos"] if t > 0]
    pos = sorted(rng.sample(cand, min(args.npos, len(cand))))
    prepared.append((u, ref, ids, pos))
    maxlen = max(maxlen, max(pos) + 2)
eng = Engine(spec, model, B=1, T=min(maxlen + 4, model.freqs_cis.shape[1]), D=D)
eng.rope = sys.modules[type(model).__module__].apply_rotary_emb_complex_like
t_all = time.time()
parity_done = False
for n_done, (u, ref, ids, pos) in enumerate(prepared):
    t0w = time.time()
    eng.set_s0(0, ref["seed"])
    rows, grams, raws = [], [], []
    for t in pos:
        with torch.no_grad():
            pf = eng.prefill(0, torch.tensor(ids[:t], dtype=torch.long), depth=D, capture_pos=[t - 1])
            hprev = pf["states"][:, 0].float()  # [D+1, H] native states of token t-1
            e_prev = pf["e"][0].float()
            fr = freqs_at(t)
            emb = TR.wte(torch.tensor([[ids[t]]], device="cuda")) * model.emb_scale
            xa = emb
            pre_upd = []
            for j, blk in enumerate(TR.prelude):
                xb = hblock(blk, xa, fr, eng.Kpre[j, 0, :, :t], eng.Vpre[j, 0, :, :t], f"p{j}")
                pre_upd.append((xb - xa)[0, 0])
                xa = xb
            e_t = xa[0, 0]
            P = Pos(t, fr, e_t)
            # native trajectory at t + parity vs the engine's candidate path
            hs = [eng.s0[0, t].float()]
            for i in range(D):
                hs.append(P.F(i, hs[-1][None])[0])
            if not parity_done:
                ref_eng = eng.cand_core(0, t, 0, hs[0][None], e_t)[0].float()
                par = float((ref_eng - hs[1]).norm() / hs[1].norm())
                print("parity functional-vs-engine F_0:", par, flush=True)
                assert par < 1e-4, par
                parity_done = True
            # previous token coda output (causal, native prefix)
            coda_prev = eng.cand_readout(0, t - 1, hprev[D][None])[0].float()
            lp_nat = torch.log_softmax(eng.head(eng.cand_readout(0, t, hs[D][None]))[0].float(), -1)
            Wee = e_t @ W_e.T
            fixed = {"e": e_t, "emb": emb[0, 0].float(), "pre1": pre_upd[0], "pre2": pre_upd[1], "Wee": Wee,
                     "hD_prev": hprev[D], "e_prev": e_prev, "coda_prev": coda_prev}
            for (a0, W) in WIN:
                W = min(W, D - a0)
                X = hs[a0][None].repeat(W + 1, 1)  # constant predictor from the exact anchor
                hist = []  # per round: X (inputs), Y, acts
                for k in range(1, args.K + 1):
                    Y, ACT = [], []
                    for j in range(W):
                        acts = []
                        Y.append(P.F(a0 + j, X[j][None], acts=acts)[0])
                        ACT.append(acts)
                    Y = torch.stack(Y)
                    hist.append((X.clone(), Y, ACT))
                    Xn = X.clone()
                    Xn[1:] = Y
                    X = Xn
                # pairs: lane j, round k (1-based) -> k+1
                for kk in range(len(hist) - 1):
                    Xk, Yk, Ak = hist[kk]
                    Xk1, Yk1, _ = hist[kk + 1]
                    for j in range(1, W):
                        i = a0 + j
                        x, y = Xk[j], Yk[j]
                        d = Xk1[j] - x
                        nd = float(d.norm())
                        if nd <= 1e-7 * float(x.norm()):
                            continue
                        T = Yk1[j] - y
                        uu = y - x
                        rr = y - Xk[j + 1] if j + 1 <= W else torch.zeros_like(y)
                        px = (x - hist[kk - 1][0][j]) if kk > 0 else torch.zeros_like(x)
                        py = (y - hist[kk - 1][1][j]) if kk > 0 else torch.zeros_like(y)
                        dprev = (Xk1[j - 1] - Xk[j - 1]) if j - 1 >= 1 else torch.zeros_like(x)
                        Whd, Whx = d @ W_h.T, x @ W_h.T
                        adp = Whx + Wee
                        bl = []
                        for (ab, mb, ub) in Ak[j]:
                            bl += [ab[0], mb[0], ub[0]]
                        V_ = torch.stack([d, uu, rr, x, px, py, fixed["e"], fixed["emb"], fixed["pre1"], fixed["pre2"],
                                          Whd, Whx, Wee, adp] + bl + [dprev, fixed["hD_prev"], hprev[i + 1],
                                                                      fixed["e_prev"], fixed["coda_prev"]]
                                         + list(LMSV) + list(RAND))
                        grams.append(gram(V_, T))
                        row = {"uid": u, "group": SPLIT["group"][u], "t": t, "a": a0, "W": W, "j": j, "i": i,
                               "k": kk + 1, "m": nd / float(x.norm()), "gain": float(T.norm()) / nd,
                               "cos_dT": float(torch.dot(d, T) / (nd * T.norm().clamp_min(1e-30))),
                               "dist_native": float((x - hs[i]).norm() / hs[i].norm()), "gi": len(grams) - 1}
                        if args.save_raw:
                            raws.append(torch.stack([d, T, uu, x, Whd, e_t]).half().cpu())
                            row["ri"] = len(raws) - 1
                        # ---- B2 local mechanism probes on a lane subsample
                        if args.b2_lanes and (j - 1) % max(1, (W - 1) // args.b2_lanes) == 0:
                            cap = {}
                            y0 = P.F(i, x[None], cap=cap)[0]
                            nT = float(T.norm())
                            out = {}
                            for nm, keys in (("frz_all", ("n", "P", "g")), ("free_norm", ("P", "g")),
                                             ("free_attn", ("n", "g")), ("free_gate", ("n", "P"))):
                                frz = {kk_: v_ for kk_, v_ in cap.items() if any(kk_.endswith(s_) if s_ != "n" else
                                                                                   kk_[-2] == "n" for s_ in keys)}
                                Tv = P.F(i, (x + d)[None], frz=frz)[0] - y0
                                out[nm] = float((Tv - T).norm()) / nT
                            ep = 1e-3 * float(x.norm()) / nd
                            Jd = (P.F(i, (x + ep * d)[None])[0] - P.F(i, (x - ep * d)[None])[0]) / (2 * ep)
                            out["lin_err"] = float((Jd - T).norm()) / nT
                            a1, a2 = [], []
                            P.F(i, (x + d)[None], acts=a2)
                            P.F(i, x[None], acts=a1)
                            brn = []
                            for b in range(4):
                                da_ = a2[b][0][0] - a1[b][0][0]
                                dm_ = a2[b][1][0] - a1[b][1][0]
                                brn += [float(da_.norm()) / nT, float(dm_.norm()) / nT,
                                        float(torch.dot(da_, dm_) / (da_.norm() * dm_.norm()).clamp_min(1e-30))]
                            out["branch"] = brn
                            w4 = TR.core_block[-1].norm_4.weight.float()
                            z = y0 / w4
                            out["radial_share"] = float(torch.dot(T / w4, z) / (z.norm() * (T / w4).norm()))
                            out["cos_Whd_T"] = float(torch.dot(Whd, T) / (Whd.norm() * T.norm()))
                            row["b2"] = out
                        rows.append(row)
                # ---- G5 oracle: downstream Fisher sensitivity at the native state (subsample of late pairs)
                if args.g5_lanes:
                    sel = [rw for rw in rows if rw["a"] == a0 and rw["W"] == W and rw["t"] == t and "g5" not in rw
                           and rw["i"] < D - 1]
                    sel = sel[:: max(1, len(sel) // args.g5_lanes)][:args.g5_lanes]
                    for rw in sel:
                        G = grams[rw["gi"]].double()
                        Tn = math.sqrt(float(G[-1, -1]))
                        idx = [NAMES.index(n_) for n_ in GROUPS["G0"] + GROUPS["G2"]]
                        Gv = G[idx][:, idx]
                        c = torch.linalg.lstsq(Gv + 1e-9 * torch.eye(len(idx), dtype=G.dtype) * Gv.diag().mean(),
                                               G[idx, -1:]).solution
                        rd = raws[rw["ri"]].float().cuda() if args.save_raw else None
                        if rd is None:
                            continue
                        Tv = rd[1]
                        # rebuild the explained part from stored raw vectors is impossible for all groups -> use
                        # the d/u/Whd sub-basis available in raw storage (documented approximation)
                        sub = torch.stack([rd[0], rd[2], rd[4]])
                        cs = torch.linalg.lstsq(sub.T, Tv[:, None]).solution[:, 0]
                        Te = cs @ sub
                        res = {}
                        for nm, v in (("T", Tv), ("explained_duWhd", Te), ("residual", Tv - Te)):
                            nv = float(v.norm())
                            if nv == 0:
                                continue
                            ep = 1e-3 * float(hs[rw["i"] + 1].norm()) / nv

                            def Phi(hh):
                                z_ = hh[None]
                                for i2 in range(rw["i"] + 1, D):
                                    z_ = P.F(i2, z_)
                                return eng.head(eng.cand_readout(0, t, z_))[0].float()
                            dz = (Phi(hs[rw["i"] + 1] + ep * v) - Phi(hs[rw["i"] + 1] - ep * v)) / (2 * ep)
                            res[nm] = fisher_norm(dz, lp_nat) / nv
                        res["E_G0G2"] = float((G[idx, -1:].T @ c)[0, 0] / G[-1, -1])
                        res["E_duWhd"] = float(Te.norm() ** 2 / Tv.norm() ** 2)
                        rw["g5"] = res
    m = store.write(u, rows, expected_rows=len(rows),
                    extra={"sec": round(time.time() - t0w, 2), "positions": pos, "pairs": len(rows),
                           "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    gdir = f"{store.root}/vectors"
    os.makedirs(gdir, exist_ok=True)
    torch.save({"grams": torch.stack(grams) if grams else None, "names": NAMES,
                "raw": torch.stack(raws) if raws else None}, f"{gdir}/{u.replace('/', '_')}.pt")
    print(f"  {n_done + 1}/{len(prepared)} {u} pos={pos} pairs={len(rows)} {m['sec']}s", flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
