"""policy-v1 P5 timing: actual H200 BF16 whole-step decode latency of frozen correctors and ONLINE policies
(additive copy of scripts/corrop_v5_benchmark.py; v5 docstring below).

policy-v1 additions
  * batched Broyden multisecant replica (bro_msec_0_m<mem>: AForm over BroydenOp(A0=0)) with masked, static-shape
    per-lane secant memory (reset per window like the reference method objects; observe() skips |s| < 1e-12 rows);
    parity vs the reference Method on real windows ('kernel_parity_max_rel') and end-to-end body parity.
  * --cost_Ws: measured cost table C(W, B, ctx): grouped core call (graph / eager), corrector update per method (eager,
    Broyden with filled memory), policy feature reduction + host sync, prelude and coda/head.
  * items 'name=pol:<policy_v1 spec>[#f]|method|kv' : ONLINE policy executed with BATCH-SHARED actions (the decision of
    a round uses the max over the batch of the per-lane observables, so all sequences take the same K/S/W; one host
    sync per round). Timed eager only (data-dependent control flow is not CUDA-graph capturable); reported next to
    the same-engine eager and graph timings of static items. Per-sequence divergent actions (compaction / padding)
    are NOT implemented -> no throughput claim for them. Realised actions (mean rounds, K/S histogram) are reported.
python scripts/policy_v1_benchmark.py --model huginn --out r.json --items 'w8K4=8:4+|bro_msec_0_m4;t=pol:tol:v=d,agg=prefix,tau=0.03,W=8,kmax=8,fb=k|jac'

Original corrop-v5 docstring: corrop-v5 V5 timing (additive copy of corrop_v4_benchmark.py). v5 changes: items 'name=body|method[|policy[|tcorr]]';
the timed token step INCLUDES the actual per-token cache commit work of the v5 engine: the bank-map copies of the
finished token (corrop_v5.share_copies; this engine keeps a full per-loop buffer, so a shared bank is realized as a
copy - logical vs physical memory are reported separately, a compressed physical layout is NOT implemented) and the
Ouro terminal-bank candidate (lkv<r>: low-rank delta -> pre-RoPE dK/dV + RoPE + bank write; l0: layer-0 re-projection).
No additional backbone F call is made for the no-refresh paths (asserted via the per-item core-call counter).
Original v4 docstring:

corrop-v4 V5: actual H200 BF16 decode latency of v4 item bodies with the ACTUAL fitted operators (no proxy
coefficients) and the whole decode step (prelude / embedding + recurrent body + coda / final norm + LM head).

* Bodies use the corrop_v4 grammar ([f]<core>[^L][^R|^K], '@path', 'nat'); schedules follow
  corrop_v4.run_schedule_off exactly (absolute anchor depth, sliding commit, warm start of retained lanes).
* Operators are batched, CUDA-graph-capturable replicas of the profile ops actually used in the replays
  (corrop_v3 AFormV3 with q=None/lam=1 over WhdOp / LinBasisOp / AnchorOp / RetractOp / ScaledOp / DepthMaskOp).
  The replica is checked against the reference Method.update on real windows (two rounds, B=1): 'kernel_parity'.
  The batched body is also checked end-to-end against corrop_v4.run_body on B=1 ('body_parity', bf16 noise level).
* KV sharing policies change memory, not the per-token compute of this engine (every depth reads one bank per layer;
  a shared bank is a pointer, not a copy): latency is reported once per body; memory per policy is analytic
  (corrop_v4.kv_banks_stored x bytes per (layer, loop) bank) and the full-KV OOM points are recorded.
* --fuse_refresh NAMES: for '^K' items whose first schedule segment is W=1,K=1, the KV-only refresh of depth D-1 is
  deferred to the NEXT token and fused with that token's first call as a 2-lane grouped call (no extra serial call).
  Values are identical to '^K' (the refreshed depth-(D-1) K/V of token t is first read by token t+1 at depth D-1,
  after its first call). COST PROXY: the timed grouped call reads banks (a, a+1) instead of (a, D-1); same shapes and
  bytes for weight-tied loops. A real implementation needs a bank-index list in the group context.

python scripts/corrop_v4_benchmark.py --model huginn --out r.json \
   --items 'nat=nat|jac;t8=16:1/8:2^8|jac;t8w=16:1/8:2^8|v4:whd' --profile P.pt
"""
import argparse
import time
import hashlib
import json
import os
import statistics as st
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.engine import Engine, load_native  # noqa: E402
from loopfold.data import load  # noqa: E402
from loopfold import corrop as C  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402
from loopfold import corrop_v4 as V4  # noqa: E402
from loopfold import corrop_v5 as V5  # noqa: E402
from loopfold import policy_v1 as PV  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--Bs", default="1,4,16")
ap.add_argument("--ctxs", default="512,2048,4096")
ap.add_argument("--items", required=True, help="'name=body|method;...'")
ap.add_argument("--profile", default="")
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--warm", type=int, default=16)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--lkv_profile", default="")
ap.add_argument("--coef", default="", help="json {item_name: {coef: {...}}} for risk-policy items")
ap.add_argument("--dep", default="", help="json {item_name: [g_i]} for depth-aware tolerance items")
ap.add_argument("--cost_Ws", default="", help="cost table: grouped-call and corrector-update latency per W")
ap.add_argument("--cost_methods", default="jac")
ap.add_argument("--fuse_refresh", default="", help="item names whose ^K refresh is deferred+fused (cost proxy)")
args = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
PROFILE, PROF_SHA = None, None
if args.profile:
    PROFILE, shas = {"ops": {}}, []
    for pf in args.profile.split(","):
        P_ = torch.load(pf, map_location="cpu")
        for k_, v_ in P_.get("ops", {}).items():
            PROFILE["ops"].setdefault(k_, v_)
        shas.append(hashlib.sha256(open(pf, "rb").read()).hexdigest()[:16])
    PROF_SHA = ",".join(shas)
model, tok = load_native(spec, depth=D, dtype=torch.bfloat16)
for p_ in model.parameters():
    p_.requires_grad_(False)
if FAM == "ouro":
    V.set_norm(model.model.norm.weight.float())
elif FAM == "huginn":
    V.set_norm(model.transformer.core_block[-1].norm_4.weight.float())
else:
    V.set_norm(None)
V4.set_adapter(model, FAM)
txt = "\n\n".join(x["question"] for x in load("mmlupro")[:200])
CTX_IDS = tok(txt, add_special_tokens=False).input_ids
EPS = C.EPS

COEFJ = json.load(open(args.coef)) if args.coef else {}
DEPJ = json.load(open(args.dep)) if args.dep else {}
POLB = {}
ITEMS = []
for part in args.items.split(";"):
    if part.strip():
        nm, rest = part.split("=", 1)
        fs = rest.split("|")
        body, meth = fs[0], fs[1]
        pol = fs[2] if len(fs) > 2 else "full"
        tcv = fs[3] if len(fs) > 3 else "stale"
        V5.bank_map(pol, D)
        assert tcv in ("stale", "l0") or tcv.startswith("lkv"), tcv
        if body.startswith("pol:"):
            psp = body[4:]
            first = psp.endswith("#f")
            psp = psp[:-2] if first else psp
            POLB[nm] = (psp, DEPJ.get(nm), COEFJ.get(nm, {}).get("coef"))
            PV.make_policy(*POLB[nm])
            ITEMS.append((nm, ("pol", nm, first), meth, pol, tcv))
        else:
            ITEMS.append((nm, V4.parse_body(body, D), meth, pol, tcv))
LKV = torch.load(args.lkv_profile, map_location="cpu") if args.lkv_profile else None
FUSE = set(x for x in args.fuse_refresh.split(",") if x)
for nm_, b_, _, _, _ in ITEMS:
    if isinstance(b_, tuple):
        continue
    if nm_ in FUSE:
        assert b_.kind == "sched" and b_.refresh == "K" and not b_.first, nm_
        a0, W0, K0, S0 = V.expand_sched(b_.sp, D - b_.tail)[0]
        assert (W0, K0) == (1, 1), (nm_, "fused refresh needs a W=1,K=1 first segment")


# --------------------------------------------------------------------------------------- batched operator replicas
def _n(v):
    return v.norm(dim=-1, keepdim=True)


def _dot(a, b):
    return (a * b).sum(-1, keepdim=True)


class BOp:
    """batched A_i(d) for one window anchor a (AnchorOp / DepthMaskOp resolved statically). Tensors [B,H] fp32."""

    def __init__(self, op, a, dev):
        self.op, self.a, self.dev = op, a, dev
        self.gain = None
        if V.NORM["on"]:
            self.gain = V._gain(V.NORM["g"].to(dev))
        Wh = V4.ADAPTER["Wh"]
        self.Wh = None if Wh is None else Wh.to(dev)
        self.cache = {}

    def _coef(self, op, attr):
        k = (id(op), attr)
        if k not in self.cache:
            self.cache[k] = torch.as_tensor(getattr(op, attr), dtype=torch.float32).to(self.dev)
        return self.cache[k]

    def __call__(self, op, i, j, d, x, y, r, p):
        if isinstance(op, C.ZeroOp):
            return torch.zeros_like(d)
        if isinstance(op, C.AnchorOp):
            return self(op.map.get(self.a, op.fallback), i, j, d, x, y, r, p)
        if isinstance(op, V.DepthMaskOp):
            return self(op.inner, i, j, d, x, y, r, p) if op.lo <= i < op.hi else torch.zeros_like(d)
        if isinstance(op, V.ScaledOp):
            return op.lam * self(op.inner, i, j, d, x, y, r, p)
        if isinstance(op, V.RetractOp):
            lin = self(op.inner, i, j, d, x, y, r, p)
            if self.gain is None:
                return lin
            z = y + lin
            rms = lambda v: ((v / self.gain) ** 2).mean(-1, keepdim=True).sqrt()  # noqa: E731
            return z * (rms(y) / rms(z).clamp_min(1e-30)) - y
        if isinstance(op, V.LinBasisOp):
            cand = {"u": y - x, "r": r, "x": x, "p": p}
            Q = []
            for s in op.slots:
                v = cand[s]
                if v is None:
                    Q.append(torch.zeros_like(x))
                    continue
                w = v.clone()
                for q in Q:
                    w = w - _dot(w, q) * q
                nw = _n(w)
                ok = nw > 1e-6 * (_n(v) + EPS)
                Q.append(torch.where(ok, w / nw.clamp_min(1e-30), torch.zeros_like(w)))
            E = torch.stack(Q, 1)  # [B,m,H]
            c = torch.einsum("bmh,bh->bm", E, d)
            c2 = c @ self._coef(op, "M")[i].T
            return self._coef(op, "alpha")[i] * d + torch.einsum("bm,bmh->bh", c2, E)
        if isinstance(op, V4.WhdOp):
            coef = self._coef(op, "coef")[min(i, op.coef.shape[0] - 1)]  # [nm,F]
            m = _n(d) / _n(x).clamp_min(1e-30)
            mb = torch.zeros_like(m, dtype=torch.long)
            for c_ in op.mcuts:
                mb = mb + (m >= c_).long()
            cf = coef[mb[:, 0]]  # [B,F]
            out = torch.zeros_like(d)
            for fi, f in enumerate(op.feats):
                if f == "d":
                    out = out + cf[:, fi:fi + 1] * d
                elif f == "Whd":
                    out = out + cf[:, fi:fi + 1] * (d.to(self.Wh.dtype) @ self.Wh.T).float()
                elif f == "Pu":
                    u = y - x
                    uu = _dot(u, u)
                    out = out + cf[:, fi:fi + 1] * torch.where(uu > 0, u * _dot(u, d) / uu.clamp_min(1e-300),
                                                                 torch.zeros_like(u))
            return out
        raise NotImplementedError(f"no batched replica for {type(op).__name__}")


class BMethod:
    """batched AFormV3 (q=None, lam=1, block=None) / corrop 'jac'. update(X [W+1,B,H], Y [W,B,H]) -> X_new"""

    def __init__(self, name, a, W, dev):
        m = V4.make_method(name, PROFILE)
        self.ref = m
        if isinstance(m, C.AForm) and isinstance(m.op, C.ZeroOp):
            self.op = None
        else:
            assert isinstance(m, V.AFormV3), f"{name}: {type(m).__name__}"
            assert m.q is None and not m.block, f"{name}: q/block not replicated"
            self.op = m.op
        self.lam = 1.0 if self.op is None else float(m.lam)  # v5: damped propagation (A scaled by lam)
        self.a, self.W = a, W
        self.B = None if self.op is None else BOp(self.op, a, dev)
        self.prev = None

    def start(self):
        self.prev = None

    def update(self, X, Y):
        if self.op is None:
            return torch.cat([X[:1], Y])
        R = Y - X[1:]
        d = torch.zeros_like(X[0])
        outs = []
        for j in range(self.W):
            if j == 0:
                Ad = torch.zeros_like(d)
            else:
                Ad = self.B(self.op, self.a + j, j, d, X[j], Y[j], R[j], None if self.prev is None else self.prev[j])
                ok = (_n(d) > 0) & torch.isfinite(Ad).all(-1, keepdim=True)
                Ad = torch.where(ok, Ad, torch.zeros_like(Ad))
                if self.lam != 1.0:
                    Ad = self.lam * Ad
            d = R[j] + Ad
            outs.append(d)
        self.prev = Y - X[:-1]
        return torch.cat([X[:1], X[1:] + torch.stack(outs)])


class BBro:
    """batched AForm over BroydenOp(A0=0, msec, mem, lam): Ad_j = Z_j (S_j^T S_j + lam diag + 1e-30 I)^-1 S_j^T d,
    per-lane (absolute depth a+j) secant memory of the CURRENT window only; masked static shapes (no host sync)."""

    def __init__(self, name, a, W, dev, mem=4, lam=1e-3):
        m = V4.make_method(name, PROFILE)
        assert isinstance(m, C.AForm) and isinstance(m.op, C.BroydenOp) and isinstance(m.op.base, C.ZeroOp), name
        self.ref, self.a, self.W, self.mem, self.lam = m, a, W, m.op.mem, m.op.lam
        self.S = self.Z = self.ok = None

    def start(self):
        self.S = self.Z = self.ok = None
        self.pX = self.pY = None

    def update(self, X, Y):
        W = self.W
        Bn, H = X.shape[1], X.shape[2]
        if self.S is None:
            self.S = torch.zeros(W, Bn, H, self.mem, device=X.device, dtype=X.dtype)
            self.Z = torch.zeros_like(self.S)
            self.ok = torch.zeros(W, Bn, self.mem, device=X.device, dtype=torch.bool)
        if self.pX is not None:
            s = (X[:W] - self.pX[:W])
            z = (Y - self.pY)
            good = (s.norm(dim=-1) >= 1e-12)  # [W,B]
            rS = torch.cat([self.S[..., 1:], s[..., None]], -1)
            rZ = torch.cat([self.Z[..., 1:], z[..., None]], -1)
            rk = torch.cat([self.ok[..., 1:], torch.ones_like(self.ok[..., :1])], -1)
            g4 = good[..., None, None]
            self.S = torch.where(g4, rS, self.S)
            self.Z = torch.where(g4, rZ, self.Z)
            self.ok = torch.where(good[..., None], rk, self.ok)
        self.pX, self.pY = X, Y
        R = Y - X[1:]
        d = torch.zeros_like(X[0])
        outs = []
        eye = torch.eye(self.mem, device=X.device, dtype=torch.float32)
        for j in range(W):
            if j == 0:
                Ad = torch.zeros_like(d)
            else:
                S, Z, ok = self.S[j], self.Z[j], self.ok[j]  # [B,H,m], [B,m]
                G = (S.transpose(1, 2) @ S).float()
                dg = torch.diagonal(G, dim1=1, dim2=2)
                G = G + self.lam * torch.diag_embed(dg) + 1e-30 * eye + torch.diag_embed((~ok).float())
                rhs = (S.transpose(1, 2) @ d[..., None]).float()
                coef = torch.linalg.solve_ex(G, rhs)[0].to(d.dtype) * ok[..., None].to(d.dtype)
                Ad = (Z @ coef)[..., 0]
                okd = (_n(d) > 0) & torch.isfinite(Ad).all(-1, keepdim=True)
                Ad = torch.where(okd, Ad, torch.zeros_like(Ad))
            d = R[j] + Ad
            outs.append(d)
        return torch.cat([X[:1], X[1:] + torch.stack(outs)])


def make_bmethod(name, a, W, dev):
    if name.startswith("bro_msec_0_m"):
        return BBro(name, a, W, dev)
    return BMethod(name, a, W, dev)


# --------------------------------------------------------------------------------------- engine / timing
def make_engine(B, ctx):
    eng = Engine(spec, model, B=B, T=ctx + 64, D=D)
    eng.set_s0(0, 1)
    eng.prefill(0, torch.tensor(CTX_IDS[:ctx]), depth=D)
    for b in range(1, B):
        for t in ([eng.Kpre, eng.Vpre, eng.Kpost, eng.Vpost] if eng.n_pre or eng.n_post else []):
            t[:, b].copy_(t[:, 0])
        eng.Kcore[:, :, b].copy_(eng.Kcore[:, :, 0])
        eng.Vcore[:, :, b].copy_(eng.Vcore[:, :, 0])
        if eng.s0 is not None:
            eng.s0[b].copy_(eng.s0[0])
    eng.pos[:] = ctx
    return eng


def timed(fn):
    for _ in range(args.warm):
        fn()
    ts = []
    for _ in range(args.reps):
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(args.n)]
        for a, b in ev:
            a.record()
            fn()
            b.record()
        torch.cuda.synchronize()
        ts += [a.elapsed_time(b) for a, b in ev]
    s = sorted(ts)
    return {"med": st.median(ts), "p95": s[int(0.95 * (len(s) - 1))], "p05": s[int(0.05 * (len(s) - 1))]}


@torch.no_grad()
def graphed(fn):
    s_ = torch.cuda.Stream()
    s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s_)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    r = timed(g.replay)
    del g
    return r


def kv_bytes_per_token(eng):
    """bytes of K+V stored per generated token per sequence, by policy (core banks by policy + prelude/coda banks)"""
    L, Dd, _, nkv, _, hd = eng.Kcore.shape
    bank = 2 * nkv * hd * eng.Kcore.element_size()
    other = 0
    for t in ([eng.Kpre, eng.Kpost] if (eng.n_pre or eng.n_post) else []):
        other += 2 * t.shape[0] * t.shape[2] * t.shape[-1] * t.element_size()
    return {p: V4.kv_banks_stored(p, Dd, L) * bank + other for p in V4.POLICIES}, {"L": L, "D": Dd, "bank_bytes": bank,
                                                                                    "pre_post_bytes": other}


res = {"model": args.model, "revision": spec.revision, "device": torch.cuda.get_device_name(), "torch": torch.__version__,
       "dtype": "bf16", "D": D, "items": args.items, "profile_sha": PROF_SHA, "n": args.n, "reps": args.reps,
       "rows": [], "protocol": "policy-v1-benchmark", "note": "total = embedding/prelude + body + coda/final norm + LM head, one decode token; static items CUDA graph + eager, policy items eager (batch-shared actions)"}
T0 = time.time()
for ctx in map(int, args.ctxs.split(",")):
    for B in map(int, args.Bs.split(",")):
        try:
            eng = make_engine(B, ctx)
        except torch.OutOfMemoryError:
            res["rows"].append({"B": B, "ctx": ctx, "skipped": "OOM (full per-loop KV engine)"})
            torch.cuda.empty_cache()
            print(json.dumps(res["rows"][-1]), flush=True)
            continue
        tok_in = torch.full((B,), 13, dtype=torch.long, device="cuda")
        pos0 = eng.pos.clone()
        with torch.no_grad():
            _, traj = eng.decode(tok_in, D, capture=True)
        eng.pos[:] = pos0
        kmax = int(pos0.max()) + 1
        sctx, sposids, spe = eng.step_ctx(pos0, kmax)
        H = traj.shape[-1]
        gctx = {}

        def core1(i, h):  # h [B,H] fp32 -> [B,H] fp32
            CORE["n"] += 1
            return eng.core(i, h[:, None].to(torch.bfloat16), E["e"], sposids, sctx, spe)[:, 0].float()

        def grouped(a, W, X):  # X [W,B,H] fp32 -> [W,B,H] fp32
            if W == 1:
                return core1(a, X[0])[None]
            CORE["n"] += 1
            if (a, W) not in gctx:
                gctx[(a, W)] = eng.group_ctx(a, W, pos0, kmax)
            c, p, pe = gctx[(a, W)]
            eg = None if E["e"] is None else E["e"].repeat(W, 1, 1)
            return eng.core(a, X.reshape(W * B, 1, H).to(torch.bfloat16), eg, p, c, pe).view(W, B, H).float()

        E = {"e": None}

        def prelude():
            h, e = eng.pre(tok_in.view(B, 1), sposids, sctx, spe)
            E["e"] = e
            if FAM == "huginn":
                return eng.s0[torch.arange(B, device=eng.dev), pos0].float()
            return h[:, 0].float()

        def finish(x):
            return eng.head(eng.post_hidden(x[:, None].to(torch.bfloat16), sposids, sctx, spe)[:, 0])

        PREV = {"xm1": torch.zeros(B, H, device=eng.dev)}  # deferred refresh input from the previous token
        TERM = {}  # x_old (input of the terminal's last evaluation) and x_new (committed terminal input)
        CORE = {"n": 0}
        OKV = V5.OuroKV(model) if FAM == "ouro" else None
        LKVd = None if LKV is None else (LKV["U"].to(eng.dev, torch.float32), LKV["B"].to(eng.dev, torch.float32))
        wpos = int(pos0[0])

        def commit(pol, tcv):
            """per-token cache commit work of the v5 engine (after readout): terminal candidate, then bank-map copies"""
            if tcv != "stale" and "x_new" in TERM:
                dl = (TERM["x_new"] - TERM["x_old"]).float()  # [B,H]
                if tcv.startswith("lkv"):
                    rk = int(tcv[3:])
                    U, Bm = LKVd
                    dkv = torch.einsum("bh,lhr,lro->blo", dl, U[:, :, :rk], Bm[:, :rk])
                    Lc, nkv, hd = eng.L, eng.nkv, eng.hd
                    dk = dkv[..., : nkv * hd].reshape(B, Lc * nkv, 1, hd)
                    dv = dkv[..., nkv * hd:].reshape(B, Lc, nkv, hd)
                    cos, sin = spe
                    _, dkr = OKV.mod.apply_rotary_pos_emb(dk, dk, cos, sin)
                    dkr = dkr.view(B, Lc, nkv, hd)
                    for bb in range(B):
                        eng.Kcore[:, D - 1, bb, :, wpos] += dkr[bb].to(eng.Kcore.dtype)
                        eng.Vcore[:, D - 1, bb, :, wpos] += dv[bb].to(eng.Vcore.dtype)
                elif tcv == "l0":
                    ly = model.model.layers[0]
                    hh = ly.input_layernorm(TERM["x_new"][:, None].to(torch.bfloat16))
                    k = ly.self_attn.k_proj(hh).view(B, 1, -1, eng.hd).transpose(1, 2)
                    v = ly.self_attn.v_proj(hh).view(B, 1, -1, eng.hd).transpose(1, 2)
                    cos, sin = spe
                    _, k = OKV.mod.apply_rotary_pos_emb(k, k, cos, sin)
                    for bb in range(B):
                        eng.Kcore[0, D - 1, bb, :, wpos] = k[bb, :, 0]
                        eng.Vcore[0, D - 1, bb, :, wpos] = v[bb, :, 0]
            for dst, src in V5.share_copies(pol, D, set(range(D))):
                eng.Kcore[:, dst, :, :, wpos] = eng.Kcore[:, src, :, :, wpos]
                eng.Vcore[:, dst, :, :, wpos] = eng.Vcore[:, src, :, :, wpos]

        def run_body(b, meth, x, mobjs, fuse=False):
            if b.kind == "path":
                for i in b.path:
                    x = core1(i, x)
                return x
            lo, hi = (1 if b.first else 0), D - b.tail
            if b.first:
                x = core1(0, x)
            out_state = None
            if b.kind == "nat":
                for i in range(lo, hi):
                    x = core1(i, x)
            else:
                anchor, tail, commits = x, {}, {}
                x_in_prev = x
                for si, (a, W, K, S) in enumerate(V.expand_sched(b.sp, hi - lo)):
                    a_abs = a + lo
                    X = anchor[None].repeat(W + 1, 1, 1)
                    for jj in range(1, W + 1):
                        if a_abs + jj in tail:
                            X[jj] = tail[a_abs + jj]
                    X[0] = anchor
                    mo = mobjs[si]
                    mo.start()
                    for kk_ in range(K):
                        if a_abs + W - 1 == D - 1 and kk_ == K - 1:
                            TERM["x_old"] = X[W - 1].clone()  # terminal lane input of its LAST evaluation
                        if fuse and si == 0:  # lane 1 = previous token's deferred depth-(D-1) KV refresh (cost proxy)
                            Y2 = grouped(a_abs, 2, torch.stack([X[0], PREV["xm1"]]))
                            X = mo.update(X, Y2[:1])
                        else:
                            X = mo.update(X, grouped(a_abs, W, X[:W]))
                    for jj in range(1, S + 1):
                        commits[a_abs + jj] = X[jj]
                    x_in_prev = anchor
                    anchor = X[S]
                    tail = {a_abs + jj: X[jj] for jj in range(S + 1, W + 1)}
                x = anchor
                if commits.get(D - 1) is not None:
                    TERM["x_new"] = commits[D - 1]
                if b.refresh:
                    xm1 = commits.get(D - 1)
                    if xm1 is None:
                        xm1 = x_in_prev
                    if fuse:
                        PREV["xm1"].copy_(xm1)
                        out_state = x
                    else:
                        y = core1(D - 1, xm1)
                        if b.refresh == "R":
                            x = y
                        else:
                            out_state = x
            if b.tail:
                for i in range(hi, D):
                    x = core1(i, x)
            return x if out_state is None else out_state

        ACT = {"rounds": [], "K": [], "S": [], "W": []}

        def run_policy_b(psp, first, meth, x):
            """ONLINE policy, batch-shared actions: observables = max over the batch (host sync once per round)."""
            pol_ = PV.make_policy(*POLB[psp])  # psp = item name -> (spec, dep, coef)
            lo = 1 if first else 0
            if first:
                x = core1(0, x)
            pol_.reset(lo, D)
            anchor, a, tail, rounds = x, lo, {}, 1 if first else 0
            while a < D:
                W = max(1, min(pol_.window(a, D - a), D - a))
                mname = pol_.method(a, meth) if hasattr(pol_, "method") else meth
                mo = make_bmethod(mname, a, W, eng.dev)
                mo.start()
                X = anchor[None].repeat(W + 1, 1, 1)
                if pol_.warm:
                    for jj in range(1, W + 1):
                        if a + jj in tail:
                            X[jj] = tail[a + jj]
                X[0] = anchor
                kcap, k, hist = max(1, pol_.kmax(a, W)), 0, []
                while True:
                    Y = grouped(a, W, X[:W])
                    Xn = mo.update(X, Y)
                    k += 1
                    rr = ((Y - X[1:]).norm(dim=-1) / X[1:].norm(dim=-1).clamp_min(1e-30)).amax(1)
                    dd = ((Xn[1:] - X[1:]).norm(dim=-1) / Xn[1:].norm(dim=-1).clamp_min(1e-30)).amax(1)
                    v = torch.stack([rr, dd]).float().tolist()  # one host sync per round
                    f = {"a": a, "W": W, "k": k, "D": D, "r": v[0], "d": v[1], "hist": list(hist),
                         "vmax_r": max(v[0]), "vmax_d": max(v[1]), "vmax_rd": max(max(v[0]), max(v[1]))}
                    X = Xn
                    S = pol_.decide(f)
                    if not S and k >= kcap:
                        S = pol_.fallback(f)
                    hist.append({"k": k, "vmax_r": f["vmax_r"], "vmax_d": f["vmax_d"], "vmax_rd": f["vmax_rd"]})
                    if S:
                        break
                S = max(1, min(int(S), W))
                if hasattr(pol_, "committed"):
                    pol_.committed(S)
                rounds += k
                ACT["K"].append(k)
                ACT["S"].append(S)
                ACT["W"].append(W)
                anchor = X[S]
                tail = {a + jj: X[jj] for jj in range(S + 1, W + 1)}
                a += S
            ACT["rounds"].append(rounds)
            return anchor

        kvb, kvmeta = kv_bytes_per_token(eng)
        row = {"B": B, "ctx": ctx, "kv_bytes_per_token": kvb, "kv_meta": kvmeta,
               "kv_total_GB_at_ctx": {p: v * B * ctx / 1e9 for p, v in kvb.items()}, "items": {}}

        @torch.no_grad()
        def native_decode():
            x = prelude()
            for i in range(D):
                x = core1(i, x)
            return finish(x)
        row["native_total"] = {"eager": timed(native_decode), "graph": graphed(native_decode)}
        row["cost_table"] = {}
        with torch.no_grad():
            x0c = prelude()
        for Wc in [int(w) for w in args.cost_Ws.split(",") if w]:
            if Wc > D:
                continue
            Xc = x0c[None].repeat(Wc + 1, 1, 1).contiguous()
            try:
                row["cost_table"][f"call|W{Wc}"] = {"graph": graphed(lambda: grouped(0, Wc, Xc[:Wc])),
                                                    "eager": timed(lambda: grouped(0, Wc, Xc[:Wc]))}
                Yc = grouped(0, Wc, Xc[:Wc])
                for mc in [m for m in args.cost_methods.split(",") if m and m != "jac"]:
                    mo = make_bmethod(mc, 0, Wc, eng.dev)
                    mo.start()
                    with torch.no_grad():
                        for _ in range(3):
                            mo.update(Xc, Yc)  # fill the secant memory (Broyden) before timing

                    def up():
                        return mo.update(Xc, Yc)
                    row["cost_table"][f"update|{mc}|W{Wc}"] = {"eager": timed(up)}

                def sync_feat():
                    rr = ((Yc - Xc[1:]).norm(dim=-1) / Xc[1:].norm(dim=-1).clamp_min(1e-30)).amax(1)
                    return rr.float().tolist()
                row["cost_table"][f"policy_features_sync|W{Wc}"] = {"eager": timed(sync_feat)}
            except Exception as ex:  # noqa: BLE001
                row["cost_table"][f"W{Wc}"] = {"failed": f"{type(ex).__name__}: {str(ex)[:120]}"}
        for part_, fn_ in (("prelude", prelude), ("finish", lambda: finish(x0c))):
            row["cost_table"][part_] = {"graph": graphed(fn_), "eager": timed(fn_)}
        print(json.dumps({"B": B, "ctx": ctx, "stage": "native+cost", "t": round(time.time() - T0, 1)}), flush=True)
        for nm, b, meth, pol, tcv in ITEMS:
            print(json.dumps({"B": B, "ctx": ctx, "item": nm, "t": round(time.time() - T0, 1)}), flush=True)
            if isinstance(b, tuple):  # online policy item (eager, batch-shared actions)
                try:
                    _, psp, first = b
                    for k_ in ACT:
                        ACT[k_].clear()

                    @torch.no_grad()
                    def pstep():
                        out = finish(run_policy_b(psp, first, meth, prelude()))
                        commit(pol, "stale")
                        return out
                    rec = {"policy_spec": POLB[psp][0], "method": meth, "policy": pol, "actions": "batch-shared"}
                    CORE["n"] = 0
                    with torch.no_grad():
                        pstep()
                    rec["core_calls_per_token_first"] = CORE["n"]
                    rec["total"] = {"eager": timed(pstep)}
                    rec["realised"] = {"rounds_mean": st.mean(ACT["rounds"]), "K_mean": st.mean(ACT["K"]),
                                       "S_mean": st.mean(ACT["S"]), "W_mean": st.mean(ACT["W"]),
                                       "windows_per_token": len(ACT["K"]) / max(len(ACT["rounds"]), 1)}
                    rec["speedup_total_vs_native_eager"] = row["native_total"]["eager"]["med"] / rec["total"]["eager"]["med"]
                    row["items"][nm] = rec
                except Exception as ex:  # noqa: BLE001
                    row["items"][nm] = {"failed": f"{type(ex).__name__}: {str(ex)[:200]}"}
                continue
            try:
                mobjs = []
                if b.kind == "sched":
                    lo, hi = (1 if b.first else 0), D - b.tail
                    mobjs = [make_bmethod(meth, a + lo, W, eng.dev) for (a, W, K, S) in V.expand_sched(b.sp, hi - lo)]
                fz = nm in FUSE
                rec = {"body": b.raw, "method": meth, "fused_deferred_refresh": fz, "policy": pol, "tcorr": tcv,
                       "kv_banks_logical": V5.kv_banks_stored(pol, D, eng.L),
                       "kv_banks_physical_this_engine": D * eng.L}
                if B == 1 and b.kind == "sched" and meth != "jac":  # kernel parity vs the reference Method on real windows
                    worst = 0.0
                    for mo, (a, W, K, S) in zip(mobjs, V.expand_sched(b.sp, (D - b.tail) - (1 if b.first else 0))):
                        a_abs = a + (1 if b.first else 0)
                        with torch.no_grad():
                            X = traj[a_abs:a_abs + W + 1].float().clone()
                            X[1:] = X[0:1]  # constant predictor init
                            ref_m = V4.make_method(meth, PROFILE)
                            Xr = X[:, 0].clone()
                            ref_m.start(Xr.clone(), {"a": a_abs, "W": W})
                            mo.start()
                            Xb = X.clone()
                            for k in range(1, 4):
                                Y = grouped(a_abs, W, Xb[:W])
                                Xb_n = mo.update(Xb, Y)
                                Xr_n = ref_m.update(Xr, Y[:, 0], {"a": a_abs, "k": k, "F": None})
                                worst = max(worst, float((Xb_n[:, 0] - Xr_n).norm() / Xr_n.norm()))
                                Xb, Xr = Xb_n, Xb_n[:, 0].clone()
                    rec["kernel_parity_max_rel"] = worst
                if B == 1:  # end-to-end body parity vs corrop_v4.run_body (per-depth F calls, same engine state)
                    with torch.no_grad():
                        x0 = prelude()
                        xb = run_body(b, meth, x0.clone(), mobjs, fz)

                        def F(i, X_):
                            return core1(i, X_)
                        xr = V4.run_body(b, F, x0[0].clone(), D, method=meth,
                                         factory=lambda n: V4.make_method(n, PROFILE))["readout"]
                        rec["body_parity_rel"] = float((xb[0] - xr).norm() / xr.norm())

                @torch.no_grad()
                def step():
                    TERM.clear()
                    out = finish(run_body(b, meth, prelude(), mobjs, fz))
                    commit(pol, tcv)
                    return out
                CORE["n"] = 0
                with torch.no_grad():
                    step()
                rec["core_calls_per_token"] = CORE["n"]
                if tcv != "stale":
                    rec["terminal_candidate_applied"] = "x_new" in TERM and "x_old" in TERM
                rec["total"] = {"eager": timed(step), "graph": graphed(step)}

                @torch.no_grad()
                def body_only():
                    return run_body(b, meth, E["x0"], mobjs, fz)
                with torch.no_grad():
                    E["x0"] = prelude()
                rec["body"] = {"graph": graphed(body_only)}
                rec["speedup_total_vs_native"] = row["native_total"]["graph"]["med"] / rec["total"]["graph"]["med"]
                row["items"][nm] = rec
            except torch.OutOfMemoryError as ex:
                row["items"][nm] = {"failed": f"OOM: {str(ex)[:120]}"}
                torch.cuda.empty_cache()
            except Exception as ex:  # noqa: BLE001
                row["items"][nm] = {"failed": f"{type(ex).__name__}: {str(ex)[:200]}"}
        res["rows"].append(row)
        print(json.dumps({"B": B, "ctx": ctx, "native": round(row["native_total"]["graph"]["med"], 3),
                          **{k: (round(v["total"].get("graph", v["total"]["eager"])["med"], 3) if "total" in v else v.get("failed", "?")[:60])
                             for k, v in row["items"].items()}}), flush=True)
        json.dump(res, open(args.out, "w"), indent=1)
        del eng, traj
        gctx.clear()
        torch.cuda.empty_cache()
json.dump(res, open(args.out, "w"), indent=1)
print("ALLDONE")
