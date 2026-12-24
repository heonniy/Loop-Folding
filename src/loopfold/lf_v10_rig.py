"""lf_v10 executor (docs/LF_V10_OPERATOR_SEARCH.md): one family of request-memory predictors, hidden correctors and K/V correctors for BOTH
architectures. Extends lf_v9_rig without changing it; every lf_v8 / lf_v9 string keeps its meaning (tests: bitwise parity).

Arm  name=<sched>|<H>|<P>|<K>|<mods>[@<hist>]     combination bits are reported P,H,KV. New operators are 'kind:key=value:..[/mask]..'
Anchor of a window: b = the deepest available state before the first newly predicted input (first window and Ouro: h1; later Huginn windows:
the deepest carry), a' its depth, v = b - (state one depth earlier), k = 1..K the distance of a new input to b.

P   m   prediction for all new inputs of a window from the last M finished tokens of the same request (one neighbour search per window)
    t=   o  one step, F_{a'}(b) - b, copied to every k (lf_v9 p1)  | tr  W(k) = y[a'+k] - b, raw parallel outputs of the past token
         tc W(k) = finally adopted state - b  | rx  y - ex (residual of the fixed base predictor ex:.25; first window / Ouro: ex = b)
         rp  y - p really used, predicted on top of the same base predictor
    M=8 n=4 g=.25|e|ea|a   memory, neighbours, gain (e explained fraction of v, a neighbour agreement = |mean unit w|, ea product)
    m=   raw | cen (g0 * mean + g * centred residual) | nc (the same sum without centring) | last | mean (mean of the memory) | nb (mean of neighbours)
    f= b= fit=1   extra similarity signal f with weight b; fit: v and f normalised and joined in the regression, otherwise only the search order
         f: h1 | e0 (embedding / prelude) | at ml (first-call attention / MLP sums) | kv (previous token's V bank difference, depths 2 - 1, fixed
         random projection) | ah ae (Huginn adapter parts at b) | cd (Huginn, change of the carry displacement)
    gb= o=   increments: W(1) with gain g, later increments with gain gb, their part orthogonal to W(1) scaled by o
    th=  below this agreement the base input is kept.   controls: sh=1 pairing broken | ks=1 distance order reversed | cp=1 k=1 copied | rnd=1 random
         direction, same length | nv=1 rescaled to |v| | sep=1 one search per distance (key b - state k depths earlier).   sw=d|m|b as H (ORACLE)
H   hx  lane j >= 1: output y + A(d), d = z - x
    z=   p corrected previous output (chain) | r raw previous output (no chain) | m their mean | h2 hm (Ouro depth 3: h2, (h2+y3)/2).  rho= d <- rho d
    A=   0 | ab (a= d_par + b= d_orth relative to y - x) | id | fx | T (exact, ORACLE).  g= gain of A
    u= gm= [cs=1]   + gm |d| unit(u orthogonal to {d, y-x}) [times cos(d,u)].   u: dp previous lane's update | dd its change against the lane before |
         la lm attention / MLP sum of this lane | ad adapter image of d | cy change of the evaluated input | re change of the output, same depth | rn random
    rs=  cur | tok | both | nb  observed response pairs (s, q) of the SAME depth: this token, the last M tokens, both, or the nearest depth below;
         residual q - A(s) carried by ridge weights of d on s:  M=8 n=4 rg=e|num cap=.5 (|extra| <= cap |d|)  id=1 slots chosen by P  sh=1
    pm=1 mean with the probe output.  ag=1 times P's neighbour agreement.  sw=d|m|b true direction / size / both of the response (ORACLE)
KV  kx  K, V of stale depths after the token is finished: B(x) + A(d), d = z - x (x the last evaluated input)
    gk= gv= gains; l0=1 exact layer 0, l0=0 off.  tr= dl (input change projected at every layer) | in (Norm(r+dr) - Norm(r), dr = entered input change)
         | sk | fx[+a0+m0..].   LG=lo-hi g2k= g2v=  other gains for a layer group.   zk= p | h (x + zr (z - x)) | r (raw previous output) | h2
    rs= rk= rv= M= n= id=1 sh=1   residual of observed K, V responses, pre-RoPE, the same weights as H;  RL=lo-hi only these layers are stored
    ex=z|hs  exact K, V at the adopted input / at the sequential state (ORACLE);  LX=lo-hi leaves these layers at the latest write.  pm, ag, sw as H (sw=bK: K only,
         the other tensor keeps its approximation)
probe  pb=anc | pb=ext:<g>   one more lane at the last depth of Ouro's fold / of Huginn's last window: at the anchor, or beyond the prediction
delay  dx=<k|h|kh|0> (Ouro, O13)  the first call carries one more lane: depth 3 of the PREVIOUS token, position pos - 1, at that token's adopted input z.
         k: its K, V replace the approximate ones before the current token reads them (same numbers as kx:ex=z); h: (z - x, F(z) - F(x)) enters the
         pair memory of hx:rs=tok; 0: computed and dropped.  2 calls, lanes 2 + 3.  hx:src=z / m:t=tx: the same observations by extra calls (ORACLE cost,
         all depths, any model): pairs at the adopted input / memory target F_i(adopted input of i) - b
p2e:<g>:<a|e|0><a|e|0>  h2 - h1 = [F0(h1)-F0(h0)] + [F1(h1)-F0(h1)], each term approximated (p2 x, b1), exact (ORACLE) or dropped
"""
from __future__ import annotations

import hashlib
import json

import torch
import torch.nn.functional as Fnn

from . import corrop_v3 as V
from . import lf_v2_kv as LK
from . import lf_v3_engine, lf_v4_engine, lf_v7_rig, lf_v8_rig, lf_v9_engine, lf_v9_rig
from .lf_v7_rig import EPS, swap
from .lf_v8_rig import ALLOW, P_ORACLE, cos, unit  # noqa: F401
from .lf_v9_engine import Rec
from .lf_v9_rig import Arm9, Op9, Rig9, kind, solve_spd

FEAT = ("h1", "e0", "at", "ml", "kv", "ah", "ae", "cd")


class Eng10(lf_v9_engine.Eng9):
    """Eng9 with optional per-lane positions (lane_pos): every lane reads its own bank up to its own position"""
    lane_pos = None

    def lanes_attention(self, l, i0, W, q, k, v, ctx, scale, win):
        if self.lane_pos is None:
            return super().lanes_attention(l, i0, W, q, k, v, ctx, scale, win)
        assert len(self.lanes) == len(self.lane_pos) == W
        o = []
        for j, (d, p) in enumerate(zip(self.lanes, self.lane_pos)):
            b, t = self.bidx[d], slice(j, j + 1)
            o.append(self._attend(q[t], k[t], v[t], self.Kb[l, b], self.Vb[l, b], p, ctx.kmax, scale, win))
        return torch.cat(o)


class Op10(Op9):
    def __init__(self, s):
        p = s.split("/")
        k, *kv = p[0].split(":")
        la = "la" in p[1:]
        super().__init__("/".join([k] + [m for m in p[1:] if m != "la"]))
        self.raw, self.la = s, la
        if k == "p2e":
            self.arg = kv
            self.kw = {}
        else:
            self.kw = dict(t.split("=") for t in kv)

    def __call__(self, k, d=None):
        return self.kw.get(k, d)

    def num(self, k, d=0.0):
        return float(self.kw.get(k, d))

    def rng(self, k):
        if k not in self.kw:
            return None
        lo, _, hi = self.kw[k].partition("-")
        return set(range(int(lo), int(hi or lo) + 1))


def new(s, k):
    return kind(s) in k


class Arm10(Arm9):
    def __init__(self, s, D):
        name, _, body = s.partition("=")
        body, _, hist = body.partition("@")
        p = (body.split("|") + [""] * 5)[:5]
        h, pr, k = p[1], p[2], p[3]
        mods = [m for m in p[4].split(",") if m]
        pb = [m[3:] for m in mods if m.startswith("pb=") and m[3:].split(":")[0] in ("anc", "ext")]
        dx = [m[3:] for m in mods if m.startswith("dx=")]
        q = list(p)
        q[4] = ",".join(m for m in mods if not (pb and m.startswith("pb=")) and not m.startswith("dx="))
        nh, nk = new(h, ("hx",)), new(k, ("kx",))
        first, amp, later = pr.partition("&")
        pn = [new(t, ("m", "p2e")) for t in (first, later)]
        q[1], q[3] = "" if nh else h, "l0" if nk else k
        q[2] = ("c" if pn[0] else first) + (("&" + ("c" if pn[1] else later)) if amp else "")
        super().__init__(f"{name}=" + "|".join(q) + (f"@{hist}" if hist else ""), D)
        self.raw, self.fields = s, p
        self.v9 = not (nh or nk or any(pn) or pb or dx)
        self.dx = dx[0] if dx else None
        if any(pn):
            if amp:
                self.p9 = tuple(Op10(t) if n else o for t, n, o in zip((first, later), pn, self.p9 or (None, None)))
            else:
                self.p9 = (Op10(first),) * 2
            self.pop = None
        self.h10, self.k10 = Op10(h) if nh else None, Op10(k) if nk else None
        if nk:
            self.kop, self.k9 = self.k10, None
        ps = [o for o in (self.p9 or ()) if isinstance(o, Op10)]
        hk = [o for o in (self.h10, self.k10) if o is not None]
        self.pb10 = pb[0] if pb else None
        self.psi = 1 if self.sched == "O13" else len(self.segs) - 1                 # window that carries the probe lane
        if pb:
            assert self.sched == "O13" or self.sched[0] == "w", s
            self.lanes += 1
        if dx:
            assert self.sched == "O13" and not pb and not self.need_rec, s
            self.lanes += 1
        self.need_rec |= any(o("f") in ("at", "ml") for o in ps) or any(o.kind == "p2e" for o in ps) or any(o("A") == "fx" or o("u") in ("la", "lm") for o in hk) \
            or (nk and (self.k10("tr", "dl") != "dl"))
        self.rs = {o("rs") for o in hk if o("rs")}
        self.two |= bool(self.rs) or any(o("u") in ("cy", "re") for o in hk)
        # new inputs per window: (a', K)
        self.win, tail = {}, set()
        for si, (a, W, S) in enumerate(self.segs):
            if W > 1:
                av = max([t for t in tail if t < a + W], default=a)
                if a + W - 1 > av:
                    self.win[si] = (av, a + W - 1 - av)
            tail = set() if self.cold else set(range(a + S + 1, a + W + 1))
        cnt = {}
        for a, W, _ in self.segs:
            for i in range(a, a + W):
                cnt[i] = cnt.get(i, 0) + 1
        a, W, _ = self.segs[self.psi]
        self.pdep = a + W - 1
        self.pair_deps = [i for i in sorted(cnt) if cnt[i] > 1] + ([self.pdep] if pb and cnt[self.pdep] == 1 else [])
        self.srcz = self.h10 is not None and self.h10("src") == "z"
        self.dxh = bool(dx) and "h" in dx[0]
        if self.srcz or self.dxh:
            assert self.h10("rs") == "tok" and not (self.srcz and self.dxh), s
            self.pair_deps = [3] if self.dxh else [i for i in self.stale if self.h10.deps is None or i in self.h10.deps]
        assert not (dx and self.need_rec), s
        self.online = (self.online and not self.srcz and not any(o("t") == "tx" for o in ps) and not any(o.kind == "p2e" and "e" in o.arg[1] for o in ps)
                       and not any(o("A") == "T" or o("sw") or o("ex") for o in hk))
        self.exact_hs = (nk and self.k10("ex") == "hs") or any(o("sw") for o in ps)
        self.online = self.online and not any(o("sw") for o in ps)
        for o in ps:
            assert o.kind == "p2e" or (o("t", "tr") in ("o", "tr", "tc", "rx", "rp", "tx") and o("m", "raw") in ("raw", "cen", "nc", "last", "mean", "nb")
                                       and o("f") in (None,) + FEAT), s
            bad_ = set(o.kw) - set("t M n g m g0 f b fit gb o th sh ks cp rnd nv sep eg sw".split())
            assert not bad_, (s, bad_)
        for o, ks in ((self.h10, "z rho A a b g u gm cs rs M n rg cap id sh pm ag sw src"), (self.k10, "gk gv l0 tr LG g2k g2v zk zr rs rk rv M n id sh RL ex LX pm ag sw rho")):
            assert o is None or not set(o.kw) - set(ks.split()), (s, o.kw)


def arm_id10(arm, impl, dtype):
    src = b"".join(open(m.__file__, "rb").read() for m in (lf_v3_engine, lf_v4_engine, lf_v7_rig, lf_v8_rig, lf_v9_engine, lf_v9_rig)) + open(__file__, "rb").read()
    return hashlib.sha256(json.dumps([arm.fields, impl, dtype]).encode() + src).hexdigest()[:12]


def take(t, ix):
    """t [B,M,...], ix [B,n] -> [B,n,...]"""
    return t.gather(1, ix.view(*ix.shape, *[1] * (t.dim() - 2)).expand(-1, -1, *t.shape[2:]))


def clipto(J, med):
    """J [...,H] with |J| <= med [...]"""
    return J * (med[..., None] / J.norm(dim=-1, keepdim=True).clamp_min(EPS)).clamp(max=1.0)


class Mem:
    """per request: the last M finished tokens (key change v, optional signal f, K displacements w). All tensors are updated in place."""

    def __init__(self, B, M, K, H, Hf, dev):
        self.M, self.K = M, K
        self.V, self.W = torch.zeros(B, M, H, device=dev), torch.zeros(B, M, K, H, device=dev)
        self.F = torch.zeros(B, M, Hf, device=dev) if Hf else None
        self.ok = torch.zeros(B, M, dtype=torch.bool, device=dev)
        self.ptr = torch.zeros(1, dtype=torch.long, device=dev)
        self.diag = {}

    def state(self):
        return (self.V, self.W, self.ok, self.ptr) + ((self.F,) if self.F is not None else ())

    def push(self, v, w, f=None):
        i, nv = self.ptr % self.M, v.norm(dim=-1)
        ok = (nv > 0) & torch.isfinite(nv) & torch.isfinite(w).all(-1).all(0)
        self.V.index_copy_(1, i, torch.where(ok[:, None], v, 0.0)[:, None])
        self.W.index_copy_(1, i, torch.where(ok[:, None, None], w.transpose(0, 1), 0.0)[:, None])
        if self.F is not None:
            self.F.index_copy_(1, i, f[:, None])
        self.ok.index_copy_(1, i, ok[:, None])
        self.ptr += 1

    def reset(self, rows=None):
        if rows is None:
            for t in self.state():
                t.zero_()
        else:
            self.ok[rows] = False

    def reorder(self, perm):
        for t in self.state():
            if t is not self.ptr:
                t.copy_(t[perm].clone())

    def predict(self, v, f, op):
        """-> displacements [K,B,H] with the gain applied, validity [K,B]; keeps slots, agreement and diagnostics"""
        md, B, K = op("m", "raw"), v.shape[0], self.K
        nv, okf = v.norm(dim=-1, keepdim=True), self.ok.float()
        cnt = okf.sum(1)
        self.sel = None
        if md in ("last", "mean"):
            if md == "last":
                i = (self.ptr - 1) % self.M
                W, ok = self.W.index_select(1, i)[:, 0], self.ok.index_select(1, i)[:, 0]
            else:
                W, ok = (self.W * okf[..., None, None]).sum(1) / cnt.clamp_min(1)[:, None, None], cnt > 0
            self.agree = torch.ones_like(cnt)
            return float(op("g", ".25")) * self.finish(W, op).transpose(0, 1), ok[None].expand(K, B)
        n, beta = int(op("n", 4)), op.num("b", .25) if f is not None else 0.0
        nj = self.V.norm(dim=-1, keepdim=True)
        U = self.V / nj.clamp_min(EPS)
        s = (U @ (v / nv.clamp_min(EPS))[..., None])[..., 0]
        if f is not None:
            Uf = unit(self.F)
            s = (1 - beta) * s + beta * (Uf @ unit(f)[..., None])[..., 0]
        s, ix = s.masked_fill(~self.ok, -1.0).topk(min(n, self.M), dim=1)
        n = ix.shape[1]
        keep = (s > 0) & (nv > 0)
        self.sel = (ix, keep)
        kf, c0 = keep.float(), keep.sum(1)
        jx = (ix + 3) % torch.clamp(self.ptr, 1, self.M) if op("sh") else ix
        w = take(self.W, jx) * kf[..., None, None]                                      # [B,n,K,H]
        if op("ks"):
            w = w.flip(2)
        nw = w.norm(dim=-1)                                                             # [B,n,K]
        med = nw.sort(1, descending=True).values.gather(1, ((c0 - 1).clamp_min(0) // 2)[:, None, None].expand(-1, 1, K))[:, 0]   # [B,K]
        ag = (w / nw[..., None].clamp_min(EPS)).sum(1).norm(dim=-1) / c0.clamp_min(1)[:, None]                            # [B,K]
        self.agree = ag.mean(1)
        if md == "nb":
            J, fr = w.sum(1) / c0.clamp_min(1)[:, None, None], torch.ones(B, 1, device=v.device)
            J, mu = self.finish(J, op), None
        else:
            cen, rhs, X, nx = md == "cen", v, take(U, ix), take(nj, ix)[..., 0]
            mv = mu = None
            if md in ("cen", "nc"):
                mv, mu = (self.V * okf[..., None]).sum(1) / cnt.clamp_min(1)[:, None], (self.W * okf[..., None, None]).sum(1) / cnt.clamp_min(1)[:, None, None]
            if cen:
                X = take(self.V, ix) - mv[:, None]
                nx = X.norm(dim=-1)
                X, rhs = X / nx[..., None].clamp_min(1e-6 * nv[..., None]), v - mv
                w = (w - mu[:, None]) * kf[..., None, None]
            X = X * kf[..., None]
            t, nr = rhs, rhs.norm(dim=-1, keepdim=True)
            if f is not None and op("fit"):
                X = torch.cat([(1 - beta) ** .5 * X, beta ** .5 * take(Uf, ix) * kf[..., None]], -1)
                t = nr * torch.cat([(1 - beta) ** .5 * rhs / nr.clamp_min(EPS), beta ** .5 * unit(f)], -1)
            G = X @ X.transpose(1, 2) + 0.01 * torch.eye(n, device=v.device)[None]
            co = solve_spd(G, (X @ t[..., None])[..., 0])
            njx = (take(nj, jx)[..., 0] if not cen else nx).clamp_min(EPS)
            cj = co / njx if not cen else torch.where(nx > 1e-6 * nv, co / njx, 0.0)
            J = (cj[..., None, None] * w).sum(1)                                            # [B,K,H]
            res = ((X.transpose(1, 2) @ co[..., None])[..., 0] - t).norm(dim=-1, keepdim=True) / nr.clamp_min(EPS)
            fr = (1 - res ** 2).clamp(0, 1)
            if op("gb"):
                a_, out = J[:, 0], []
                e_ = lambda k, d: fr if op(k, d)[0] == "e" else float(op(k, d))  # noqa: E731
                cur = e_("g", ".25") * a_
                out.append(cur)
                for k in range(1, K):
                    inc = J[:, k] - J[:, k - 1]
                    pa = unit(a_) * (inc * unit(a_)).sum(-1, keepdim=True)
                    cur = cur + e_("gb", ".25") * (pa + op.num("o", 1) * (inc - pa))
                    out.append(cur)
                J = clipto(torch.stack(out, 1), med)
            else:
                J = self.finish(clipto(J, med), op)
            self.diag = {"pres1": res[:, 0], "psim": s[:, 0]}
        g = op("g", ".25")
        if not op("gb"):
            J = J * (fr[..., None] if g[0] == "e" else 1.0) * (ag[..., None] if g in ("a", "ea") else 1.0) * (1.0 if g in ("e", "ea", "a") else float(g))
            if mu is not None:
                J = clipto(op.num("g0") * mu + J, med)
        ok = ((c0 > 0)[:, None] & torch.isfinite(J).all(-1))
        if op("th"):
            ok = ok & (ag >= op.num("th"))
        self.diag = {**self.diag, "plen": J.norm(dim=-1).mean(1) / nv[:, 0].clamp_min(EPS), "pagr": self.agree}
        if op("rnd"):
            r = torch.sin(torch.arange(J.shape[-1], device=J.device).float() * 78.233 + (self.ptr.float() + 1) * 12.9898) * 43758.5453
            r = (r - r.floor() - .5)[None, None].expand_as(J)
            r = r - (r * unit(J)).sum(-1, keepdim=True) * unit(J)
            J = unit(r) * J.norm(dim=-1, keepdim=True)
        if op("nv"):
            J = unit(J) * nv[:, None] * (1.0 if g in ("e", "ea", "a") else float(g))
        return J.transpose(0, 1), ok.T

    def finish(self, J, op):
        return J[:, :1].expand_as(J) if op("cp") else J


class Pairs:
    """observed response pairs of the same depth, one per finished token: input change s, residual response r = q - A(s), optional K, V residuals"""

    def __init__(self, nd, B, M, H, dev, kv=None):
        self.M = M
        self.S = torch.zeros(nd, B, M, H, device=dev)
        self.ok = torch.zeros(nd, B, M, dtype=torch.bool, device=dev)
        self.ptr = torch.zeros(1, dtype=torch.long, device=dev)
        self.R = torch.zeros(nd, B, M, H, device=dev) if kv is None else None
        self.Q = torch.zeros(nd, B, M, 2, *kv, device=dev) if kv is not None else None      # kv = (layers, nkv, hd)

    def state(self):
        return tuple(t for t in (self.S, self.ok, self.ptr, self.R, self.Q) if t is not None)

    def push(self, s, r):
        i = self.ptr % self.M
        ok = s.norm(dim=-1) > 0
        self.S.index_copy_(2, i, s[:, :, None])
        (self.R if self.R is not None else self.Q).index_copy_(2, i, r[:, :, None])
        self.ok.index_copy_(2, i, ok[:, :, None])
        self.ptr += 1

    def reset(self, rows=None):
        if rows is None:
            for t in self.state():
                t.zero_()
        else:
            self.ok[:, rows] = False

    def reorder(self, perm):
        for t in self.state():
            if t is not self.ptr:
                t.copy_(t[:, perm].clone())


def span(d, S, ok, n, ix=None, keep=None):
    """ridge weights of d on observed input changes S [B,M,H] -> slots, weights for un-normalised pairs, explained fraction, any valid pair"""
    ns = S.norm(dim=-1)
    U = S / ns[..., None].clamp_min(EPS)
    nd = d.norm(dim=-1, keepdim=True)
    if ix is None:
        s, ix = (U @ (d / nd.clamp_min(EPS))[..., None])[..., 0].abs().masked_fill(~ok, -1.0).topk(min(n, S.shape[1]), dim=1)
        k = s > 0
    else:
        k = keep & ok.gather(1, ix)
    X = take(U, ix) * k[..., None]
    c = solve_spd(X @ X.transpose(1, 2) + .01 * torch.eye(ix.shape[1], device=d.device)[None], (X @ d[..., None])[..., 0])
    fr = (1 - ((X.transpose(1, 2) @ c[..., None])[..., 0] - d).norm(dim=-1, keepdim=True) ** 2 / nd.clamp_min(EPS) ** 2).clamp(0, 1)
    return ix, torch.where(k, c / ns.gather(1, ix).clamp_min(EPS), 0.0), fr, k.any(1) & (nd[:, 0] > 0)


class Rig10(Rig9):
    def __init__(self, E, arm, ret=None, mem=None):
        super().__init__(E, arm, ret, mem)
        self.mems, self.pr = {}, {}
        w1 = min(arm.win, default=None)
        if arm.p9:
            for si, (av, K) in arm.win.items():
                o = arm.p9[0 if si == w1 else 1]
                if isinstance(o, Op10) and o.kind == "m":
                    Hf = {None: 0, "kv": 64}.get(o("f"), E.H)
                    mk = lambda k: Mem(E.B, int(o("M", 8)), k, E.H, Hf, E.dev)  # noqa: E731
                    self.mems[si] = [mk(1) for _ in range(K)] if o("sep") else [mk(K)]
        self.dst = None
        if arm.dx is not None:              # previous token at depth 3: x, y, z, valid
            self.dst = [torch.zeros(E.B, E.H, device=E.dev) for _ in range(3)] + [torch.zeros(E.B, dtype=torch.bool, device=E.dev)]
        self.kvf = None
        if any(isinstance(o, Op10) and o("f") == "kv" for o in arm.p9 or ()):
            g = torch.Generator().manual_seed(10)
            self.kvf = torch.zeros(E.B, 64, device=E.dev)
            self.kvP = (torch.randint(0, 2, (E.L, E.nkv * E.hd, 64), generator=g).float() * 2 - 1).to(E.dev) / 8
        nd = len(arm.pair_deps)
        self.pix = {i: n for n, i in enumerate(arm.pair_deps)}
        for nm, o in (("H", arm.h10), ("K", arm.k10)):
            if o is not None and o("rs") in ("tok", "both"):
                self.RL = sorted(o.rng("RL") or range(E.L))
                self.pr[nm] = Pairs(nd, E.B, int(o("M", 8)), E.H, E.dev, None if nm == "H" else (len(self.RL), E.nkv, E.hd))
        if arm.k10 is not None:
            self.k_deps = [i for i in arm.stale if arm.k10.deps is None or i in arm.k10.deps]
            self._kidx = torch.tensor(self.k_deps, device=E.dev, dtype=torch.long)

    def states(self):
        return super().states() + [t for q in self.mems.values() for r in q for t in r.state()] + [t for r in self.pr.values() for t in r.state()] + ([self.kvf] if self.kvf is not None else []) + (self.dst or [])

    def reset(self, rows=None):
        for r in self.rings.values():
            r.reset(rows)
        for r in [m for q in self.mems.values() for m in q] + list(self.pr.values()):
            r.reset(rows)
        if self.dst is not None:
            self.dst[3][slice(None) if rows is None else rows] = False
        if self.kvf is not None:
            self.kvf[slice(None) if rows is None else rows] = 0

    def reorder(self, perm):
        for r in list(self.rings.values()) + [m for q in self.mems.values() for m in q] + list(self.pr.values()):
            r.reorder(perm)
        for t in (self.kvf, *(self.dst or ())):
            if t is not None:
                t.copy_(t[perm].clone())
        if self.mem is not None:
            self.mem.copy_(self.mem[:, perm].clone())

    # ---------------------------------------------------------------- P
    def feat(self, k, b, st, av, e):
        A = self.E.m.transformer.adapter.weight.float() if self.fam == "huginn" else None
        if k == "h1":
            return st[1]
        if k == "e0":
            return self.x0 if e is None else e[:, 0].float()
        if k in ("at", "ml"):
            return sum(t[:self.Bd, 0].float() for t in (self.rec0.a if k == "at" else self.rec0.m))
        if k == "kv":
            return self.kvf.clone()
        assert self.fam == "huginn", k
        if k == "ah":
            return Fnn.linear(b, A[:, :self.H])
        if k == "ae":
            return Fnn.linear(e[:, 0].float(), A[:, self.H:])
        return (st[av] - st[av - 1]) - (st[av - 1] - st[av - 2])

    def base10(self, op, i, b, st, av, a):
        """fixed base predictor of the residual targets: ex (constant when nothing is carried)"""
        if op("t", "tr") not in ("rx", "rp") or av == a:
            return st[av]
        g = op.num("eg", .25)
        return st[av] + sum(g ** q for q in range(1, i - av + 1)) * (st[av] - st[av - 1])

    def newp(self, si, first, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, consumed):
        op = self.arm.p9[0 if first else 1]
        if not isinstance(op, Op10) or v is None:
            return super().newp(si, first, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, consumed)
        st = {**com, **tail}
        if not consumed:
            return st[avail]
        if op.kind == "p2e":
            if not op.on(i, si):
                return st[avail]
            if si not in self._J:
                t = op.arg[1]
                F0 = self.F_diag(0, b, e, pos, kmax) if "e" in t else None
                T = [0.0 * b, 0.0 * b]
                for n, w in enumerate(t):
                    if w == "e":
                        T[n] = F0 - b if n == 0 else self.F_diag(1, b, e, pos, kmax) - F0
                    elif w == "a":
                        T[n] = self.pred9(Op9("p2:1:" + ("x" if n == 0 else "b1")), si, b, v, e, pos, kmax)[0]
                self._J[si] = float(op.arg[0]) * (T[0] + T[1])
            return st[avail] + self._J[si]
        base = self.base10(op, i, b, st, avail, a)
        if si not in self._J:
            q, bb = self.mems[si], st[avail]
            f = self.feat(op("f"), bb, st, avail, e) if op("f") else None
            if op("sep"):
                key = [bb - st[max(avail - k, 0)] if max(avail - k, 0) in st else bb - st[avail - 1] for k in range(1, len(q) + 1)]
                r = [m.predict(kk, f, op) for m, kk in zip(q, key)]
                J, ok = torch.cat([t[0] for t in r]), torch.cat([t[1] for t in r])
            else:
                key = [bb - st[avail - 1]]
                J, ok = q[0].predict(key[0], f, op)
            self.agree[si], self.slots[si] = q[0].agree, q[0].sel
            self.stat.update(q[0].diag)
            self._J[si], self.obs[si] = (J, ok), (key, f, bb, avail)
        J, ok = self._J[si]
        k = i - avail - 1
        if not op.on(i, si):
            return base
        self.bad[(si, i)] = ~ok[k]
        p = base + torch.where(ok[k][:, None], J[k], 0.0)
        if op("sw"):                          # ORACLE against the sequential state of the same history
            t, q = teacher[i] - st[avail], p - st[avail]
            nt, nq = t.norm(dim=-1, keepdim=True), q.norm(dim=-1, keepdim=True)
            p = st[avail] + {"d": t * nq / nt.clamp_min(EPS), "m": q * nt / nq.clamp_min(EPS), "b": t}[op("sw")]
        return p

    # ---------------------------------------------------------------- H
    def A0(self, op, i, x, y, d, e, pos, kmax):
        k = op("A", "0")
        if k == "ab":
            u = unit(y - x)
            P = u * ((u * d).sum(-1, keepdim=True) / (1 + 1e-6))
            return op.num("g", 1) * (op.num("a") * P + op.num("b") * (d - P))
        if k == "id":
            return op.num("g", 1) * d
        if k == "fx":
            return op.num("g", 1) * self.LH("fx", i, x, y, d, e, pos, kmax)
        return torch.zeros_like(d)

    def direction(self, k, i, j, X, Y, d, pos):
        if k == "dp":
            return Y[j - 1] - X[j - 1]
        if k == "dd":
            return Y[j - 1] - (Y[j - 2] if j > 1 else X[0])
        if k in ("la", "lm"):
            return sum(t[:, 0].float() for t in [self.pick("a" if k == "la" else "m", l, [i]) for l in range(self.L)])
        if k == "ad":
            return Fnn.linear(d, self.E.m.transformer.adapter.weight[:, :self.H].float()) if self.fam == "huginn" else torch.zeros_like(d)
        if k in ("cy", "re"):
            p = self.pv.get(i)
            return torch.zeros_like(d) if p is None else (X[j] - p[0] if k == "cy" else Y[j] - p[1])
        if k == "rn":
            return self.rnd(d, pos + 7 * i)
        raise ValueError(k)

    def corr10(self, X, Y, a, W, S, si, e, pos, kmax):
        op, Xn = self.arm.h10, [X[0], Y[0]]
        zk, rs, A = op("z", "p"), op("rs"), op("A", "0")
        for j in range(1, W):
            i, x, y = a + j, X[j], Y[j]
            if not op.on(i, si, j + 1 <= S) or (op.la and j != W - 1):
                Xn.append(y)
                continue
            z = {"p": Xn[j], "r": Y[j - 1], "m": .5 * (Xn[j] + Y[j - 1])}.get(zk)
            if z is None:
                assert self.fam == "ouro" and zk in ("h2", "hm")
                z = Xn[j] if i != 3 else (Xn[1] if zk == "h2" else .5 * (Xn[1] + Xn[2]))
            if op("pm"):
                Xn.append(.5 * (y + self.py) if self.py is not None and i == self.arm.pdep and si == self.arm.psi else y)
                continue
            d = op.num("rho", 1) * (z - x)
            if A == "T":
                Xn.append(y + op.num("g", 1) * (self.F_diag(i, x + d, e, pos, kmax) - y))
                continue
            U = self.A0(op, i, x, y, d, e, pos, kmax)
            if op("u"):
                w, n1 = self.direction(op("u"), i, j, X, Y, d, pos), unit(y - x)
                n2 = d - (d * n1).sum(-1, keepdim=True) * n1
                w0 = w.norm(dim=-1, keepdim=True)
                q = w - (w * n1).sum(-1, keepdim=True) * n1
                q = q - (q * unit(n2)).sum(-1, keepdim=True) * unit(n2)
                good = (q.norm(dim=-1, keepdim=True) > 1e-3 * w0) & (w0 > 0) & (d.norm(dim=-1, keepdim=True) > 0)
                gm = op.num("gm") * (cos(d, w)[:, None] if op("cs") else 1.0)
                U = U + torch.where(good, gm * d.norm(dim=-1, keepdim=True) * unit(q), 0.0)
                self.used[("H", si, i)] = good[:, 0]
            if rs:
                U = U + self.pair_h(op, rs, i, si, x, y, d, e, pos, kmax)
            if op("ag"):
                U = U * self.agree.get(si, torch.ones_like(d[:, 0]))[:, None]
            if op("sw"):
                T = self.F_diag(i, x + d, e, pos, kmax) - y
                nT, nU = T.norm(dim=-1, keepdim=True), U.norm(dim=-1, keepdim=True)
                U = {"d": T * nU / nT.clamp_min(EPS), "m": U * nT / nU.clamp_min(EPS), "b": T}[op("sw")]
            Xn.append(V.retract(y + U, y) if V.NORM["on"] and A not in ("fx", "id") and not op("sw") else y + U)
        return torch.stack(Xn)

    def pair_h(self, op, rs, i, si, x, y, d, e, pos, kmax):
        S, R, ok = [], [], []
        c = i
        if rs == "nb":
            c = max([k for k in self.pv if k < i], default=None)
        p = self.pv.get(c) if rs != "tok" and c is not None else None
        if p is not None:                       # (x', y') the other evaluation of this depth in this token (for nb: of the nearest depth below)
            x0, y0 = (x, y) if c == i else (self.evin[c], self.raw_[c])
            s = p[0] - x0
            S.append(s[:, None]), R.append((p[1] - y0 - self.A0(op, i, x0, y0, s, e, pos, kmax))[:, None]), ok.append((s.norm(dim=-1) > 0)[:, None])
        P, ix = self.pr.get("H"), None
        if P is not None and i in self.pix:
            n = self.pix[i]
            S.append(P.S[n]), R.append(P.R[n]), ok.append(P.ok[n])
            if op("id") and self.slots.get(si) is not None:
                assert len(S) == 1 and P.M == self.mems[si][0].M, "slot reuse needs aligned memories"
                ix = self.slots[si]
        if not S:
            return torch.zeros_like(d)
        S, R, ok = (torch.cat(t, 1) for t in (S, R, ok))
        ix, c, fr, any_ = span(d, S, ok, int(op("n", 4)), *(ix or ()))
        if op("sh"):
            R = R.roll(3, 1) if R.shape[1] > 1 else R.roll(1, 0)
        r = (c[..., None] * take(R, ix)).sum(1)
        r = r * (fr if op("rg", "e") == "e" else float(op("rg")))
        r = clipto(r, op.num("cap", .5) * d.norm(dim=-1))
        self.used[("H", si, i)] = any_
        self.stat["pfr"] = fr[:, 0]
        return torch.where(any_[:, None], r, 0.0)

    # ---------------------------------------------------------------- KV
    def LB10(self, tr, deps, x, d, e, pos, kmax, layers):
        k, *rf = tr.split("+")
        if k != "in":
            return self.LB(k, deps, x, d, e, pos, kmax, layers, tuple((t[0], int(t[1:])) for t in rf))
        E, n = self.E, len(deps)
        dr = d.reshape(n * self.Bd, 1, -1)
        dr = Fnn.linear(dr, E.m.transformer.adapter.weight[:, :self.H].float()) if self.fam == "huginn" else dr
        res, sh = {}, (n, self.Bd, E.nkv, E.hd)
        for l in layers:
            r = self.pick("r", l, deps)
            (k1, v1), (k0, v0) = E.proj(l, (r.float() + dr).to(E.dtype)), E.proj(l, r)
            res[l] = (self.rotk((k1 - k0).view(sh)), (v1 - v0).view(sh))
        return res

    def rope10(self, pos):
        self._rh = LK.Rig.__new__(LK.Rig)
        self._rh.E, self._rh.fam = self.E, self.E.fam
        self._rh.set_rope(pos[:, None])

    def unrot(self, k):
        return self._rh.rot(k[:, None], inv=True)[:, 0]

    def obs_kv(self, op, i, e, pos, kmax):
        """residual K, V response of the observed pair of depth i at its last evaluated input: s, [B,2,Lr,nkv,hd] pre-RoPE"""
        p, L, k0 = self.pv[i], self.RLs(op), self.last
        s = p[0] - self.evin[i]
        dK, dV = (torch.stack([p[2 + n][l].float() - k0[n][l, i].float() for l in L]) for n in (0, 1))      # [Lr,B,nkv,hd]
        D = self.LB10(op("tr", "dl"), [i], self.evin[i][None], s[None], e, pos, kmax, L)
        dK, dV = dK - op.num("gk", .5) * torch.stack([D[l][0][0] for l in L]), dV - op.num("gv", .5) * torch.stack([D[l][1][0] for l in L])
        return s, torch.stack([self.unrot(dK), dV]).permute(2, 0, 1, 3, 4)

    def RLs(self, op):
        return sorted(op.rng("RL") or range(self.L))

    def write10(self, com, teacher, e, pos, kmax):
        op, E, dep = self.arm.k10, self.E, self.k_deps
        if not dep:
            return
        self.nK += len(dep)
        self.rope10(pos)
        n, sh, idx = len(dep), (len(dep), self.Bd, E.nkv, E.hd), self._kidx
        zk = op("zk", "p")
        z = [com[i] if zk in ("p", "h") else (self.raw_[i - 1] if zk == "r" else (com[2] if i == 3 else com[i])) for i in dep]
        x, z = torch.stack([self.evin[i] for i in dep]), torch.stack(z)
        d = (op.num("zr", .5) if zk == "h" else 1.0) * (z - x)
        z = x + d if zk == "h" else z
        skip = op.rng("LX") or set()
        L = [l for l in range(self.L) if (op.lay is None or l in op.lay) and l not in skip]
        old = lambda l: (E.Ks[l].index_select(0, idx).float(), E.Vs[l].index_select(0, idx).float())  # noqa: E731
        kvs = [w for w in "KV" if w in op.kv]
        if op("ex") or op("sw"):
            if op("ex") == "hs":
                T = tuple(t[:, dep] for t in self.teacher_kv)
            else:
                s = self._keep()
                E.lanes = tuple(dep)
                self.group(dep[0], z, e, pos, kmax, oracle=True)
                E.lanes = None
                T = tuple(t[:, dep].clone() for t in (E.Ks, E.Vs))
                self._put(s)
        if op("ex"):
            for l in L:
                for w, B_, t in (("K", E.Ks, T[0]), ("V", E.Vs, T[1])):
                    if w in kvs:
                        B_[l].index_copy_(0, idx, t[l].to(E.dtype))
            return
        if op("pm"):
            if self.py is not None and self.arm.pdep in dep:
                j = self.arm.pdep
                for l in L:
                    for w, B_, p in (("K", E.Ks, E.Kp), ("V", E.Vs, E.Vp)):
                        if w in kvs:
                            B_[l, j] = (.5 * (B_[l, j].float() + p[l].float())).to(E.dtype)
            return
        exact0 = 0 in L and op("l0", "1") == "1"
        new_, Lr = {}, [l for l in L if l > 0 or not exact0]
        if exact0:
            k0, v0 = E.proj(0, self.enter(z, e))
            new_[0] = (self.rotk(k0.view(sh)), v0.view(sh))
        grp = op.rng("LG") or set()
        gl = lambda l: (op.num("g2k" if l in grp else "gk", .5), op.num("g2v" if l in grp else "gv", .5))  # noqa: E731
        if not op("rs") and not op("sw"):       # a layer whose K and V gains are both 0 keeps its stored values: no projection, no write (bitwise the same)
            Lr = [l for l in Lr if any(gl(l))]
        ag = torch.stack([self.agree.get(self.lastw[i], torch.ones_like(d[0, :, 0])) for i in dep])[..., None, None] if op("ag") else 1.0
        extra = {}
        rs = op("rs")
        if rs:
            RL = self.RLs(op)
            for m_, i in enumerate(dep):
                if i not in self.pix:
                    continue
                S, Q, ok, ix, P = [], [], [], None, self.pr.get("K")
                if rs != "tok" and i in self.pv:
                    s, q = self.obs_kv(op, i, e, pos, kmax)
                    self._okv[i] = (s, q)
                    S.append(s[:, None]), Q.append(q[:, None]), ok.append((s.norm(dim=-1) > 0)[:, None])
                if P is not None:
                    k = self.pix[i]
                    S.append(P.S[k]), Q.append(P.Q[k]), ok.append(P.ok[k])
                    sl = self.slots.get(self.lastw[i])
                    if op("id") and sl is not None:
                        assert len(S) == 1 and P.M == self.mems[self.lastw[i]][0].M
                        ix = sl
                if not S:
                    continue
                S, Q, ok = (torch.cat(t, 1) for t in (S, Q, ok))
                if op("sh"):
                    Q = Q.roll(3, 1) if Q.shape[1] > 1 else Q.roll(1, 0)
                ix, c, fr, any_ = span(d[m_], S, ok, int(op("n", 4)), *(ix or ()))
                r = (c.view(*c.shape, 1, 1, 1, 1) * take(Q, ix)).sum(1)                     # [B,2,Lr,nkv,hd]
                self.used[("K", None, i)] = any_
                self.stat["kfr"] = fr[:, 0]
                g = [fr[..., None] if op(k_, "e") == "e" else float(op(k_)) for k_ in ("rk", "rv")]
                rk, rv = self.unrot_inv(r[:, 0].transpose(0, 1)) * g[0], r[:, 1].transpose(0, 1) * g[1]     # [Lr,B,nkv,hd]
                extra[m_] = {l: (rk[t], rv[t]) for t, l in enumerate(RL)}
        if Lr:
            D = self.LB10(op("tr", "dl"), dep, x, d, e, pos, kmax, Lr) if any(g for l in Lr for g in gl(l)) else {l: (0.0, 0.0) for l in Lr}
            for l in Lr:
                (k0, v0), (gk, gv) = old(l), gl(l)
                dk, dv = torch.zeros_like(k0) + gk * D[l][0], torch.zeros_like(v0) + gv * D[l][1]
                for m_, q in extra.items():
                    if l in q:
                        dk[m_] += q[l][0]
                        dv[m_] += q[l][1]
                new_[l] = (k0 + ag * dk, v0 + ag * dv)
        if op("sw"):
            for w in (0, 1):
                if op("sw")[1:] and "KV"[w] not in op("sw"):
                    continue
                o = {l: old(l)[w] for l in new_}
                A = {l: new_[l][w] - o[l] for l in new_}
                X = {l: T[w][l].float() - o[l] for l in new_}
                nA, nT = (sum(t.pow(2).sum((-1, -2), keepdim=True) for t in q.values()).sqrt() for q in (A, X))
                for l in new_:
                    t = {"d": X[l] * nA / nT.clamp_min(EPS), "m": A[l] * nT / nA.clamp_min(EPS), "b": X[l]}[op("sw")[0]]
                    new_[l] = tuple(o[l] + t if m_ == w else new_[l][m_] for m_ in (0, 1))
        for l, (kn, vn) in new_.items():
            if "K" in op.kv:
                E.Ks[l].index_copy_(0, idx, kn.to(E.dtype))
            if "V" in op.kv:
                E.Vs[l].index_copy_(0, idx, vn.to(E.dtype))

    def unrot_inv(self, k):
        """RoPE at the current position; k [n,B,nkv,hd] pre-RoPE"""
        return self.rotk(k)

    # ---------------------------------------------------------------- one token
    def run9(self, h0, e, pos, kmax):
        return self.run10(h0, e, pos, kmax)

    def run10(self, h0, e, pos, kmax):
        arm, D, E = self.arm, self.D, self.E
        if arm.mix is not None:
            h0 = arm.mix * h0 + (1 - arm.mix) * self.mem[D]
        self.cerr, self.bad, self.lane_log, self.used, self.stat = [], {}, {}, {}, {}
        self.lrec, self.pv, self._J, self.x0 = {}, {}, {}, h0
        self.agree, self.slots, self.obs, self.px, self.py, self._okv, self.rec0 = {}, {}, {}, None, None, {}, None
        oracleP = bool(arm.orc) or (arm.pop is not None and arm.pop.kind in P_ORACLE) or bool(arm.kinds & set(P_ORACLE))
        teacher = self.teacher(h0, e, pos, kmax) if oracleP or self.diag or arm.exact_hs else None
        self.hs = teacher
        com, tail, src, step, seen, evin, raw, pin, cur, ln, push = {0: h0}, {}, {}, {}, set(), {}, {}, {}, 0, 0, []
        self.evin, self.raw_, self.lastw = evin, raw, {}
        w1 = next((si for si, (_, W, _) in enumerate(arm.segs) if W > 1), None)
        allY = {}
        for si, (a, W, S) in enumerate(arm.segs):
            for i in range(cur + 1, a + 1):
                com[i] = com[cur]
            b = com[a]
            v = b - com[a - 1] if a >= 1 else None
            X, prov, avw = [b], [("commit", a)], a
            for k in range(1, W + 1):
                i = a + k
                if i in tail:
                    X.append(tail[i])
                    prov.append((f"carry r{src[i]}", i))
                    continue
                avail = max([t for t in tail if t < i], default=a)
                if arm.p9 is not None:
                    p = self.newp(si, si == w1, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, i < a + W)
                elif arm.pop is not None:
                    p = self.predict8(si, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, i < a + W)
                elif arm.pred == "cl" and tail:
                    p = tail[max(t for t in tail if t < i)] if any(t < i for t in tail) else b
                elif arm.pred in ("lin", "geo") and v is not None:
                    p = b + (float(k) if arm.pred == "lin" else sum(0.5 ** m for m in range(1, k + 1))) * v
                else:
                    p = b
                if i in arm.orc and i < a + W:
                    p, self.bad[i] = swap(b, p, teacher[i], arm.orc[i])
                X.append(p)
                prov.append((f"pred {arm.fields[2] or 'c'}", i))
                if i < a + W:
                    pin[i], avw = p, avail
            XL, X = X, torch.stack(X)
            if arm.two:
                for i in range(a, a + W):
                    if i in evin:
                        self.pv[i] = (evin[i], raw[i], E.Ks[:, i].clone(), E.Vs[:, i].clone())
            if arm.need_res and a == 0:
                self._acc = [torch.zeros_like(b), torch.zeros_like(b)]
            rec = E.rec = Rec() if (arm.need_rec or self.tap is not None) else None
            Xe = X[:W]
            if arm.pb10 and si == arm.psi:
                x3, b0 = XL[W - 1], (tail[avw] if avw in tail else com[avw])
                if arm.pb10 == "anc":
                    self.px = b0
                else:
                    J, v0 = x3 - b0, (b0 - ({**com, **tail}[avw - 1]))
                    J = torch.where(J.norm(dim=-1, keepdim=True) > 0, J, v0)
                    self.px = x3 + float(arm.pb10[4:]) * J
                E.lanes, E.probe = tuple(range(a, a + W)) + (arm.pdep,), True
                Yp = self.group(a, torch.cat([Xe, self.px[None]]), e, pos, kmax)
                E.lanes, E.probe = None, False
                Y, self.py = Yp[:W], Yp[W]
                self.pv[arm.pdep] = (self.px, self.py, E.Kp, E.Vp)
            elif arm.pbs and si == 1:
                if arm.pbs == "h1":
                    self.px = b
                else:
                    J, ok = self.pred9(arm.pb, "pb", b, v, e, pos, kmax) if arm.pb.kind in ("p1", "p2") else (arm.pb.g() * v, None)
                    if ok is not None:
                        J = torch.where(ok[:, None], J, 0.0)
                        self.bad["pb"] = ~ok
                    if arm.pbrand:
                        w = self.rnd(J, pos)
                        w = w - (w * unit(J)).sum(-1, keepdim=True) * unit(J)
                        J = J.norm(dim=-1, keepdim=True) * unit(w)
                    self.px = XL[2] + J if arm.p9 is not None or arm.pop is not None else b + J
                E.lanes, E.probe = tuple(range(a, a + W)) + (3,), True
                Yp = self.group(a, torch.cat([Xe, self.px[None]]), e, pos, kmax)
                E.lanes, E.probe = None, False
                Y, self.py = Yp[:W], Yp[W]
            elif arm.dx is not None and si == 0:
                Y = self.delayed(Xe, pos, kmax)
            else:
                Y = self.group(a, Xe, e, pos, kmax)
            E.rec = None
            if rec is not None:
                for j in range(W):
                    self.lrec[a + j] = (rec, j)
                if si == 0:
                    self.rec0 = rec
            if arm.need_res and a == 0:
                u = b + self._acc[0] + self._acc[1]
                sc = self.E.m.model.norm.weight.float() * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + 1e-6)
                self.res, self._acc = [sc * t for t in self._acc], None
            if si in self.rings and W > 1:
                t = max(tail, default=a)
                st = {**com, **tail}
                if arm.ring_m[si][1] == "y":
                    assert self.static or torch.equal(X[1], b), "w = y3 - h1 needs p2 = h1"
                    push.append((si, v, Y[1] - b))
                else:
                    push.append((si, st[t] - st[t - 1], Y[t - a] - st[t]))
            if "pb" in self.rings and si == 1:
                push.append(("pb", v, (Y[1] if arm.ring_m["pb"][1] == "y" else Y[0]) - b))
            for j in range(W):
                evin[a + j], raw[a + j], self.lastw[a + j] = XL[j], Y[j], si
            allY[si] = (a, Y)
            if arm.h10 is not None:
                Z = self.corr10(X, Y, a, W, S, si, e, pos, kmax)
            elif arm.h9 is not None:
                Z = self.corr9(X, Y, a, W, S, si, e, pos, kmax)
            elif arm.hop is not None:
                Z = self.correct8(X, Y, a, W, S, si, e, pos, kmax)
            else:
                ps = torch.stack([step.get(a + j, torch.zeros_like(b)) for j in range(W)]) if any(a + j in step for j in range(W)) else None
                Z = self.correct(X, Y, a, W, ps, si, e, pos, kmax)
            if self.diag:
                self._log(ln, X, Y, Z, a, W, b, teacher, e, pos, kmax)
                if si == w1:
                    J = X[W - 1 if self.fam == "ouro" else 1] - b
                    for q, t in (("h2", Y[0] - b), ("y3", Y[1] - b)):
                        self.stat[f"cos_{q}"], self.stat[f"rat_{q}"] = cos(J, t), J.norm(dim=-1) / t.norm(dim=-1).clamp_min(EPS)
            if self.tap is not None:
                self.tap(dict(si=si, a=a, W=W, S=S, X=X, Y=Y, Z=Z, com=com, tail=tail, seen=set(seen), e=e, pos=pos, kmax=kmax, v=v, h0=h0, avail=avw))
            ln += W
            if self.trace is not None:
                self.trace.append({"round": si, "depths": list(range(a, a + W)) + ([arm.pdep] if arm.pb10 and si == arm.psi else [3] if arm.pbs and si == 1 else []),
                                   "inputs": prov[:W], "commit": list(range(a + 1, a + S + 1)), "re_eval": [i for i in range(a, a + W) if i in seen]})
            seen |= set(range(a, a + W))
            for j in range(W):
                step[a + j] = Y[j] - X[j]
            for j in range(1, S + 1):
                com[a + j] = Z[j]
            tail = {} if arm.cold else {a + j: Z[j] for j in range(S + 1, W + 1)}
            src = {i: si for i in tail}
            cur = a + S
        for i in range(cur + 1, D + 1):
            com[i] = com[cur]
        self.com = com
        if arm.k10 is not None:
            self.last = self._keep() if arm.k10("rs") else None
            self.write10(com, teacher, e, pos, kmax)
        elif arm.k9 is not None:
            self.write9(evin, com, e, pos, kmax)
        elif arm.kop is not None:
            self.kv_write(evin, com, e, pos, kmax)
        xc = torch.stack([com[i] for i in range(D + 1)])
        if self.mem is not None and self.own_mem and arm.need_mem:
            self.mem.copy_(xc)
        for si, v_, w_ in push:
            self.rings[si].push(v_, w_)
        self.remember(allY, pin, com, e, pos, kmax)
        return {"final": com[D], "xc": xc, "pin": pin}

    def delayed(self, X, pos, kmax):
        """first call of the token with the lane (depth 3, previous token, its adopted input z) beside depth 0"""
        E, (dx, dy, dz, ok), B = self.E, self.dst, self.Bd
        pp = (pos - 1).clamp_min(0)
        E.lanes, E.probe, E.lane_pos = (0, 3), True, (pos, pp)
        posids = torch.cat([pos, pp]).view(-1, 1)
        ctx, _, _ = E.group_ctx(0, 2, pos, kmax)
        ctx.posids = posids
        y = E.core(0, torch.cat([X[0], dz])[:, None].to(E.dtype), None, posids, ctx, E._pe(E._dummy(1, 2 * B), posids))[:, 0].float().view(2, B, -1)
        E.lanes, E.probe, E.lane_pos = None, False, None
        self.nF += 1
        self.lane_evals += 2
        if "k" in self.arm.dx:
            ar, p = torch.arange(B, device=E.dev), E.bidx[3]
            for bank, new_ in ((E.Kb, E.Kp), (E.Vb, E.Vp)):
                bank[:, p, ar, :, pp] = torch.where(ok[:, None, None, None], new_.permute(1, 0, 2, 3), bank[:, p, ar, :, pp])
        if self.arm.dxh:
            s, q = torch.where(ok[:, None], dz - dx, 0.0), y[1] - dy
            q = q - self.A0(self.arm.h10, 3, dx, dy, s, None, pos, kmax)
            self.pr["H"].push(s[None], torch.where(ok[:, None], q, 0.0)[None])
        return y[:1]

    def remember(self, allY, pin, com, e, pos, kmax):
        """request memory is written only after the token is finished; everything stored was observed in this approximate run"""
        arm, w1 = self.arm, min(self.arm.win, default=None)
        for si, q in self.mems.items():
            op, (key, f, bb, av), (a, Y) = arm.p9[0 if si == w1 else 1], self.obs[si], allY[si]
            t, K = op("t", "tr"), arm.win[si][1]
            if t == "tx":
                W = torch.stack([self.F_diag(av + k - 1, com[av + k - 1], e, pos, kmax) - bb for k in range(1, K + 1)])
            elif t == "o":
                W = (Y[av - a] - bb)[None].expand(K, -1, -1)
            elif t in ("tr", "tc"):
                W = torch.stack([(Y[av + k - 1 - a] if t == "tr" else com[av + k]) - bb for k in range(1, K + 1)])
            else:
                W = torch.stack([Y[av + k - 1 - a] - (self._ex(op, av, k, bb, key[0], a) if t == "rx" else pin[av + k]) for k in range(1, K + 1)])
            for n, m in enumerate(q):
                m.push(key[n], W[n:n + 1] if op("sep") else W, f)
        if self.dst is not None:
            for t, w in zip(self.dst, (self.evin[3], self.raw_[3], com[3])):
                t.copy_(w)
            self.dst[3].fill_(True)
        if "H" in self.pr and not arm.dxh:
            op = arm.h10
            s, r = [], []
            for i in arm.pair_deps:
                x, y = self.evin[i], self.raw_[i]
                p = (com[i], self.F_diag(i, com[i], e, pos, kmax)) if arm.srcz else self.pv[i]
                s.append(p[0] - x)
                r.append(p[1] - y - self.A0(op, i, x, y, s[-1], e, pos, kmax))
            self.pr["H"].push(torch.stack(s), torch.stack(r))
        if "K" in self.pr:
            q = [self._okv[i] if i in self._okv else self.obs_kv(arm.k10, i, e, pos, kmax) for i in arm.pair_deps]
            self.pr["K"].push(torch.stack([t[0] for t in q]), torch.stack([t[1] for t in q]))
        if self.kvf is not None:
            dV = (self.E.Vs[:, 2].float() - self.E.Vs[:, 1].float()).flatten(2)                   # [L,B,nkv*hd]; V carries no rotation
            self.kvf.copy_(torch.einsum("lbh,lhk->bk", dV, self.kvP))

    def _ex(self, op, av, k, bb, v, a):
        g = op.num("eg", .25)
        return bb if av == a else bb + sum(g ** q for q in range(1, k + 1)) * v
