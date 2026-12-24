"""lf_v9 executor: J_pred, J_corr, J_KV operators (docs/LF_V9_J_PRED_CORR_KV.md). Extends lf_v8_rig without changing it.

Arm   name=<sched>|<H>|<P>|<K>|<mods>[@<hist>]     every lf_v8 string keeps its meaning (field order H,P,K; combination bits are reported P,H,K)
extra masks: '/L0-3' core layers | '/cb' the lane whose output becomes the next anchor | '/zh' (Ouro, depth 3) adopted input z3 = h2 instead of y3
P   <first>&<later>   first folded window & later windows (one entry = both; lf_v8 operators may be used on either side)
    p1:<g>:<M>:<var>[:<tgt>][/hz]  J v from the last M tokens of the SAME request. var nn (ridge on the 4 most similar v_j) | mean | last | shuf
         (pairing broken). g number, or e / e*<c> = explained fraction of v (times c). tgt h (w = h2 - h1) | y (w = y3 - h1, Ouro)
         later windows (Huginn): b deepest carry of depth j, v = last difference, w = F_j(b) - b as really evaluated in that round
    p2:<g>:<terms>[/hz]  J v = F0~ - h1 from the R1 record with its branches held fixed. terms x (input h0 -> h1) | b<t> (first attention re-read
         with bank t instead of bank 0 at the query input h1) | xb<t> | r<t> (first attention fully re-evaluated: input and bank)
    /hz  horizon k gets sum_{q=1..k} g^q J v instead of g J v
H   L operators on d = z - x:  fx:<g>[:<refs>] finite change with fixed branches | sk:<g> its derivative | ad:<g> adapter only (Huginn)
    refs a<l>, m<l> joined by '+': branches re-evaluated at the changed state.   /nc: d from the uncorrected outputs, all lanes in one batch
    sc:<g>:<L>[:<guard>]  two observed points of the same depth (this and the previous evaluation in this token)
    pr:<g>:<L>[:<guard>]  the same with the probe lane;  pr2 use the probe output | prm mean of the two outputs
    L = 0 | fx | sk | dl (K only), optional '*gain'.  guard raw | clip (a in [-1,1]) | cos (cos^2 < .1 -> L)
K   fx:<g>[:<refs>] | sk:<g> | sc:<g>:<L>[:<guard>] | pr:<g>:<L>[:<guard>] | pr2 | prm.  Layer 0 is always re-projected exactly at the adopted
    input unless '/n0' (then the formula is used there too)
mods pb=<P op>  Ouro R2 gets a 5th lane: depth 3 at h1 + J v | pb=~<P op> random direction of the same length | pb=h1 (main input is p3)
All cross-token state (mem, rings) is preallocated and updated in place, so a replayed CUDA graph carries it.
"""
from __future__ import annotations

import hashlib
import json

import torch
import torch.nn.functional as Fnn

from . import corrop_v3 as V
from . import lf_v2_kv as LK
from . import lf_v3_engine, lf_v4_engine, lf_v7_rig, lf_v8_rig, lf_v9_engine
from .lf_v7_rig import EPS, swap
from .lf_v8_rig import ALLOW, P7, P_MEM, P_ORACLE, Arm8, Op, Rig8, cos, unit  # noqa: F401
from .lf_v9_engine import Rec

H9 = ("fx", "sk", "ad", "sc", "pr", "pr2", "prm")
K9 = ("fx", "sk", "sc", "pr", "pr2", "prm")


class Op9(Op):
    def __init__(self, s):
        keep, self.fl, self.lay = [], set(), None
        p = s.split("/")
        for m in p[1:]:
            if m in ("zh", "hz", "nc", "n0", "cb"):
                self.fl.add(m)
            elif m[0] == "L":
                lo, _, hi = m[1:].partition("-")
                self.lay = set(range(int(lo), int(hi or lo) + 1))
            else:
                keep.append(m)
        super().__init__("/".join(p[:1] + keep))
        self.raw = s

    def g(self, i=0):
        return float(self.arg[i]) if len(self.arg) > i else 1.0

    def refs(self, i=1):
        return tuple((t[0], int(t[1:])) for t in self.arg[i].split("+")) if len(self.arg) > i and self.arg[i] else ()

    def lin(self):
        """(kind, gain, guard) of the linear part of a two-point operator"""
        k, _, g = self.arg[1].partition("*")
        assert k in ("0", "fx", "sk", "dl"), self.raw
        return k, float(g or 1), self.arg[2] if len(self.arg) > 2 else "raw"


def kind(s):
    return s.split("/")[0].split(":")[0]


class Arm9(Arm8):
    def __init__(self, s, D):
        name, _, body = s.partition("=")
        body, _, hist = body.partition("@")
        p = (body.split("|") + [""] * 5)[:5]
        h, pr, k = p[1], p[2], p[3]
        mods = [m for m in p[4].split(",") if m]
        pb = [m[3:] for m in mods if m.startswith("pb=")]
        p8 = list(p)
        p8[4] = ",".join(m for m in mods if not m.startswith("pb="))
        nh = kind(h) in H9 or "/zh" in h or "/cb" in h or (h and kind(h) in ("a", "pp", "T") and "/L" in h)
        nk = kind(k) in K9 or "/zh" in k or "/L" in k
        first, amp, later = pr.partition("&")
        np_ = bool(amp) or kind(first) in ("p1", "p2")
        p8[1], p8[2], p8[3] = ("a:0" if nh else h), ("" if np_ else pr), ("l0" if nk else k)
        super().__init__(f"{name}=" + "|".join(p8) + (f"@{hist}" if hist else ""), D)
        self.raw, self.fields = s, p
        self.h9, self.k9 = Op9(h) if nh else None, Op9(k) if nk else None
        if nh:
            self.hop = None
        self.kop = self.k9 if nk else self.kop
        mk = lambda t: None if t in ("", "c") else (t if t in P7 else Op9(t))  # noqa: E731
        self.p9 = (mk(first), mk(later if amp else first)) if np_ else None
        self.pbs, self.pb, self.pbrand = (pb[0] if pb else None), None, False
        if self.pbs:
            assert self.sched == "O13" and len(pb) == 1, s
            self.pbrand = self.pbs[0] == "~"
            self.pb = None if self.pbs == "h1" else Op9(self.pbs.lstrip("~"))
            self.lanes += 1
        ops = [o for o in (*(self.p9 or ()), self.pb) if isinstance(o, Op9)]
        for o in ops:
            assert o.kind in ("p1", "p2") + lf_v8_rig.P_ONLINE + P_ORACLE, s
            self.need_mem |= o.kind in P_MEM
        self.kinds = {o.kind for o in ops}
        ho = [o for o in (self.h9, self.k9) if o is not None]
        self.two = any(o.kind == "sc" for o in ho)                       # keeps the previous evaluation of re-evaluated depths
        ln = {o.lin()[0] for o in ho if o.kind in ("sc", "pr")}
        self.need_rec = "p2" in self.kinds or any(o.kind in ("fx", "sk") for o in ho) or bool(ln & {"fx", "sk"})
        self.ring_m = {}                                                # window -> (length, target)
        if self.p9:
            w1 = next(si for si, (a, W, _) in enumerate(self.segs) if W > 1)
            for si in range(w1, len(self.segs)):
                o = self.p9[0 if si == w1 else 1]
                if isinstance(o, Op9) and o.kind == "p1":
                    self.ring_m[si] = (int(o.arg[1]), o.arg[3] if len(o.arg) > 3 else "h")
        if self.pb is not None and self.pb.kind == "p1":
            self.ring_m["pb"] = (int(self.pb.arg[1]), self.pb.arg[3] if len(self.pb.arg) > 3 else "h")
        if any(o.kind in ("pr", "pr2", "prm") for o in ho):
            assert self.pbs, s
        self.online = (self.hist == "own" and not self.diag and not self.orc and not any(o.kind in P_ORACLE for o in ops)
                       and not (self.pop is not None and self.pop.kind in P_ORACLE) and not (self.hop is not None and self.hop.kind == "T")
                       and not (self.h9 is not None and self.h9.kind == "T") and not (self.kop is not None and self.kop.kind == "cond"))


def arm_id9(arm, impl, dtype):
    src = b"".join(open(m.__file__, "rb").read() for m in (lf_v3_engine, lf_v4_engine, lf_v7_rig, lf_v8_rig, lf_v9_engine)) + open(__file__, "rb").read()
    return hashlib.sha256(json.dumps([arm.fields, impl, dtype]).encode() + src).hexdigest()[:12]


# -------------------------------------------------------------------------------------------------------- request memory
def solve_spd(G, b):
    """G [B,n,n] SPD (ridge added), b [B,n]; elimination without pivoting, no LAPACK call -> CUDA-graph safe"""
    n = G.shape[-1]
    A = torch.cat([G, b[..., None]], -1)
    for i in range(n):
        A = torch.cat([A[:, :i], (A[:, i] / A[:, i, i, None])[:, None], A[:, i + 1:]], 1)
        f = A[:, :, i].clone()
        f[:, i] = 0
        A = A - f[..., None] * A[:, i][:, None]
    return A[..., -1]


class Ring:
    """per request: the last M pairs (observed change v_j, what followed w_j)"""

    def __init__(self, B, M, H, dev):
        self.M = M
        self.V, self.W = torch.zeros(B, M, H, device=dev), torch.zeros(B, M, H, device=dev)
        self.ok = torch.zeros(B, M, dtype=torch.bool, device=dev)
        self.ptr = torch.zeros(1, dtype=torch.long, device=dev)
        self.diag = None

    def state(self):
        return self.V, self.W, self.ok, self.ptr

    def push(self, v, w):
        i = self.ptr % self.M
        nv = v.norm(dim=-1)
        ok = (nv > 0) & torch.isfinite(nv) & torch.isfinite(w).all(-1)
        self.V.index_copy_(1, i, torch.where(ok[:, None], v, 0.0)[:, None])
        self.W.index_copy_(1, i, torch.where(ok[:, None], w, 0.0)[:, None])
        self.ok.index_copy_(1, i, ok[:, None])
        self.ptr += 1

    def reset(self, rows=None):
        if rows is None:
            self.ok.zero_(), self.ptr.zero_(), self.V.zero_(), self.W.zero_()
        else:
            self.ok[rows] = False

    def reorder(self, perm):
        for t in (self.V, self.W, self.ok):
            t.copy_(t[perm].clone())

    def jv(self, v, g, var):
        """-> damped J v [B,H], has-prediction mask"""
        nv = v.norm(dim=-1, keepdim=True)
        if var == "last":
            i = (self.ptr - 1) % self.M
            w, ok = self.W.index_select(1, i)[:, 0], self.ok.index_select(1, i)[:, 0]
            self.diag = {"plen": w.norm(dim=-1) / nv[:, 0].clamp_min(EPS)}
            return float(g) * w, ok
        nj = self.V.norm(dim=-1, keepdim=True)
        U = self.V / nj.clamp_min(EPS)
        c = (U @ (v / nv.clamp_min(EPS))[..., None])[..., 0].masked_fill(~self.ok, -1.0)
        s, ix = c.topk(4, dim=1)
        keep = (s > 0) & (nv > 0)
        k = keep.float()[..., None]
        gx = lambda t, i: t.gather(1, i[..., None].expand(-1, -1, t.shape[-1]))  # noqa: E731
        Un = gx(U, ix) * k
        jx = (ix + 3) % torch.clamp(self.ptr, 1, self.M) if var == "shuf" else ix
        w = gx(self.W, jx) * k
        nw = w.norm(dim=-1)
        cnt = keep.sum(1)
        if var == "mean":
            J, f = w.sum(1) / cnt.clamp_min(1)[:, None], None
        else:
            G = Un @ Un.transpose(1, 2) + 0.01 * torch.eye(4, device=v.device)[None]
            co = solve_spd(G, (Un @ v[..., None])[..., 0])
            J = ((w / gx(nj, jx).clamp_min(EPS)).transpose(1, 2) @ co[..., None])[..., 0]
            med = nw.sort(1, descending=True).values.gather(1, ((cnt - 1).clamp_min(0) // 2)[:, None])
            nJ = J.norm(dim=-1, keepdim=True)
            J = J * torch.clamp(med / nJ.clamp_min(EPS), max=1.0)
            res = ((Un.transpose(1, 2) @ co[..., None])[..., 0] - v).norm(dim=-1, keepdim=True) / nv.clamp_min(EPS)
            f = (1 - res ** 2).clamp(0, 1)
            self.diag = {"pres1": res[:, 0], "plen": J.norm(dim=-1) / nv[:, 0].clamp_min(EPS), "psim": s[:, 0]}
        if str(g)[0] == "e":
            J = J * f * float(str(g)[2:] or 1)
        else:
            J = J * float(g)
        ok = (cnt > 0) & torch.isfinite(J).all(-1)
        return torch.where(ok[:, None], J, 0.0), ok


def jnorm(mod, x, dx):
    """derivative of the model's RMSNorm at x along dx"""
    x, dx = x.float(), dx.float()
    s = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
    return mod.weight.float() * s * (dx - x * (x * dx).mean(-1, keepdim=True) * s ** 2)


def two_point(d, s, g):
    """a = <s,d>/<s,s> and the validity mask of the observed direction"""
    ss, sd = (s * s).sum(-1, keepdim=True), (s * d).sum(-1, keepdim=True)
    ok = ss > 1e-20
    a = torch.where(ok, sd / ss.clamp_min(1e-30), 0.0)
    if g == "clip":
        a = a.clamp(-1, 1)
    elif g == "cos":
        ok = ok & (sd ** 2 >= 0.1 * ss * (d * d).sum(-1, keepdim=True))
        a = torch.where(ok, a, 0.0)
    return a, ok[..., 0]


class Rig9(Rig8):
    def __init__(self, E, arm, ret=None, mem=None):
        super().__init__(E, arm, ret, mem)
        self.rings = {}
        for si, (M, _) in arm.ring_m.items():
            self.rings[si] = Ring(E.B, M, E.H, E.dev)
        self.tap = None                    # diagnostics callback(stage, dict)
        self.stat = {}
        if arm.k9 is not None:
            self.k_deps = [i for i in arm.stale if arm.k9.deps is None or i in arm.k9.deps]
            self._kidx = torch.tensor(self.k_deps, device=E.dev, dtype=torch.long)

    def states(self):
        """every tensor that is carried from token to token"""
        return ([self.mem] if self.mem is not None else []) + [t for r in self.rings.values() for t in r.state()]

    def reset(self):
        for r in self.rings.values():
            r.reset()

    # ---------------------------------------------------------------- fixed-branch transport through the recorded evaluation
    def pick(self, w, l, deps):
        t = []
        for i in deps:
            q, j = self.lrec[i]
            t.append(getattr(q, w)[l][j * self.Bd:(j + 1) * self.Bd])
        return t[0] if len(t) == 1 else torch.cat(t)

    def enter(self, x, e):
        """loop input x [n,B,H] -> input of the first core layer"""
        n = x.shape[0]
        h = x.reshape(n * self.Bd, 1, -1).to(self.E.dtype)
        return self.E.m.transformer.adapter(torch.cat([h, e.repeat(n, 1, 1)], -1)) if self.fam == "huginn" else h

    def out(self, r):
        return (self.E.m.model.norm(r) if self.fam == "ouro" else r)[:, 0].float().view(-1, self.Bd, self.H)

    def prop(self, deps, x, e, pos, kmax, refs=(), a0=None):
        """changed loop inputs x [n,B,H] of the recorded lanes deps: layer inputs r' (L+1 entries) with every branch held at its recorded value,
        except refs, which are re-evaluated at the changed state"""
        E, r = self.E, [self.enter(x, e)]
        for l in range(self.L):
            a = E.att(l, deps, r[-1], pos, kmax) if ("a", l) in refs else self.pick("a", l, deps)
            if l == 0 and a0 is not None:
                a = a + a0
            if self.fam == "ouro":
                u = r[-1] + a
                r.append(u + (E.mlp(l, u) if ("m", l) in refs else self.pick("m", l, deps)))
            else:
                blk = E.m.transformer.core_block[l]
                u = blk.norm_2(a + r[-1])
                r.append(blk.norm_4((E.mlp(l, u) if ("m", l) in refs else self.pick("m", l, deps)) + u))
        return r

    def jskip(self, deps, d):
        """derivative of prop at the recorded input: dr (L+1 entries, [n*B,1,H]) and the output change [n,B,H]"""
        n, m = d.shape[0], self.E.m
        dr = [d.reshape(n * self.Bd, 1, -1).float()]
        if self.fam == "huginn":
            dr = [Fnn.linear(dr[0], m.transformer.adapter.weight[:, :self.H].float())]
        for l in range(self.L):
            if self.fam == "ouro":
                dr.append(dr[-1])
                continue
            blk, r, a, u, f = m.transformer.core_block[l], *(self.pick(w, l, deps).float() for w in "raum")
            dr.append(jnorm(blk.norm_4, f + u, jnorm(blk.norm_2, a + r, dr[-1])))
        o = jnorm(m.model.norm, self.pick("r", self.L, deps), dr[-1]) if self.fam == "ouro" else dr[-1]
        return dr, o[:, 0].view(n, self.Bd, self.H)

    def LH(self, k, i, x, y, d, e, pos, kmax, refs=()):
        """approximate output change of depth i for the input change d [B,H]"""
        if k == "0":
            return torch.zeros_like(d)
        if k == "fx":
            return self.out(self.prop([i], (x + d)[None], e, pos, kmax, refs)[-1])[0] - y
        if k == "sk":
            return self.jskip([i], d[None])[1][0]
        if k == "ad":
            return Fnn.linear(d, self.E.m.transformer.adapter.weight[:, :self.H].float())
        raise ValueError(k)

    # ---------------------------------------------------------------- P
    def pred9(self, op, key, b, v, e, pos, kmax):
        """damped displacement J v [B,H] and its validity"""
        if op.kind == "p1":
            J, ok = self.rings[key].jv(v, op.arg[0], op.arg[2])
            self.stat.update(self.rings[key].diag or {})
            return J, ok
        g, t = op.g(), op.arg[1]
        x, tb = ("x" in t or t[0] == "r"), (int(t[-1]) if t[-1].isdigit() else None)
        r0, a0, refs = self.lrec[0], None, ()
        xin = b if x else self.x0
        if tb is not None:
            z = self.enter(b[None], e)
            q = self.E.att(0, [0, tb] if t[0] != "r" else [tb], z if t[0] == "r" else torch.cat([z, z]), pos, kmax)
            a0 = q - r0[0].a[0][:self.Bd] if t[0] == "r" else q[self.Bd:] - q[:self.Bd]
        J = self.out(self.prop([0], xin[None], e, pos, kmax, refs, a0=a0)[-1])[0] - b
        return g * J, torch.isfinite(J).all(-1)

    def newp(self, si, first, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, consumed):
        op = self.arm.p9[0 if first else 1]
        if op is None or v is None:
            return b
        st = {**com, **tail}
        if isinstance(op, str):
            if op == "cl":
                return st[avail]
            return b + (float(i - a) if op == "lin" else sum(0.5 ** m for m in range(1, i - a + 1))) * v
        if op.kind not in ("p1", "p2"):
            keep, self.arm.pop = self.arm.pop, op
            p = self.predict8(si, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, consumed)
            self.arm.pop = keep
            return p
        base = st[avail]
        if not op.on(i, si) or not consumed:
            return base
        if si not in self._J:
            self._J[si] = self.pred9(op, si, base, base - st[avail - 1], e, pos, kmax)
        J, ok = self._J[si]
        self.bad[(si, i)] = ~ok
        k = i - avail
        if "hz" in op.fl:
            g = op.g() if op.arg[0][0] != "e" else 0.5
            J = J * sum(g ** q for q in range(k))
        return base + torch.where(ok[:, None], J, 0.0)

    # ---------------------------------------------------------------- H
    def corr9(self, X, Y, a, W, S, si, e, pos, kmax):
        op, Xn = self.arm.h9, [X[0], Y[0]]
        nc = None
        if "nc" in op.fl and W > 1:
            assert op.kind == "fx"
            js = [j for j in range(1, W) if op.on(a + j, si, j + 1 <= S) and ("cb" not in op.fl or j + 1 == S)]
            if js:
                q = self.out(self.prop([a + j for j in js], torch.stack([Y[j - 1] for j in js]), e, pos, kmax, op.refs())[-1])
                nc = {j: q[n] for n, j in enumerate(js)}
        for j in range(1, W):
            i, x, y = a + j, X[j], Y[j]
            if not op.on(i, si, j + 1 <= S) or ("cb" in op.fl and j + 1 != S):
                Xn.append(y)
                continue
            z = Xn[1] if "zh" in op.fl and i == 3 else Xn[j]
            d, k = z - x, op.kind
            if k == "T":
                Xn.append(self.F_diag(i, z, e, pos, kmax))
                continue
            if k in ("a", "pp"):
                U = op.f() * d if k == "a" else lf_v8_rig.pp_response(d, y - x, Y[j - 1] - X[j - 1], op.arg[0], op.f(1), op.f(2))
                Xn.append(V.retract(y + U, y) if V.NORM["on"] else y + U)
                continue
            if nc is not None:
                Xn.append(y + op.g() * (nc[j] - y))
                continue
            if k in ("fx", "sk", "ad"):
                Xn.append(y + op.g() * self.LH(k, i, x, y, d, e, pos, kmax, op.refs()))
                continue
            if k in ("sc", "pr", "pr2", "prm"):
                pv = self.pv.get(i) if k == "sc" else ((self.px, self.py, None, None) if i == 3 else None)
                if k in ("pr2", "prm"):
                    Xn.append(y if pv is None else (self.py if k == "pr2" else 0.5 * (y + self.py)))
                    continue
                lk, lg, gd = op.lin()
                U = lg * self.LH(lk, i, x, y, d, e, pos, kmax)
                if pv is not None:
                    s = pv[0] - x
                    al, ok = two_point(d, s, gd)
                    U = U + al * ((pv[1] - y) - lg * self.LH(lk, i, x, y, s, e, pos, kmax))
                    self.used[("H", si, i)] = ok
                Xn.append(y + op.g() * U)
                continue
            raise ValueError(op.raw)
        return torch.stack(Xn)

    # ---------------------------------------------------------------- K
    def LB(self, kd, deps, x, d, e, pos, kmax, layers, refs=()):
        """approximate K, V change (post-RoPE, float) -> {l: (dK, dV)} each [n,B,nkv,hd]. x, d [n,B,H]"""
        n, E = len(deps), self.E
        sh = (n, self.Bd, E.nkv, E.hd)
        if kd == "0":
            return {l: (0.0, 0.0) for l in layers}
        res = {}
        if kd == "dl":
            ra, rb = self.enter(x + d, e), self.enter(x, e)
            for l in layers:
                (k1, v1), (k0, v0) = E.proj(l, ra), E.proj(l, rb)
                res[l] = (self.rotk((k1 - k0).view(sh)), (v1 - v0).view(sh))
            return res
        if kd == "sk":
            dr = self.jskip(deps, d)[0]
            for l in layers:
                r = self.pick("r", l, deps)
                if self.fam == "ouro":
                    ly = E.m.model.layers[l]
                    dz = jnorm(ly.input_layernorm, r, dr[l])
                    k, v = (Fnn.linear(dz, w.weight.float()) for w in (ly.self_attn.k_proj, ly.self_attn.v_proj))
                else:
                    blk = E.m.transformer.core_block[l]
                    _, k, v = Fnn.linear(jnorm(blk.norm_1, r, dr[l]), blk.attn.Wqkv.weight.float()).split(blk.attn.chunks, dim=2)
                E.n_proj += n
                res[l] = (self.rotk(k.view(sh)), v.view(sh))
            return res
        r = self.prop(deps, x + d, e, pos, kmax, refs)
        for l in layers:
            (k1, v1), (k0, v0) = E.proj(l, r[l]), E.proj(l, self.pick("r", l, deps))
            res[l] = (self.rotk((k1 - k0).view(sh)), (v1 - v0).view(sh))
        return res

    _ixc = {}

    def dev_ix(self, t):
        """index tuple as a device tensor, created once outside of any graph capture"""
        k = (t, str(self.E.dev))
        if k not in Rig9._ixc:
            Rig9._ixc[k] = torch.tensor(t, device=self.E.dev, dtype=torch.long)
        return Rig9._ixc[k]

    def rotk(self, k):
        """RoPE at the token's own position; k [n,B,nkv,hd]"""
        return self._rh.rot(k[:, None])[:, 0]

    def write9(self, evin, com, e, pos, kmax):
        op, E, dep = self.arm.k9, self.E, self.k_deps
        if "zh" in op.fl:
            com = {**com, 3: com[2]}
        if op.kind in ("l0", "dl", "cond") and op.lay is None:
            return self.kv_write(evin, com, e, pos, kmax)
        if not dep:
            return
        if op.kind == "cond":              # ORACLE, a range of core layers
            s = self._keep()
            self.kv_write(evin, com, e, pos, kmax)
            q = self._keep()
            self._put(s)
            for l in sorted(op.lay):
                E.Ks[l], E.Vs[l] = q[0][l], q[1][l]
            return
        self.nK += len(dep)
        self._rh = LK.Rig.__new__(LK.Rig)
        self._rh.E, self._rh.fam = E, E.fam
        self._rh.set_rope(pos[:, None])
        n, sh = len(dep), (len(dep), self.Bd, E.nkv, E.hd)
        z, x = torch.stack([com[i] for i in dep]), torch.stack([evin[i] for i in dep])
        d = z - x
        L = [l for l in range(self.L) if (op.lay is None or l in op.lay) and (op.layers != "l0" or l == 0) and (op.layers != "l+" or l > 0)]
        exact0 = 0 in L and "n0" not in op.fl
        Lr = [l for l in L if l > 0 or not exact0]
        idx, new = self._kidx, {}
        if exact0:
            k0, v0 = E.proj(0, self.enter(z, e))
            new[0] = (self.rotk(k0.view(sh)), v0.view(sh))
        k = op.kind
        old = lambda l: (E.Ks[l].index_select(0, idx).float(), E.Vs[l].index_select(0, idx).float())  # noqa: E731
        if k in ("pr2", "prm"):
            assert dep == [3]
            for l in Lr:
                (k0, v0), p = old(l), 1.0 if k == "pr2" else 0.5
                new[l] = (k0 + p * (E.Kp[l].float()[None] - k0), v0 + p * (E.Vp[l].float()[None] - v0))
        elif Lr:
            two = k in ("sc", "pr")
            lk, lg, gd = op.lin() if two else (k, 1.0, None)
            g = op.g()
            D1 = self.LB(lk, dep, x, d, e, pos, kmax, Lr, () if two else op.refs())
            pv = {}
            if k == "sc":
                pv = {n_: self.pv[i] for n_, i in enumerate(dep) if i in self.pv}
            elif k == "pr" and 3 in dep:
                pv = {dep.index(3): (self.px, self.py, E.Kp, E.Vp)}
            if pv:
                ns = sorted(pv)
                ds, it = [dep[q] for q in ns], self.dev_ix(tuple(ns))
                xs = x.index_select(0, it)
                s = torch.stack([pv[q][0] for q in ns]) - xs
                al, ok = two_point(d.index_select(0, it), s, gd)
                for m_, i in enumerate(ds):
                    self.used[("K", None, i)] = ok[m_]
                D2 = self.LB(lk, ds, xs, s, e, pos, kmax, Lr)
                al = al[..., None]
            for l in Lr:
                k0, v0 = old(l)
                dk, dv = (torch.zeros_like(k0) + lg * D1[l][0], torch.zeros_like(v0) + lg * D1[l][1])
                if pv:
                    qk = torch.stack([pv[q][2][l] for q in ns]).float() - k0.index_select(0, it)
                    qv = torch.stack([pv[q][3][l] for q in ns]).float() - v0.index_select(0, it)
                    dk.index_add_(0, it, al * (qk - lg * D2[l][0]))
                    dv.index_add_(0, it, al * (qv - lg * D2[l][1]))
                new[l] = (k0 + g * dk, v0 + g * dv)
        for l, (kn, vn) in new.items():
            if "K" in op.kv:
                E.Ks[l].index_copy_(0, idx, kn.to(E.dtype))
            if "V" in op.kv:
                E.Vs[l].index_copy_(0, idx, vn.to(E.dtype))

    # ---------------------------------------------------------------- one token
    def run9(self, h0, e, pos, kmax):
        arm, D, E = self.arm, self.D, self.E
        if arm.mix is not None:
            h0 = arm.mix * h0 + (1 - arm.mix) * self.mem[D]
        self.cerr, self.bad, self.lane_log, self.used, self.stat = [], {}, {}, {}, {}
        self.lrec, self.pv, self._J, self.x0 = {}, {}, {}, h0
        oracleP = bool(arm.orc) or (arm.pop is not None and arm.pop.kind in P_ORACLE) or bool(arm.kinds & set(P_ORACLE))
        teacher = self.teacher(h0, e, pos, kmax) if oracleP or self.diag else None
        self.hs = teacher
        com, tail, src, step, seen, evin, raw, pin, cur, ln, push = {0: h0}, {}, {}, {}, set(), {}, {}, {}, 0, 0, []
        w1 = next((si for si, (_, W, _) in enumerate(arm.segs) if W > 1), None)
        for si, (a, W, S) in enumerate(arm.segs):
            for i in range(cur + 1, a + 1):
                com[i] = com[cur]
            b = com[a]
            v = b - com[a - 1] if a >= 1 else None
            X, prov = [b], [("commit", a)]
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
                    pin[i] = p
            XL, X = X, torch.stack(X)
            if arm.two:
                for i in range(a, a + W):
                    if i in evin:
                        self.pv[i] = (evin[i], raw[i], E.Ks[:, i].clone(), E.Vs[:, i].clone())
            if arm.need_res and a == 0:
                self._acc = [torch.zeros_like(b), torch.zeros_like(b)]
            rec = E.rec = Rec() if (arm.need_rec or self.tap is not None) else None
            Xe = X[:W]
            if arm.pbs and si == 1:
                if arm.pbs == "h1":
                    self.px = b
                else:
                    J, ok = self.pred9(arm.pb, "pb", b, v, e, pos, kmax) if arm.pb.kind in ("p1", "p2") else (arm.pb.g() * v, None)
                    if ok is not None:
                        J = torch.where(ok[:, None], J, 0.0)
                        self.bad["pb"] = ~ok
                    if arm.pbrand:
                        w = self.rnd(J, pos)               # pseudo-random, orthogonal to J, same length
                        w = w - (w * unit(J)).sum(-1, keepdim=True) * unit(J)
                        J = J.norm(dim=-1, keepdim=True) * unit(w)
                    self.px = XL[2] + J if arm.p9 is not None or arm.pop is not None else b + J
                E.lanes, E.probe = tuple(range(a, a + W)) + (3,), True
                Yp = self.group(a, torch.cat([Xe, self.px[None]]), e, pos, kmax)
                E.lanes, E.probe = None, False
                Y, self.py = Yp[:W], Yp[W]
            else:
                Y = self.group(a, Xe, e, pos, kmax)
            E.rec = None
            if rec is not None:
                for j in range(W):
                    self.lrec[a + j] = (rec, j)
            if arm.need_res and a == 0:
                u = b + self._acc[0] + self._acc[1]
                sc = self.E.m.model.norm.weight.float() * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + 1e-6)
                self.res, self._acc = [sc * t for t in self._acc], None
            # request memory: (v, what this round really returned); written only after the token is finished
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
                evin[a + j], raw[a + j] = XL[j], Y[j]
            if arm.h9 is not None:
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
                self.tap(dict(si=si, a=a, W=W, S=S, X=X, Y=Y, Z=Z, com=com, tail=tail, seen=set(seen), e=e, pos=pos, kmax=kmax, v=v, h0=h0))
            ln += W
            if self.trace is not None:
                self.trace.append({"round": si, "depths": list(range(a, a + W)) + ([3] if arm.pbs and si == 1 else []), "inputs": prov[:W], "commit": list(range(a + 1, a + S + 1)),
                                   "re_eval": [i for i in range(a, a + W) if i in seen]})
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
        self.evin, self.com = evin, com
        if arm.k9 is not None:
            self.write9(evin, com, e, pos, kmax)
        elif arm.kop is not None:
            self.kv_write(evin, com, e, pos, kmax)
        xc = torch.stack([com[i] for i in range(D + 1)])
        if self.mem is not None and self.own_mem and arm.need_mem:
            self.mem.copy_(xc)
        for si, v_, w_ in push:
            self.rings[si].push(v_, w_)
        return {"final": com[D], "xc": xc, "pin": pin}

    static = False      # True while a CUDA graph is captured (no host-side checks)

    def rnd(self, J, pos):
        """deterministic pseudo-random vector per (position, coordinate), computed on the device (graph safe)"""
        k = torch.arange(J.shape[-1], device=J.device)[None].float()
        x = torch.sin((pos.float()[:, None] + 1.0) * 12.9898 + k * 78.233) * 43758.5453
        return x - x.floor() - 0.5
