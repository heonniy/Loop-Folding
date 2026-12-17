"""lf_v2 Phase 1: batched own-cache Loop Folding rollouts with COMMIT-TIME hidden / KV correction (no extra F calls).

Semantics (docs/LF_V2_KV_RECOVERY_JOINT_SCHEDULE_H200.md section 1)
  * one static schedule = list of segments (a, W, K, S); a round evaluates W lanes as ONE grouped backbone call
    (Engine.group_ctx, zero-copy per-loop banks). Every evaluation of depth i writes the current token's bank i.
  * for every depth i of the current token we keep the few most recent VERSIONS (evaluated input x_in, K, V) in
    scratch. Current-token attention always reads the lane's own K/V; a correction only changes what is COMMITTED for
    later tokens, after the token is finished (atomic commit; history is never rewritten).
  * bank kinds: exact-input bank (last evaluated input == committed input == exact continuation), STALE bank (last
    evaluated input != committed input), APPROXIMATE bank (committed input itself is wrong). In full-W schedules no
    bank is missing.
  * K is handled PRE-RoPE inside corrections (un-rotated with the token's own position, rotated back at commit), so
    static per-channel coefficients / offsets never mix positions.
  * oracle arms ('nat', 'ref', 'nin') use native banks or extra F calls. They are diagnostics, flagged is_oracle.

Features of depth i (all are differences, so zero coefficients == stale bank):
  s1 = B_i^{last} - B_i^{prev}   round secant            s2 = B_i^{prev} - B_i^{prev2}
  cp = B_{i-1} - B_i             previous-loop donor     cn = B_{i+1} - B_i   next-loop donor
  c0 = B_0 - B_i                 first-loop donor        ca = B_a - B_i       donor = first lane of i's window
  sp = s1 of depth i-1           (its input change is what depth i has not seen yet)
A missing observation (K=1: no previous round; i=0: no previous loop) is a ZERO feature, never a fabricated one.
"""
from __future__ import annotations

import re
import sys

import torch

from .engine import Ctx
from . import corrop_v3 as V

KFEATS = ("s1", "s2", "cp", "cn", "c0", "ca", "sp")
KFEATS_F = KFEATS + ("xp", "xf", "xq")  # xf = P_l(final state) - P_l(x_in_i), xq = P_l(final) - P_l(state one loop earlier)
KFEATS_X = KFEATS + ("xp",)  # xp = P_l(x^c_i) - P_l(x_in_i): unseen input change through layer l's own norm + K/V projection
HFEATS = ("ysec", "d", "u", "xsec", "up")
EPS = 1e-30


# ------------------------------------------------------------------------------------------------- arm grammar
def expand(body, D):
    """expand_sched with an optional prefix 's<a0>/': loops 0..a0-1 are not executed at all (the initial state goes straight to loop
    a0) and their banks are never read. 's24/1:1+' is the sequential last-8-loop path, 's16/4:2+' folds only the last 16 loops"""
    m = re.match(r"s(\d+)/(.*)", body)
    a0 = int(m.group(1)) if m else 0
    return [(a + a0, W, K, S) for a, W, K, S in V.expand_sched(V.parse_sched(m.group(2) if m else body, D - a0), D - a0)]


def parse_range(s):
    out = set()
    for p in s.split("_"):
        if "-" in p:
            a, b = p.split("-")
            out |= set(range(int(a), int(b) + 1))
        else:
            out.add(int(p))
    return sorted(out)


class KVSpec:
    """'<base>[.mod...][@k<N> | @x<N>]'
    base: stale | nat | ref | nin | sel | sec | sec2 | l0 | share:<map> | last | lastx:<key> | mix:<key> | lr:<key> | rnd:<key>
    mods: K / V (only that tensor), d<range>, l<range> (depths / layers), P (post bank native), g<gain>, rn (restore the
    per-head K norm), cl<c> (clip the correction to c x the observed bank secant norm)
    @k<N>: only at scored token N; @x<N>: at every scored token except N (elsewhere: stale)."""
    ORACLE = ("nat", "ref", "nin")

    def __init__(self, s):
        self.raw = s
        self.at = None
        if "@" in s:
            s, a = s.split("@")
            self.at = (a[0], int(a[1:]))
        parts = re.split(r"\.(?=[A-Za-z])", s)
        self.base, _, self.key = parts[0].partition(":")
        self.which, self.dep, self.lay, self.post, self.gain, self.rn, self.clip = "KV", None, None, False, 1.0, False, None
        for m in parts[1:]:
            if m in ("K", "V"):
                self.which = m
            elif m == "P":
                self.post = True
            elif m == "rn":
                self.rn = True
            elif m.startswith("cl"):
                self.clip = float(m[2:])
            elif m[0] == "d":
                self.dep = parse_range(m[1:])
            elif m[0] == "l":
                self.lay = parse_range(m[1:])
            elif m[0] == "g":
                self.gain = float(m[1:])
            else:
                raise ValueError(f"bad KV modifier {m} in {self.raw}")
        assert self.base in ("stale", "nat", "ref", "nin", "sel", "sec", "sec2", "l0", "share", "last", "lastx", "mix", "lr", "rnd"), self.raw
        self.oracle = self.base in self.ORACLE or self.post

    def active(self, k):
        if self.base == "stale" and not self.post:
            return False
        if self.at is None:
            return True
        return (k == self.at[1]) == (self.at[0] == "k")


class CorrSpec:
    """'<base>[.mod...]' in-loop corrector d_{j+1} = r_{j+1} + lam A_{a+j}(d_j)
    base: jac (A=0) | ret (frozen corrop-v3 prior + RMS retraction) | lin (same linear prior, no retraction) | pic (A=I) |
          s<alpha> (scalar) | T (ORACLE: exact transmission == sequential continuation from the actual anchor)
    mods: g<lam> damping, q<n> rolling propagation range (q1 == jac), b<n> block reset, cl<c> cap ||A d|| <= c ||d||,
          k<rounds> / w<windows> / d<depths> only there (else Jacobi), ret (retraction on pic / scalar),
          tol<t>[_t2...] observable early stop: a row leaves the window once max_{j<=S} ||Y_j - X_{j+1}|| / ||Y_j|| < t
          (one value per window or a shared one); the evaluated banks of finished rows are kept as they were."""

    def __init__(self, s):
        self.raw = s
        parts = re.split(r"\.(?=[A-Za-z])", s)
        self.base = parts[0]
        self.alpha = float(self.base[1:]) if re.fullmatch(r"s-?[\d.]+", self.base) else (1.0 if self.base == "pic" else None)
        assert self.base in ("jac", "ret", "lin", "pic", "T") or self.alpha is not None, s
        self.lam, self.q, self.block, self.cap, self.rounds, self.wins, self.deps, self.tol = 1.0, None, None, None, None, None, None, None
        self.ret = self.base == "ret"
        for m in parts[1:]:
            if m == "ret":
                self.ret = True
            elif m.startswith("tol"):
                self.tol = [float(x) for x in m[3:].split("_")]
            elif m.startswith("cl"):
                self.cap = float(m[2:])
            elif m[0] == "g":
                self.lam = float(m[1:])
            elif m[0] == "q":
                self.q = int(m[1:])
            elif m[0] == "b":
                self.block = int(m[1:])
            elif m[0] == "k":
                self.rounds = parse_range(m[1:])
            elif m[0] == "w":
                self.wins = parse_range(m[1:])
            elif m[0] == "d":
                self.deps = parse_range(m[1:])
            else:
                raise ValueError(f"bad corrector modifier {m} in {s}")
        self.jac = self.base == "jac" or self.q == 1 or self.lam == 0.0
        self.oracle = self.base == "T"
        self.prior = self.base in ("ret", "lin")

    def on(self, si, k):
        return not self.jac and (self.wins is None or si in self.wins) and (self.rounds is None or k in self.rounds)

    def tol_at(self, si):
        return None if self.tol is None else (self.tol[si] if len(self.tol) > 1 else self.tol[0])


class Arm:
    """'name=<hidden>|<kv>|<corrector>'; hidden: none | hm:<key>[.g<gain>][.ret] | hnat (oracle native commit)"""

    def __init__(self, s):
        self.name, body = s.split("=", 1)
        h, kv, c = (body.split("|") + ["", "", ""])[:3]
        self.hid, self.kv, self.corr = h or "none", KVSpec(kv or "stale"), c or "jac"
        self.hkey, self.hgain, self.hret, self.hwin = None, 1.0, False, None
        if self.hid.startswith("hm:"):
            p = re.split(r"\.(?=[A-Za-z])", self.hid[3:])
            self.hkey = p[0]
            for m in p[1:]:
                if m == "ret":
                    self.hret = True
                elif m[0] == "g":
                    self.hgain = float(m[1:])
                elif m[0] == "w":  # only in these windows (segment indices)
                    self.hwin = parse_range(m[1:])
                else:
                    raise ValueError(m)
        else:
            assert self.hid in ("none", "hnat"), self.hid
        self.cs = CorrSpec(self.corr)
        self.oracle = self.kv.oracle or self.hid == "hnat" or self.cs.oracle


# ------------------------------------------------------------------------------------------------- batched retraction prior
def _basis(u, r, x, p):
    Q = []
    for v in (u, r, x, p):
        if v is None:
            Q.append(torch.zeros_like(x))
            continue
        w = v.clone()
        for q in Q:
            w = w - (w * q).sum(-1, keepdim=True) * q
        n = w.norm(dim=-1, keepdim=True)
        ok = n > 1e-6 * (v.norm(dim=-1, keepdim=True) + V.EPS)
        Q.append(torch.where(ok, w / n.clamp_min(EPS), torch.zeros_like(w)))
    return torch.stack(Q)  # [4,B,H]


def ret_update(X, Y, a, prev_steps, alpha, M):
    """batched replica of AFormV3(RetractOp(LinBasisOp(urxp))) : X [W+1,B,H], Y [W,B,H] -> new X (tested vs reference)"""
    W = Y.shape[0]
    R = Y - X[1:]
    Xn = X.clone()
    d = None
    for j in range(W):
        if j == 0:
            d = R[0]
        else:
            E = _basis(Y[j] - X[j], R[j], X[j], None if prev_steps is None else prev_steps[j])
            c = (E * d).sum(-1)  # [4,B]
            lin = float(alpha[a + j]) * d + torch.einsum("mbh,mb->bh", E, M[a + j].to(d) @ c)
            A = V.retract(Y[j] + lin, Y[j]) - Y[j]
            A = torch.where((d.norm(dim=-1, keepdim=True) > 0) & torch.isfinite(A).all(-1, keepdim=True), A, torch.zeros_like(A))
            d = R[j] + A
        Xn[j + 1] = X[j + 1] + d
    return Xn


def aform_update(X, Y, a, prev_steps, alpha, M, cs, trace=False):
    """batched AFormV3 with the CorrSpec modifiers. alpha [D] / M [D,4,4] (None: scalar cs.alpha) -> new X [, A(d) [W,B,H]]"""
    W = Y.shape[0]
    R = Y - X[1:]
    if M is not None:  # the observable basis does not depend on d: build it once for all lanes
        Eb = _basis(Y - X[:W], R, X[:W], prev_steps)  # [4,W,B,H]
        al_, M_ = torch.as_tensor(alpha)[a:a + W].to(Y).view(W, 1, 1), M[a:a + W].to(Y)
    act = None if cs.deps is None else torch.tensor([a + j in cs.deps for j in range(W)], device=Y.device).view(W, 1, 1)

    def A(lanes, d):
        """operator of the given lanes (slice) at incoming corrections d [n,B,H]"""
        y = Y[lanes]
        if M is None:
            lin = cs.alpha * d
        else:
            E = Eb[:, lanes]
            lin = al_[lanes] * d + torch.einsum("mwbh,mwb->wbh", E, torch.einsum("wnm,mwb->nwb", M_[lanes], (E * d).sum(-1)))
        if cs.ret and V.NORM["on"]:
            lin = V.retract(y + lin, y) - y
        nd = d.norm(dim=-1, keepdim=True)
        if cs.cap is not None:
            lin = lin * (cs.cap * nd / lin.norm(dim=-1, keepdim=True).clamp_min(EPS)).clamp(max=1.0)
        lin = torch.where((nd > 0) & torch.isfinite(lin).all(-1, keepdim=True), cs.lam * lin, torch.zeros_like(lin))
        return lin if act is None else torch.where(act[lanes], lin, torch.zeros_like(lin))

    AD = torch.zeros_like(Y)
    if cs.q is None:
        d = R[:1]
        for j in range(1, W):
            if not (cs.block and j % cs.block == 0):
                AD[j:j + 1] = A(slice(j, j + 1), d)
            d = R[j:j + 1] + AD[j:j + 1]
    else:  # rolling truncation: the range-q correction of lane j is r_j + A_j(range-(q-1) correction of lane j-1)
        for _ in range(min(cs.q, W) - 1):
            AD = torch.cat([torch.zeros_like(R[:1]), A(slice(1, W), (R + AD)[:-1])])
    Xn = torch.cat([X[:1], X[1:] + R + AD])
    return (Xn, AD) if trace else Xn


def load_lin(path, name="lin_urxp"):
    """frozen corrop-v3 linear prior without anchor experts (Huginn, Dory)"""
    k = torch.load(path, map_location="cpu")["ops"][name]["kwargs"]
    return {"anchors": {}, "fallback": (k["alpha"], k["M"])}


def load_ret(path, name="a_lin_urxp"):
    """frozen corrop-v3 Ouro prior (ret_a_lin_urxp) -> {'anchors': {a: (alpha, M)}, 'fallback': (alpha, M)}"""
    k = torch.load(path, map_location="cpu")["ops"][name]["kwargs"]
    g = lambda o: (o["kwargs"]["alpha"], o["kwargs"]["M"])  # noqa: E731
    return {"anchors": {int(a): g(e) for a, e in zip(k["anchors"], k["experts"])}, "fallback": g(k["fallback"])}


# ------------------------------------------------------------------------------------------------- the rig
class Rig:
    """E: engine whose B rows all follow one static schedule (rows = arms x docs, arm-major); N: native engine (docs)."""

    def __init__(self, E, N, segs, arms, warm=False, profile=None, ret=None, dtype=torch.bfloat16):
        self.E, self.N, self.segs, self.arms, self.warm, self.dt = E, N, segs, arms, warm, dtype
        self.D, self.L, self.fam, self.H = E.D, E.L, E.fam, E.H
        self.A, self.Bd = len(arms), E.B // len(arms)
        assert E.B == self.A * self.Bd and (N is None or N.B == self.Bd)
        self.prof = profile or {}
        self.ret = ret
        self.nF = 0  # grouped backbone calls on E that belong to the deployable path
        self.nF_oracle = 0
        self.tr = None  # trace sink (CW-01..03): list of per-round tensors when set
        self.ar = torch.arange(E.B, device=E.dev)
        self.win_a = [0] * self.D  # anchor depth of the segment that commits bank i
        for a, W, K, S in segs:
            for i in range(a, a + S):
                self.win_a[i] = a
        self.need_ref = any(x.kv.base == "ref" for x in arms)
        self.need_nin = any(x.kv.base == "nin" for x in arms)
        self.kch = E.nkv * E.hd
        fs = {f for x in arms if x.kv.base in ("mix", "rnd", "lastx") for f in (self.prof.get("kv", {}).get(x.kv.key) or {}).get("feats", ())}
        self.need_xp = 2 if fs & {"xf", "xq"} else int("xp" in fs)

    def sl(self, n):
        return slice(n * self.Bd, (n + 1) * self.Bd)

    # ---------------------------------------------------------------- RoPE (un)rotation, K [D,L,B,nkv,hd]
    def set_rope(self, posids):
        E = self.E
        pe = E._pe(E._dummy(1, E.B), posids)
        if self.fam == "huginn":
            f = pe.reshape(E.B, -1, 2).float()
            self.cs = (f[None, None, :, None, :, 0], f[None, None, :, None, :, 1])
        elif self.fam == "ouro":
            self.cs = tuple(z.reshape(E.B, -1).float()[None, None, :, None] for z in pe)
        else:
            ly = E.m.model.layers[E.n_pre:E.n_pre + E.L]
            self.cs = tuple(torch.stack([pe[l_.attention_type][w].reshape(E.B, -1).float() for l_ in ly])[None, :, :, None]
                            for w in (0, 1))

    def rot(self, k, inv=False, rows=slice(None)):
        """k [...,L,B,nkv,hd] float; layout follows the family's native apply_rotary"""
        c, s = self.cs[0][:, :, rows], self.cs[1][:, :, rows]
        if inv:
            s = -s
        if self.fam == "huginn":
            kk = k.unflatten(-1, (-1, 2))
            return torch.stack([kk[..., 0] * c - kk[..., 1] * s, kk[..., 1] * c + kk[..., 0] * s], -1).flatten(-2)
        h = k.shape[-1] // 2
        return k * c + torch.cat([-k[..., h:], k[..., :h]], -1) * s

    # ---------------------------------------------------------------- bank access
    def read(self, eng, i0, W, pos):
        ar = torch.arange(eng.B, device=eng.dev)
        K = eng.Kcore[:, i0:i0 + W][:, :, ar, :, pos]  # [B,L,W,nkv,hd]
        Vv = eng.Vcore[:, i0:i0 + W][:, :, ar, :, pos]
        return K.permute(2, 1, 0, 3, 4).clone(), Vv.permute(2, 1, 0, 3, 4).clone()  # [W,L,B,nkv,hd]

    def write(self, K, Vv, pos, rows=None):
        E = self.E
        r = self.ar if rows is None else self.ar[rows]
        p = pos if rows is None else pos[rows]
        E.Kcore[:, :, r, :, p] = K.permute(2, 1, 0, 3, 4).to(E.dtype)
        E.Vcore[:, :, r, :, p] = Vv.permute(2, 1, 0, 3, 4).to(E.dtype)

    # ---------------------------------------------------------------- backbone calls
    def begin(self, eng, tok, pos, kmax):
        ctx, posids, pe = eng.step_ctx(pos, kmax)
        h, e = eng.pre(tok.view(-1, 1), posids, ctx, pe)
        if eng.fam == "huginn":
            h = eng.s0[torch.arange(eng.B, device=eng.dev), pos][:, None]
        return h[:, 0].float(), e, (ctx, posids, pe)

    def group(self, i0, X, e, pos, kmax):
        """one grouped call: lanes i0..i0+W-1, X [W,B,H] -> Y [W,B,H]"""
        E, W = self.E, X.shape[0]
        ctx, posids, pe = E.group_ctx(i0, W, pos, kmax)
        ee = None if e is None else e.repeat(W, 1, 1)
        return E.core(i0, X.reshape(W * E.B, 1, -1).to(E.dtype), ee, posids, ctx, pe)[:, 0].float().view(W, E.B, -1)

    def native(self, eng, h0, e, c):
        x, hs = h0, [h0]
        for i in range(self.D):
            x = eng.core(i, x[:, None].to(eng.dtype), e, c[1], c[0], c[2])[:, 0].float()
            hs.append(x)
        return torch.stack(hs)

    def readout(self, eng, h, c):
        return eng.head(eng.post_hidden(h[:, None].to(eng.dtype), c[1], c[0], c[2])[:, 0])

    # ---------------------------------------------------------------- schedule of one token
    def run(self, h0, e, pos, kmax, nat_hs=None, hcol=None):
        """-> dict(final, xc [D+1,B,H] committed states, ver: per depth list of (x_in, K, V), raw)"""
        E, D = self.E, self.D
        anchor, tail = h0, {}
        xc = [None] * (D + 1)
        xc[0] = h0
        ver = [[] for _ in range(D)]
        a0 = self.segs[0][0]
        for i in range(a0):  # skipped loops: state passes through, banks stay empty and unread
            xc[i + 1] = h0
            z = torch.zeros(self.L, E.B, E.nkv, E.hd, device=E.dev, dtype=E.dtype)
            ver[i] = [(h0, z, z)]
        self.kused = torch.zeros(len(self.segs), E.B, device=E.dev)  # rounds actually needed per row (adaptive arms)
        need_T = any(x.cs.oracle for x in self.arms) or self.tr is not None
        for si, (a, W, K, S) in enumerate(self.segs):
            X = anchor[None].repeat(W + 1, 1, 1)
            if self.warm:
                for j in range(1, W + 1):
                    if a + j in tail:
                        X[j] = tail[a + j]
            X[0] = anchor
            Z = self.seq_from(anchor, a, W, e, pos, kmax) if need_T else None
            prev_steps, Yp, Xp = None, None, None
            Yl = Ypp = Xl = Xpp = None
            done = torch.zeros(E.B, dtype=torch.bool, device=E.dev)
            adaptive = any(x.cs.tol is not None for x in self.arms)
            for k in range(K):
                Y = self.group(a, X[:W], e, pos, kmax)
                self.nF += 1
                Kb, Vb = self.read(E, a, W, pos)
                late = adaptive and k > 0
                if late:
                    Y = torch.where(done[None, :, None], Yp, Y)
                self.kused[si] += (~done).float()
                for j in range(W):
                    v = ver[a + j]
                    if late:  # finished rows keep their state, observables and the whole version list
                        o = list(v)
                        pick = lambda m, q: tuple(torch.where(done.view(-1, *([1] * (z.dim() - 1))) if z.dim() == 2 else done.view(1, -1, 1, 1), z, y)  # noqa: E731
                                                  for z, y in zip(o[m], q))
                        v.append(pick(len(o) - 1, (X[j], Kb[j], Vb[j])))
                        for m in range(len(o) - 1, -1, -1):
                            v[m] = pick(max(m - 1, 0), o[m])
                    else:
                        v.append((X[j], Kb[j], Vb[j]))
                    del v[:-3]
                if late:
                    self.write_lanes(a, W, ver, pos)
                Xn = X.clone()
                Xn[1:] = Y
                AD = torch.zeros_like(Y)
                for n, x in enumerate(self.arms):
                    c = x.cs
                    if not c.on(si, k):
                        continue
                    r = self.sl(n)
                    if c.oracle:
                        Xn[1:, r] = Z[1:, r]
                        continue
                    al, M = (None, None) if not c.prior else self.ret["anchors"].get(a, self.ret["fallback"])
                    Xn[:, r], AD[:, r] = aform_update(X[:, r], Y[:, r], a, None if prev_steps is None else prev_steps[:, r], al, M, c, trace=True)
                if adaptive and k > 0:
                    Xn = torch.where(done[None, :, None], X, Xn)
                if self.tr is not None:
                    self.trace_round(si, k, K, a, W, X, Y, Xn, AD, Z, nat_hs, prev_steps, e, pos, kmax, ver)
                if adaptive:
                    rs = ((Y - X[1:]).norm(dim=-1) / Y.norm(dim=-1).clamp_min(EPS))[:S].amax(0)
                    for n, x in enumerate(self.arms):
                        t = x.cs.tol_at(si)
                        if t is not None:
                            r = self.sl(n)
                            done[r] |= rs[r] < t
                prev_steps = Y - X[:-1]
                if not adaptive or k == 0:
                    Yl, Ypp, Xl, Xpp = Y, Yp, X, Xp
                else:
                    w_ = done_prev[None, :, None]
                    Yl, Xl = torch.where(w_, Yl, Y), torch.where(w_, Xl[:W + 1], X)
                    Ypp = torch.where(w_, torch.zeros_like(Y) if Ypp is None else Ypp, Yp)
                    Xpp = torch.where(w_, torch.zeros_like(X) if Xpp is None else Xpp, Xp)
                done_prev = done.clone()
                Yp, Xp = Y, X
                X = Xn
            # commit: optional hidden correction from the observables of the last two rounds of this window
            hf = self.hfeats(Yl, Ypp, Xl, Xpp, X, W)  # [M,W,B,H]
            if hcol is not None:
                hcol(a, S, hf, X)
            Xc = X.clone()
            for n, x in enumerate(self.arms):
                r = self.sl(n)
                if x.hid == "hnat":
                    for j in range(1, S + 1):
                        Xc[j, r] = nat_hs[a + j]
                elif x.hkey is not None and (x.hwin is None or si in x.hwin):
                    C = self.prof["hid"][x.hkey]  # [D+1, H, M+1]
                    for j in range(1, S + 1):
                        c = C[a + j]
                        if not bool(c.any()):
                            continue
                        dl = torch.einsum("mbh,hm->bh", hf[:, j - 1, r], c[:, :-1]) + c[:, -1]
                        z = X[j, r] + x.hgain * dl
                        if x.hret:
                            z = V.retract(z, X[j, r])
                        Xc[j, r] = torch.where(torch.isfinite(z).all(-1, keepdim=True), z, X[j, r])
            X = Xc
            for j in range(1, S + 1):
                xc[a + j] = X[j]
            anchor = X[S]
            tail = {a + j: X[j] for j in range(S + 1, W + 1)}
        return {"final": anchor, "xc": torch.stack(xc), "ver": ver}

    def seq_from(self, x, a, n, e, pos, kmax):
        """sequential F_a..F_{a+n-1} from x on the rows' OWN history -> [n+1,B,H] (oracle; banks are rewritten by the caller)"""
        out = [x]
        for i in range(a, a + n):
            out.append(self.group(i, out[-1][None], e, pos, kmax)[0])
            self.nF_oracle += 1
        return torch.stack(out)

    TRACE = ("h", "d_in", "Ad", "Td", "Ad-Td", "cosAT", "e_jac", "e_new", "e_dT", "e_d*A", "e_d*T", "e_new_Z", "e_jac_Z", "r")

    def trace_round(self, si, k, K, a, W, X, Y, Xn, AD, Z, hsn, prev, e, pos, kmax, ver):
        """one round's lane quantities on the actual trajectory (CW-01..03). h: native next state. d_in = Xn_j - X_j (the
        input change lane j has not seen), T d = F(Xn_j) - Y_j on own history, d* = h_j - X_j. Error norms are absolute."""
        A = self.A
        h = hsn[a:a + W + 1].repeat(1, A, 1)
        FN = self.group(a, Xn[:W], e, pos, kmax)
        FH = self.group(a, h[:W], e, pos, kmax)
        self.nF_oracle += 2
        self.write_lanes(a, W, ver, pos)
        d, T = Xn[:W] - X[:W], FN - Y
        As = torch.zeros_like(Y)  # fitted operator applied to the native input error
        for n, x in enumerate(self.arms):
            r, c = self.sl(n), x.cs
            if c.jac or c.oracle:
                continue
            al, M = (None, None) if not c.prior else self.ret["anchors"].get(a, self.ret["fallback"])
            for j in range(1, W):
                one = CorrSpec(c.raw)
                one.q, one.block = None, None
                # single-lane application: a two-lane window whose first residual is exactly d*
                Xs = torch.stack([X[j - 1, r], X[j, r], X[j + 1, r]])
                Ys = torch.stack([h[j, r], Y[j, r]])
                ps = None if prev is None else prev[j - 1:j + 1, r]
                As[j, r] = aform_update(Xs, Ys, a + j - 1, ps, al, M, one, trace=True)[1][1]
        nr = lambda z: z.norm(dim=-1)  # noqa: E731
        hn = h[1:]
        q = [nr(hn), nr(d), nr(AD), nr(T), nr(AD - T), (AD * T).sum(-1) / (nr(AD) * nr(T)).clamp_min(EPS), nr(Y - hn), nr(Xn[1:] - hn),
             nr(FN - hn), nr(Y + As - hn), nr(FH - hn), nr(Xn[1:] - Z[1:]), nr(Y - Z[1:]), nr(Y - X[1:])]
        self.tr.append((si, k, torch.stack(q)))

    def write_lanes(self, a, W, ver, pos):
        """restore the actually evaluated banks of lanes a..a+W-1"""
        E = self.E
        E.Kcore[:, a:a + W][:, :, self.ar, :, pos] = torch.stack([ver[a + j][-1][1] for j in range(W)]).permute(2, 1, 0, 3, 4)
        E.Vcore[:, a:a + W][:, :, self.ar, :, pos] = torch.stack([ver[a + j][-1][2] for j in range(W)]).permute(2, 1, 0, 3, 4)

    @staticmethod
    def hfeats(Y, Yp, X, Xp, Xn, W):
        """hidden observables of lane j (its output is the state at depth a+j+1):
        ysec = Y_j - Y_j^{prev round}, d = X_new_j - X_j (input change the lane has not seen), u = Y_j - X_j,
        xsec = X_j - X_j^{prev round}, up = Y_{j-1} - X_{j-1} (neighbour step)"""
        z = torch.zeros_like(Y)
        ysec = z if Yp is None else Y - Yp
        xsec = z if Xp is None else X[:W] - Xp[:W]
        d = Xn[:W] - X[:W]
        u = Y - X[:W]
        up = torch.cat([z[:1], u[:-1]])
        return torch.stack([ysec, d, u, xsec, up])

    # ---------------------------------------------------------------- KV features (pre-RoPE), all rows
    def kfeats(self, ver, xc=None, e=None, xp=False):
        """-> B0 [2,D,L,B,C] latest banks pre-RoPE; F dict name -> same shape"""
        def st(v):  # [2,L,B,C]
            return torch.stack([self.rot(v[1].float()[None], inv=True)[0].flatten(-2), v[2].float().flatten(-2)])
        B0 = torch.stack([st(v[-1]) for v in ver], 1)
        z = torch.zeros_like(B0[:, 0])
        s1 = torch.stack([B0[:, i] - st(v[-2]) if len(v) > 1 else z for i, v in enumerate(ver)], 1)
        s2 = torch.stack([st(v[-2]) - st(v[-3]) if len(v) > 2 else z for v in ver], 1)
        D = self.D
        F = {"s1": s1, "s2": s2}
        F["cp"] = torch.cat([z[:, None], B0[:, :-1] - B0[:, 1:]], 1)
        F["cn"] = torch.cat([B0[:, 1:] - B0[:, :-1], z[:, None]], 1)
        F["c0"] = B0[:, :1] - B0
        F["ca"] = B0[:, torch.tensor(self.win_a, device=B0.device)] - B0
        F["sp"] = torch.cat([z[:, None], s1[:, :D - 1]], 1)
        if xp:
            xin = torch.stack([v[-1][0] for v in ver])
            Pin = self.project(xin, e)
            F["xp"] = self.project(xc[:D], e) - Pin
            if xp == 2:
                f = self.project(xc[D:], e)
                F["xf"] = f - Pin
                F["xq"] = (f - self.project(xc[D - 1:D], e)).expand_as(Pin)
        return B0, F

    def project(self, x, e, layers=None):
        """pre-RoPE K, V that every core layer l would produce if the loop input x [D,B,H] arrived at it directly through the
        residual stream (exact for l = 0). Norm + projection only: no attention, no MLP, no backbone call -> [2,D,L,B,C]"""
        E, m = self.E, self.E.m
        n, B = x.shape[:2]
        h = x.reshape(n * B, 1, -1).to(E.dtype)
        K, Vv = [], []
        if self.fam == "huginn":
            h = m.transformer.adapter(torch.cat([h, e.repeat(n, 1, 1)], -1))
        elif self.fam == "dory":
            h = m.model.norm(h) + e.repeat(n, 1, 1)
        for l_ in (range(E.L) if layers is None else layers):
            if self.fam == "ouro":
                ly = m.model.layers[l_]
                z = ly.input_layernorm(h)
                k, v = ly.self_attn.k_proj(z), ly.self_attn.v_proj(z)
            elif self.fam == "huginn":
                blk = m.transformer.core_block[l_]
                _, k, v = blk.attn.Wqkv(blk.norm_1(h)).split(blk.attn.chunks, dim=2)
                if blk.attn.config.qk_bias:
                    k = (k.view(n * B, 1, E.nkv, E.hd) + blk.attn.qk_bias.split(1, dim=0)[1]).to(v.dtype).reshape(n * B, 1, -1)
            else:
                ly = m.model.layers[E.n_pre + l_]
                at, z = ly.self_attn, ly.input_layernorm(h)
                k = at.k_norm(at.k_proj(z).view(n * B, 1, E.nkv, E.hd)).reshape(n * B, 1, -1)
                v = at.v_proj(z)
            K.append(k.float().view(n, B, -1))
            Vv.append(v.float().view(n, B, -1))
        return torch.stack([torch.stack(K, 1), torch.stack(Vv, 1)])

    # ---------------------------------------------------------------- exact first-layer K/V of a committed input
    def layer0(self, x, e, rows):
        """first core layer's pre-RoPE K, V at input x [D,b,H] via the model's own norm/projection chain"""
        E, m = self.E, self.E.m
        D, b = x.shape[:2]
        h = x.reshape(D * b, 1, -1).to(E.dtype)
        if self.fam == "ouro":
            ly = m.model.layers[0]
            z = ly.input_layernorm(h)
            k, v = ly.self_attn.k_proj(z), ly.self_attn.v_proj(z)
        elif self.fam == "huginn":
            blk = m.transformer.core_block[0]
            ee = e[rows].repeat(D, 1, 1)
            z = blk.norm_1(m.transformer.adapter(torch.cat([h, ee], -1)))
            _, k, v = blk.attn.Wqkv(z).split(blk.attn.chunks, dim=2)
            if blk.attn.config.qk_bias:
                kb = blk.attn.qk_bias.split(1, dim=0)[1]
                k = (k.view(D * b, 1, E.nkv, E.hd) + kb).to(v.dtype).reshape(D * b, 1, -1)
        else:
            ly = m.model.layers[E.n_pre]
            z = ly.input_layernorm(m.model.norm(h) + e[rows].repeat(D, 1, 1))
            at = ly.self_attn
            k = at.k_norm(at.k_proj(z).view(D * b, 1, E.nkv, E.hd)).reshape(D * b, 1, -1)
            v = at.v_proj(z)
        return torch.stack([k.float().view(D, b, -1), v.float().view(D, b, -1)])  # [2,D,b,C]

    # ---------------------------------------------------------------- commit
    def commit(self, k, pos, res, e, nat=None, ref=None, nin=None, kf=None):
        """apply every arm's KV spec to the current token; returns the committed banks [2,D,L,B,C] pre-RoPE"""
        ver = res["ver"]
        B0, F = kf if kf is not None else self.kfeats(ver, res["xc"], e, self.need_xp)
        out = B0.clone()
        E = self.E
        for n, arm in enumerate(self.arms):
            sp, r = arm.kv, self.sl(n)
            if not sp.active(k):
                continue
            b0 = B0[:, :, :, r]
            new = b0
            if sp.base == "nat":
                new = nat
            elif sp.base == "ref":
                new = ref[:, :, :, r]
            elif sp.base == "nin":
                new = nin[:, :, :, r]
            elif sp.base == "share":
                m = [int(q) for q in sp.key.split("_")]
                new = b0[:, torch.tensor(m, device=b0.device)]
            elif sp.base == "last":  # every loop reads the bank of the last executed loop
                new = b0[:, -1:].expand_as(b0)
            elif sp.base == "lastx":  # the same single bank, moved towards the final state by the projection (coefficients of the last loop)
                C = self.prof["kv"][sp.key]
                new = (b0[:, -1:] + sp.gain * sum(C["coef"][:, -1:, ..., q][:, :, :, None] * F[nm][:, -1:, :, r] for q, nm in enumerate(C["feats"]))).expand_as(b0)
            elif sp.base in ("sel", "sec", "sec2"):
                new = self.analytic(sp.base, ver, res["xc"], B0, F, r)
            elif sp.base == "l0":
                new = b0.clone()
                new[:, :, 0] = self.layer0(res["xc"][:self.D, r], e, r)
            elif sp.base in ("mix", "rnd"):
                C = self.prof["kv"][sp.key]
                dl = torch.zeros_like(b0)
                for q, nm in enumerate(C["feats"]):
                    f = F[nm][:, :, :, r]
                    if sp.base == "rnd":  # control: same coefficients, donor difference taken from another document
                        f = f.roll(1, dims=3)
                    dl += C["coef"][..., q][:, :, :, None] * f
                if C.get("mu") is not None:
                    dl += C["mu"][:, :, :, None]
                new = b0 + sp.gain * dl
            elif sp.base == "lr":
                new = b0 + sp.gain * self.lowrank(self.prof["lr"][sp.key], res, F, r)
            if sp.clip is not None:
                dl = new - b0
                nb = F["s1"][:, :, :, r].norm(dim=-1, keepdim=True) * sp.clip
                new = b0 + dl * (nb / dl.norm(dim=-1, keepdim=True).clamp_min(EPS)).clamp(max=1.0)
            if sp.rn:
                q = new[0].unflatten(-1, (E.nkv, E.hd))
                q0 = b0[0].unflatten(-1, (E.nkv, E.hd))
                new = torch.stack([(q * q0.norm(dim=-1, keepdim=True) / q.norm(dim=-1, keepdim=True).clamp_min(EPS)).flatten(-2), new[1]])
            mask = torch.ones(2, self.D, self.L, 1, 1, dtype=torch.bool, device=b0.device)
            if sp.which != "KV":
                mask[1 if sp.which == "K" else 0] = False
            if sp.dep is not None:
                mask[:, [i for i in range(self.D) if i not in sp.dep]] = False
            if sp.lay is not None:
                mask[:, :, [i for i in range(self.L) if i not in sp.lay]] = False
            mask = mask & torch.isfinite(new).all(-1, keepdim=True)
            out[:, :, :, r] = torch.where(mask, new, b0)
            if sp.base != "stale":
                kk = self.rot(out[0, :, :, r].unflatten(-1, (E.nkv, E.hd)), rows=r)
                vv = out[1, :, :, r].unflatten(-1, (E.nkv, E.hd))
                self.write(kk, vv, pos, rows=r)
            if sp.post and E.n_post:
                p = pos[r]
                E.Kpost[:, self.ar[r], :, p] = self.N.Kpost[:, torch.arange(self.Bd, device=E.dev), :, p]
                E.Vpost[:, self.ar[r], :, p] = self.N.Vpost[:, torch.arange(self.Bd, device=E.dev), :, p]
        return out

    def analytic(self, kind, ver, xc, B0, F, r):
        out = B0[:, :, :, r].clone()
        for i, v in enumerate(ver):
            if len(v) < 2:
                continue  # no previous round: nothing to extrapolate (stale fallback)
            xo, xp = v[-1][0][r], v[-2][0][r]
            d, v1 = xc[i][r] - xo, xo - xp
            s1 = F["s1"][:, i, :, r]
            if kind == "sel":
                pick = ((xc[i][r] - xp).norm(dim=-1) < d.norm(dim=-1))[None, None, :, None]
                out[:, i] = torch.where(pick, out[:, i] - s1, out[:, i])
            elif kind == "sec" or len(v) < 3:
                al, ok = secant_gate(d, v1)
                out[:, i] += (al * ok)[None, None, :, None] * s1
            else:  # sec2: regularized LS of d in span{v1, v2}
                v2 = xp - v[-3][0][r]
                al, ok = secant2_gate(d, v1, v2)
                out[:, i] += (al[:, 0] * ok)[None, None, :, None] * s1 + (al[:, 1] * ok)[None, None, :, None] * F["s2"][:, i, :, r]
        return out

    def lowrank(self, P, res, F, r):
        """P: {'feats': [...], 'U': [2,D,L] low-rank pairs} -> correction [2,D,L,b,C]; see lf_v2_lowrank fitting"""
        out = torch.zeros_like(F["s1"][:, :, :, r])
        for (w, i, l_), (U, Wt) in P["maps"].items():
            ph = self.lr_phi(P["feats"], res, F, w, i, l_, r)
            out[w, i, l_] = (ph @ U) @ Wt
        return out

    def lr_phi(self, feats, res, F, w, i, l_, r):
        z = []
        for nm in feats:
            if nm == "xd":  # input change not seen by the last evaluation of depth i
                z.append(res["xc"][i][r] - res["ver"][i][-1][0][r])
            else:
                z.append(F[nm][w, i, l_, r])
        return torch.cat(z, -1)

    # ---------------------------------------------------------------- oracle passes (offline; overwrite then restore)
    def oracle_banks(self, Xin, e, pos, kmax, ver, chunk=8):
        """banks of F_i(Xin_i) on the rows' OWN history; the rows' raw latest banks are restored afterwards"""
        Ks, Vs, Ys = [], [], []
        for i0 in range(0, self.D, chunk):
            W = min(chunk, self.D - i0)
            Ys.append(self.group(i0, Xin[i0:i0 + W], e, pos, kmax))
            self.nF_oracle += 1
            a, b = self.read(self.E, i0, W, pos)
            Ks.append(a)
            Vs.append(b)
        self.restore(ver, pos)
        K, Vv = torch.cat(Ks), torch.cat(Vs)
        return torch.stack([self.rot(K.float(), inv=True).flatten(-2), Vv.float().flatten(-2)]), torch.cat(Ys)

    def decompose(self, res, hsn, e, c, pos):
        """SR-01..03: on the rows' OWN history C (same for all branches), per window (a, S):
             Z = sequential F from the actual inherited anchor x_a,  H = sequential F from the native anchor h_a
             I = Z - H (inherited), N = P - Z (new, P = committed), Q = H - h (historical-cache term);  P - h = I + N + Q.
        -> [D+1,B,10]: |P-h|, |I|, |N|, |Q|, <I,N>, <I,Q>, <N,Q>, |h|, |x_a-h_a|, |Z-h|. Banks are restored afterwards."""
        E = self.E
        B = E.B
        A = B // hsn.shape[1]
        out = torch.zeros(self.D + 1, B, 10, device=E.dev)
        nat = hsn.repeat(1, A, 1)
        out[:, :, 7] = nat.norm(dim=-1)
        for a, W, K, S in self.segs:
            z, h = res["xc"][a], nat[a]
            e0 = (z - h).norm(dim=-1)
            for i in range(a, a + S):
                z = E.core(i, z[:, None].to(E.dtype), e, c[1], c[0], c[2])[:, 0].float()
                h = E.core(i, h[:, None].to(E.dtype), e, c[1], c[0], c[2])[:, 0].float()
                self.nF_oracle += 2
                P = res["xc"][i + 1]
                I, N, Q = z - h, P - z, h - nat[i + 1]
                o = out[i + 1]
                o[:, 0], o[:, 1], o[:, 2], o[:, 3] = (P - nat[i + 1]).norm(dim=-1), I.norm(dim=-1), N.norm(dim=-1), Q.norm(dim=-1)
                o[:, 4], o[:, 5], o[:, 6] = (I * N).sum(-1), (I * Q).sum(-1), (N * Q).sum(-1)
                o[:, 8], o[:, 9] = e0, (z - nat[i + 1]).norm(dim=-1)
        self.restore(res["ver"], pos)
        return out

    def restore(self, ver, pos):
        self.write(torch.stack([v[-1][1] for v in ver]), torch.stack([v[-1][2] for v in ver]), pos)

    def native_banks(self, posd):
        """native engine's banks of the current token, pre-RoPE [2,D,L,Bd,C]"""
        K, Vv = self.read(self.N, 0, self.D, posd)
        return torch.stack([self.rot(K.float(), inv=True, rows=slice(0, self.Bd)).flatten(-2), Vv.float().flatten(-2)])


def secant_gate(d, v1, lo=-1.0, hi=2.0, cov=0.1):
    """alpha = <d,v1>/||v1||^2 with clipping; gate closed if v1 ~ 0 or the secant explains < cov of ||d||"""
    n2 = (v1 * v1).sum(-1)
    dv = (d * v1).sum(-1)
    al = (dv / n2.clamp_min(EPS)).clamp(lo, hi)
    c = dv.abs() / (n2.sqrt() * d.norm(dim=-1)).clamp_min(EPS)
    ok = (n2 > 1e-12) & (c > cov)
    return al, ok.float()


def secant2_gate(d, v1, v2, ridge=1e-3, lo=-1.0, hi=2.0, cov=0.1):
    Vm = torch.stack([v1, v2], 1)  # [b,2,H]
    G = Vm @ Vm.transpose(1, 2)
    tr = G.diagonal(dim1=1, dim2=2).sum(-1)
    c = (Vm @ d[:, :, None])[:, :, 0]
    I = torch.eye(2, device=d.device)[None]
    al = torch.linalg.solve(G + (ridge * tr + 1e-20)[:, None, None] * I, c).clamp(lo, hi)
    p = (al[:, :, None] * Vm).sum(1)
    cv = (p * d).sum(-1) / (p.norm(dim=-1) * d.norm(dim=-1)).clamp_min(EPS)
    return al, ((tr > 1e-12) & (cv > cov)).float()


# ------------------------------------------------------------------------------------------------- moments and fitting
def moments(F, T, acc=None, w=None):
    """channelwise second moments of z = (features..., 1, targets...): F [M,...,B,C], T [Q,...,B,C] ->
    S [...,C,M+1+Q,M+1+Q] (summed over B). Everything (pooled / per-head / per-channel fits with or without offset,
    and held-out residuals of ANY coefficients) is derivable from S."""
    z = torch.cat([F, torch.ones_like(F[:1]), T]).double()
    zz = z if w is None else z * w.double().view(*([1] * (z.dim() - 2)), -1, 1)
    S = torch.einsum("m...bc,n...bc->...cmn", zz, z)
    return S if acc is None else acc.add_(S)


def fit_from_moments(S, M, use, tgt, gran, offset, nkv, ridge=1e-3, shrink=None):
    """S [...,C,Z,Z], Z = M+1+Q. use: feature indices; tgt: target index (0-based). gran: 'layer' | 'head' | 'chan'.
    Minimizes sum |t - sum_m c_m f_m - mu|^2. With offset the moments are centered per channel and mu is recovered per
    channel. 'chan' coefficients are shrunk toward the layer-pooled solution with strength `shrink` (fraction of
    the mean pooled diagonal). -> coef [...,C,len(use)], mu [...,C] or None"""
    C = S.shape[-3]
    one, t = M, M + 1 + tgt
    u = torch.tensor(list(use), device=S.device)
    G, c = S[..., u[:, None], u], S[..., u, t]
    n = S[..., one, one]
    if offset:
        mf, mt = S[..., u, one], S[..., one, t]
        nn_ = n.clamp_min(1.0)
        G = G - mf[..., :, None] * mf[..., None, :] / nn_[..., None, None]
        c = c - mf * (mt / nn_)[..., None]

    def solve(G_, c_, r, b0=None):
        dg = G_.diagonal(dim1=-2, dim2=-1)
        lam = r * dg.mean(-1, keepdim=True) + 1e-12 * dg.amax() + 1e-30
        R = torch.diag_embed(lam.expand_as(dg))
        rhs = c_ if b0 is None else c_ + lam * b0
        return torch.linalg.solve(G_ + R, rhs[..., None])[..., 0]

    Gp, cp = G.sum(-3, keepdim=True), c.sum(-2, keepdim=True)
    bp = solve(Gp, cp, ridge)
    if gran == "layer":
        b = bp.expand(*c.shape)
    elif gran == "head":
        Gh = G.unflatten(-3, (nkv, -1)).sum(-3)
        ch = c.unflatten(-2, (nkv, -1)).sum(-2)
        b = solve(Gh, ch, ridge, bp).repeat_interleave(C // nkv, dim=-2)
    else:
        # shrinkage toward the pooled solution relative to the average channel energy
        dg = Gp.diagonal(dim1=-2, dim2=-1) / C
        lam = (shrink if shrink is not None else 0.1) * dg + 1e-30
        b = torch.linalg.solve(G + torch.diag_embed(lam.expand(*c.shape)), (c + lam * bp)[..., None])[..., 0]
    mu = None
    if offset:
        mu = (S[..., one, t] - (S[..., u, one] * b).sum(-1)) / n.clamp_min(1.0)
    return b, mu


def resid_from_moments(S, M, use, tgt, coef, mu):
    """held-out sum over channels of |t - c f - mu|^2 and |t|^2 (zero correction == ratio 1) -> (num, den) [...]"""
    one, t = M, M + 1 + tgt
    u = torch.tensor(list(use), device=S.device)
    w = torch.zeros(*S.shape[:-1], dtype=S.dtype, device=S.device)
    w[..., u] = -coef.to(S.dtype)
    if mu is not None:
        w[..., one] = -mu.to(S.dtype)
    w[..., t] = 1.0
    num = torch.einsum("...m,...mn,...n->...", w, S, w)
    return num.sum(-1), S[..., t, t].sum(-1)


# ------------------------------------------------------------------------------------------------- query taps (attention-output fit)
class QueryTap:
    """records the post-RoPE queries of the native engine's core calls (offline attention-output objective)"""

    def __init__(self, eng):
        self.on, self.q = False, []
        self.fam = eng.fam
        if eng.fam == "huginn":
            orig = eng.rope

            def rope(q, k, freqs_cis):
                a, b = orig(q, k, freqs_cis=freqs_cis)
                if self.on:
                    self.q.append(a[:, 0].float())  # [B,h,hd]
                return a, b
            eng.rope = rope
        elif eng.fam == "ouro":
            mod = sys.modules[type(eng.m).__module__]
            orig = mod.apply_rotary_pos_emb

            def f(q, k, cos, sin, *a_, **kw):
                qq, kk = orig(q, k, cos, sin, *a_, **kw)
                if self.on:
                    self.q.append(qq[:, :, 0].float())
                return qq, kk
            mod.apply_rotary_pos_emb = f
        else:
            raise ValueError("attention-output objective implemented for Ouro / Huginn (no GQA)")


def ao_response(q, K, Vv, dK, dV):
    """first-order response of one attention read to history changes. q [B,h,hd]; K,Vv [B,h,t,hd] native history;
    dK [M,B,h,t,hd], dV [M,B,h,t,hd] (float) -> OK [M,B,h,hd], OV [M,B,h,hd]
    o = sum a_t v_t ; do = sum a_t dv_t + sum a_t (dz_t - zbar) v_t, dz = q.dk/sqrt(hd)"""
    sc = q.shape[-1] ** -0.5
    a = torch.softmax(torch.einsum("bhd,bhtd->bht", q, K) * sc, -1)
    OV = torch.einsum("bht,mbhtd->mbhd", a, dV)
    dz = torch.einsum("bhd,mbhtd->mbht", q, dK) * sc
    dz = dz - (a[None] * dz).sum(-1, keepdim=True)
    OK = torch.einsum("bht,mbht,bhtd->mbhd", a, dz, Vv)
    return OK, OV
