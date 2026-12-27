"""lf_v14 executor (docs/LF_V14_JOINT_CORRECTION.md). Extends lf_v13_rig without changing it: a string without new keys is executed by lf_v13's code (tests: bitwise).

lf_v13 stored ONE state per depth (com[i]); it was read by three later consumers. New keys, appended to the H field after '~' like lf_v13's, choose them independently:
   md / lk          what the LAST CORRECTOR reads (lf_v13: md=<C2 map>+g gives z3; lk=0 computes z3 but hands over y3)
   sk=<y|z|x>       Ouro: what K/V OF BANK 3 are rebuilt from (lf_v8's dl, lf_v10's kx, the delayed lane dx=k of the next token, kq below).  y raw y3, z corrected z3, x exact F_2(h2) (ORACLE, extra calls)
   sp=<y|z>         Ouro: the depth-3 state the next token's PREDICTOR and request memory see (default y whenever sk is given)
   Without sk / sp both are com[3] as in lf_v13 (y3, or z3 with mw=1).
 K/V corrector without extra lanes
   kq=<key>+<gk>+<gv>   K, V of stale depth i  += map_i(phi) for every layer: {"K": {depth: {feats, m [f,H], V [f*H,r], UK [L,r,nkv*hd], UV, bK [L,nkv*hd], bV}}}; K is estimated before RoPE and rotated to the position.
                        phi are states the call and H already have.  Runs after the older K operators and after the request memory is stored, so P never sees it.
   kl=<lo-hi[+lo-hi]>   only these layers (the others are not computed);   kd=<i+i..>  only these depths;   k0=1  layer 0 exact by projection of the adopted input instead of the map
 where to spend correction (recovery-aware rules)
   hm=<si.j+..>|last<n>|win<si>.<si>..   lanes that get the lf_v13 map nx;   bm=<same>  lanes that get the older hx terms.   Other lanes are not computed.
   rt=<key>[:rv=<sh|rnd|per>]     Ouro, token rule from observables: {"R": {"H": w, "K": w}}, w = {sm, ss, b, tau, frac}: correct iff [1, s~] b < tau, s = scal_last with the raw y3 (known before C2 runs)
                        rv: sh scores of another request, rnd a random subset of the same expected size, per every token whose position falls in the first frac of a period of 20 (position only)
"""
from __future__ import annotations

import hashlib
import os

import torch

from . import lf_v11_rig as R11
from . import lf_v12_rig as R12
from . import lf_v13_rig as R13
from .lf_v13_rig import ALLOW, Arm13, Rig13, arm_id13, scal_last  # noqa: F401

COEF14 = os.path.join(os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")), "lf_v14/coef")
_coef13 = R13.coef
NBMU = 0.1                                                         # ridge of neigh, relative to the mean diagonal (analysis/lf_v14/neigh_*.json)
NEW = ("sk", "sp", "kq", "kl", "kd", "k0", "hm", "bm", "rt", "rv")


def coef(model, key):
    if (model, key) in R11._C or not os.path.exists(f"{COEF14}/{model}/{key}.pt"):
        return _coef13(model, key)
    assert not any(os.path.exists(f"{COEF14}/../../{v}/coef/{model}/{key}.pt") for v in ("lf_v11", "lf_v12", "lf_v13")) or key.startswith("syn"), f"{key}: a frozen coefficient file of an earlier version has this name"
    keep, R11.COEF = R11.COEF, COEF14
    try:
        return R12._coef11(model, key)
    finally:
        R11.COEF = keep


R11.coef = R12.coef = R13.coef = coef


def neigh(X, Y, d, mu):
    """response of a lane to d read from the lanes of the same call: c = ridge(d on input differences), result = output differences @ c.  X, Y [W,B,H], d [B,H]"""
    X = X[:Y.shape[0]]                                             # the executor may carry one more input than the call had lanes
    DX, DY = X[1:] - X[:-1], Y[1:] - Y[:-1]
    G = torch.einsum("ibh,jbh->bij", DX, DX)
    m = G.shape[-1]
    G = G + mu * G.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(m, device=G.device, dtype=G.dtype)
    q = torch.einsum("ibh,bh->bi", DX, d)
    if m == 2:                                                     # Ouro: written out, because linalg.solve reads its status on the host and cannot be captured into a CUDA graph
        det = (G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] * G[:, 1, 0]).clamp_min(torch.finfo(G.dtype).tiny)
        c = torch.stack([G[:, 1, 1] * q[:, 0] - G[:, 0, 1] * q[:, 1], G[:, 0, 0] * q[:, 1] - G[:, 1, 0] * q[:, 0]], 1) / det[:, None]
    else:
        c = torch.linalg.solve(G, q[..., None])[..., 0]
    return torch.einsum("bi,ibh->bh", c, DY)


def layers(s, L):
    if s is None:
        return list(range(L))
    o = []
    for t in s.split("+"):
        a, _, b = t.partition("-")
        o += range(int(a), int(b or a) + 1)
    return sorted(set(o))


def lanes(s, segs):
    """set of (window, lane)"""
    W = [(si, w) for si, (_, w, _) in enumerate(segs) if w > 1]
    if s.startswith("last"):
        n = int(s[4:] or 1)
        return {(si, j) for si, w in W for j in range(max(1, w - n), w)}
    if s.startswith("win"):                                        # win<a>.<b>..  : last lane of these windows
        k = {int(t) for t in s[3:].split(".")}
        return {(si, w - 1) for si, w in W if si in k}
    if s == "none":
        return set()
    return {tuple(map(int, t.split("."))) for t in s.split("+")}


class Arm14(Arm13):
    def __init__(self, s, D, model):
        name, _, body = s.partition("=")
        body, _, hist = body.partition("@")
        p = (body.split("|") + [""] * 5)[:5]
        h, _, new = p[1].partition("~")
        plain, _, iv = (":" + new).partition(":iv=")
        kv = [t for t in plain.split(":") if t]
        self.y4 = dict(t.split("=", 1) for t in kv if t.split("=")[0] in NEW)
        rest = [t for t in kv if t.split("=")[0] not in NEW]
        y = self.y4
        if ("sk" in y or "sp" in y) and not any(t.startswith("mw=") for t in rest):
            rest.append("mw=1")                                    # expose z3 at depth 3; both consumers are then set explicitly
        q = list(p)
        q[1] = h + ("~" + ":".join(rest + (["iv=" + iv] if iv else [])) if rest or iv else "")
        super().__init__(f"{name}=" + "|".join(q) + (f"@{hist}" if hist else ""), D, model)
        self.raw, self.fields = s, p
        assert not (y.get("sk", "y") == "z" or y.get("sp", "y") == "z") or self.mid is not None or self.y3.get("md") == "x", "z needs a middle correction (md=)"
        if y.get("sk") == "x":
            self.exact_hs, self.online = True, False
        self.hmask = lanes(y["hm"], self.segs) if "hm" in y else None
        if "bm" in y:
            m, on, segs = lanes(y["bm"], self.segs), self.h10.on, self.segs
            self.h10.on = lambda i, si, *a: (si, i - segs[si][0]) in m and on(i, si, *a)
        self.kq = None
        if "kq" in y:
            k, gk, gv = y["kq"].rsplit("+", 2)
            c = coef(model, k)
            self.csha.append(c[1])
            L = next(iter(c[0]["K"].values()))["UK"].shape[0]
            ls = [l for l in layers(y.get("kl"), L) if not (l == 0 and y.get("k0") == "1")]
            dep = {int(i) for i in c[0]["K"]} & (set(map(int, y["kd"].split("+"))) if "kd" in y else set(self.stale))
            self.kq = {}
            for i in sorted(dep):
                w = c[0]["K"][str(i)]
                full = len(ls) == L
                self.kq[i] = dict(w, gk=float(gk), gv=float(gv), ls=ls, **{n: (w[n] if full else w[n][ls]) for n in ("UK", "UV", "bK", "bV")})
            self.need_rec |= any(f in ("a2", "a3", "m2", "m3", "a", "ml", "la", "lm") for w in self.kq.values() for f in w["feats"])
            self.klidx = None if len(ls) == L else torch.tensor(ls, device="cuda" if torch.cuda.is_available() else "cpu")
        self.rt = None
        if "rt" in y:
            c = coef(model, y["rt"])
            self.csha.append(c[1])
            self.rt = c[0]["R"]
            self.need_rec = True


def arm_id14(arm, impl, dtype):
    return hashlib.sha256((arm_id13(arm, impl, dtype) + str(sorted(arm.y4.items()))).encode() + open(__file__, "rb").read()).hexdigest()[:12]


class Rig14(Rig13):
    def pickc(self, c, si, j):
        if self.arm.hmask is not None and self.arm.nx and (si, j) not in self.arm.hmask:
            return None
        return super().pickc(c, si, j)

    def ft13(self, f, X, Y, Zc, j, si, e):
        if f in ("nb", "nb2"):                                     # nb the lane that asks, nb2 always lane 1 (Ouro: the middle one)
            i = 1 if f == "nb2" else j
            return neigh(X, Y, (Zc[j] if i == j and f == "nb" else Y[0]) - X[i], NBMU)
        return super().ft13(f, X, Y, Zc, j, si, e)

    def corr10(self, X, Y, a, W, S, si, e, pos, kmax):
        y = self.arm.y4
        self.xy_[si] = (X, Y)
        self.gH = self.gK = None
        if self.arm.rt is not None and self.fam == "ouro" and W == 3:      # decided from what is known when the parallel call returns
            s = scal_last(X, Y, Y[1], self.x0, self.ft13("a3", X, Y, None, 2, si, e), .25)
            self.gH, self.gK = (self.gate(self.arm.rt[k], s, pos) if k in self.arm.rt else None for k in "HK")
        Z = super().corr10(X, Y, a, W, S, si, e, pos, kmax)
        if self.fam == "ouro" and W == 3:
            if self.gH is not None:
                Z = torch.cat([Z[:3], torch.where(self.gH[:, None], Z[3], Y[2])[None]])
            self.z3_ = Z[2]
            if "sk" in y or "sp" in y:
                pick = {"y": Y[1], "z": Z[2], "x": self.hs[3] if y.get("sk") == "x" else None}
                self.sp_ = pick[y.get("sp", "y")]
                Z = torch.stack([Z[0], Z[1], pick[y.get("sk", "y")], Z[3]])
        return Z

    def gate(self, w, s, pos):
        v = self.arm.y4.get("rv")
        n = pos.shape[0]
        if v == "rnd":                                             # seeded, a function of the position only: independent of batch order
            return torch.frac(torch.sin(pos.float() * 12.9898 + 4.1414) * 43758.5453).abs() < w["frac"]
        if v == "per":
            return (pos % 20).float() < 20 * w["frac"]
        q = torch.cat([torch.ones_like(s[:, :1]), ((s - w["sm"]) / w["ss"]).clamp(-3, 3)], -1) @ w["b"]
        if v == "sh":
            q = q.roll(1, 0) if n > 1 else q
        return q < w["tau"]

    # ---------------------------------------------------------------- K/V
    def kfeat(self, f, i):
        """observables of stale depth i after the token is finished"""
        x, y, z = self.evin[i], self.raw_[i], self.com[i]
        if f == "d":
            return z - x
        if f == "x":
            return x
        if f == "u":
            return y - x
        if f == "z":
            return z
        if f == "dy":                                              # against the raw previous output, whatever sk says
            return self.raw_[i - 1] - x
        assert self.fam == "ouro", f
        X, Y = self.xy_[1]
        if f in ("la", "lm"):                                      # attention / MLP branch sum of the lane of this depth
            return self.ft13(f"{f[1]}{i}", X, Y, None, 1, 1, None)
        if f == "dz":
            return self.z3_ - X[2]
        return self.ft13(f, X, Y, torch.cat([X[:1], Y]), 1, 1, None)

    def kv_map(self, pos):
        E, W = self.E, self.arm.kq
        for i, w in W.items():
            H, p = self.H, 0.0
            for n, f in enumerate(w["feats"]):
                p = p + (self.kfeat(f, i) - w["m"][n]) @ w["V"][n * H:(n + 1) * H]
            for g, U, b, bank in ((w["gk"], w["UK"], w["bK"], E.Ks), (w["gv"], w["UV"], w["bV"], E.Vs)):
                if g == 0:
                    continue
                t = (torch.einsum("br,lrc->lbc", p, U) + b[:, None]).unflatten(-1, (E.nkv, E.hd)) * g      # [L',B,nkv,hd]
                if self.gK is not None:
                    t = t * self.gK[None, :, None, None]
                if bank is E.Ks:
                    t = self.rotk(t)
                if self.arm.klidx is None:
                    bank[:, i].add_(t.to(E.dtype))
                else:
                    bank[:, i].index_add_(0, self.arm.klidx, t.to(E.dtype))
            if self.arm.y4.get("k0") == "1":
                k0, v0 = E.proj(0, self.enter(self.com[i][None], self.e_))
                E.Ks[0, i] = self.rotk(k0.view(1, self.Bd, E.nkv, E.hd))[0].to(E.dtype)
                E.Vs[0, i] = v0.view(self.Bd, E.nkv, E.hd).to(E.dtype)

    # ---------------------------------------------------------------- one token
    def run10(self, h0, e, pos, kmax):
        self.xy_, self.sp_, self.z3_, self.e_, self.gH, self.gK = {}, None, None, e, None, None
        r = super().run10(h0, e, pos, kmax)
        if self.sp_ is not None:                                   # the next token's P reads sp, never sk
            r["xc"][3] = self.sp_
            if self.mem is not None and self.own_mem and self.arm.need_mem:
                self.mem[3] = self.sp_
        return r

    def remember(self, allY, pin, com, e, pos, kmax):
        super().remember(allY, pin, com, e, pos, kmax)
        if self.arm.kq:
            self.rope10(pos)
            self.kv_map(pos)
