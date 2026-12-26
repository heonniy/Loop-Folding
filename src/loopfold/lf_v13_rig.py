"""lf_v13 executor (docs/LF_V13_RECOVERY_AWARE_CORRECTOR.md). Extends lf_v12_rig without changing it: a string without new keys is executed by lf_v12's code (tests: bitwise).

New keys are appended to the H field after '~':   [hx:...]~k=v:k=v..      (the part before '~' is lf_v12's H, unchanged; empty = no H)
 information path
   md=<key>+<g>     Ouro: middle state z3 = y3 + g C2(phi); md=r raw y3 (default), md=x the exact F_2(h2) (ORACLE, extra calls)
   lk=0             the middle correction is computed but NOT handed to the last corrector (blocked: must equal md=r there)
   mw=1             the corrected middle state is also written to the committed state of depth 3 (K rule, next token's P); default 0 = only the last corrector sees it
   ru=<s|c|n..>     Huginn: these inputs of the next window are taken from the UNCORRECTED outputs: s start, c carried lanes, n anchor of new predictions;   rw=<si> only for the window si
 correction
   nx=<key>+<g>[,<key>+<g>..]   calibrated maps added AFTER the lf_v12 terms (their chain inside the window is not changed). Coefficient file {"N": {lane: map}}, lane "si.j" as in lf_v11
        map = {feats, m, V [F*H,r], U [H,r], mu}  linear;  + {S [r,ns], sm, ss}: state dependent, p = (V'(phi - m)) * (1 + S s~) with s~ the standardised observable scalars
   hb=<g>           gain on the whole lf_v12 term (Z - Y): 0 removes it, 1 = unchanged, -1 flips its sign
   pl=<key>         per token policy: scales of the available directions chosen from observables (coefficient file {"L": ...}, see policy())
   fl=<key>         Ouro last lane, replaces the lf_v12 orthogonal gain:  z4 = base + b(s) q + M phi,  q = beta orth(z3 - p3, y4 - p3), b = B [1, s~ (, cos(O s~ + o))], s = scal_last (coefficient file {"F": ..});
                    base = y4 + the calibrated part of N;  fz=<b> fixes b(s) to a constant, fm=0 drops M, ct = control on (new - N), cn = norm limit of the whole term
   cn=<c>           |new term| <= c |y - x|
 controls and interventions (never deployed)
   ct=neg|rnd|tok|T sign flip / same-norm random direction / direction of another request / exact response with the same d, applied to the new term
   iv=<si>.<j>:<kind>:<amp>  one location only: kind h (the lf_v12 term), n (the nx term), d (input change), r (random, |d|), T (exact response F(x + d) - y), R (random, |T|), E (full error of that depth), Q (random, |E|); adds amp * vector to that output
"""
from __future__ import annotations

import hashlib
import os

import torch

from . import corrop_v3 as V
from . import lf_v11_rig as R11
from . import lf_v12_rig as R12
from .lf_v12_rig import ALLOW, Arm12, Rig12, arm_id12  # noqa: F401
from .lf_v8_rig import EPS, cos, unit
from .lf_v10_rig import clipto

COEF13 = os.path.join(os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")), "lf_v13/coef")
_coef12 = R12.coef
KEYS = ("fl", "fz", "fm", "md", "lk", "mw", "ru", "rw", "nx", "hb", "pl", "cn", "ct", "iv", "pg")


def coef(model, key):
    if (model, key) in R11._C or not os.path.exists(f"{COEF13}/{model}/{key}.pt"):
        return _coef12(model, key)
    keep, R11.COEF = R11.COEF, COEF13
    try:
        return R12._coef11(model, key)
    finally:
        R11.COEF = keep


R11.coef = R12.coef = coef
SCAL = ["log|d|/|x|", "log|u|/|x|", "log|e1|/|v|", "cos(d,u)", "cos(e1,d)", "cos(e1,u)", "cos(d,y)", "log|y|/|x|", "cos(u,b)", "log|v|/|b|", "cos(a,u)", "log|a|/|u|", "cos(v,e1)", "log|H|/|u|", "cos(H,u)", "log|N|/|u|", "cos(N,u)", "cos(N,H)"]


def scalars(d, u, x, y, e1, v, b, a, h, n):
    """observable scalars of one lane after the call: d = adopted input change, u = y - x, e1 = first observed prediction error, a = attention output sum, h / n = lf_v12 / new correction vectors"""
    q = lambda t: t.norm(dim=-1).clamp_min(EPS)  # noqa: E731
    lg = lambda p, r: (q(p) / q(r)).clamp(1e-4, 1e4).log()  # noqa: E731
    return torch.stack([lg(d, x), lg(u, x), lg(e1, v), cos(d, u), cos(e1, d), cos(e1, u), cos(d, y), lg(y, x), cos(u, b), lg(v, b), cos(a, u), lg(a, u), cos(v, e1), lg(h, u), cos(h, u), lg(n, u), cos(n, u), cos(n, h)], -1).float()


def orth(d, u):
    return d - (d * u).sum(-1, keepdim=True) / u.pow(2).sum(-1, keepdim=True).clamp_min(1e-12) * u


def scal_last(X, Y, z3, x0, a3, beta):
    """21 observable scalars of the last Ouro lane (scalL of scripts/lf_v13_ouro.py)"""
    p2, p3, h2, y3, y4 = X[1], X[2], Y[0], Y[1], Y[2]
    n1 = lambda t: t.norm(dim=-1).clamp_min(1e-9)  # noqa: E731
    q = beta * orth(z3 - p3, y4 - p3)
    a = scalars(z3 - p3, y4 - p3, p3, y4, h2 - p2, X[0] - x0, X[0], a3, q, 0 * q)[:, :15]
    b = torch.stack([(n1(z3 - y3) / n1(y3)).log(), (n1(h2 - p2) / n1(h2)).log(), cos(h2 - p2, y3 - p2), cos(z3 - y3, h2 - p2), (n1(y3 - p2) / n1(p2)).log(), cos(z3 - p3, y3 - p3)], -1)
    return torch.cat([a, b.float()], -1).float()


def apply_map(w, phi, s=None):
    if "S" not in w:
        return R11.low(w, phi)
    H, p = phi[0].shape[-1], 0.0
    for n, f in enumerate(phi):
        p = p + (f - w["m"][n]) @ w["V"][n * H:(n + 1) * H]
    p = p * (1 + ((s - w["sm"]) / w["ss"]).clamp(-3, 3) @ w["S"].T)
    return p @ w["U"].T + w["mu"]


class Arm13(Arm12):
    def __init__(self, s, D, model):
        name, _, body = s.partition("=")
        body, _, hist = body.partition("@")
        p = (body.split("|") + [""] * 5)[:5]
        h, _, new = p[1].partition("~")
        q = [p[0], h, *p[2:]]
        super().__init__(f"{name}=" + "|".join(q) + (f"@{hist}" if hist else ""), D, model)
        self.raw, self.fields = s, p
        plain, _, iv = (":" + new).partition(":iv=")               # iv has ':' inside and comes last
        self.y3 = dict(t.split("=", 1) for t in plain.split(":") if t)
        if iv:
            self.y3["iv"] = iv
        assert set(self.y3) <= set(KEYS), self.y3
        y, load = self.y3, lambda k: coef(model, k)  # noqa: E731
        two = lambda t: (t.rpartition("+")[0], float(t.rpartition("+")[2]))  # noqa: E731
        self.mid = None
        if y.get("md", "r") not in ("r", "x"):
            k, g = two(y["md"])
            self.mid = (load(k)[0]["N"], g)
            self.csha.append(load(k)[1])
        self.nx = []
        for t in y["nx"].split(",") if "nx" in y else ():
            k, g = two(t)
            self.nx.append((load(k)[0]["N"], g))
            self.csha.append(load(k)[1])
        self.pl = load(y["pl"])[0]["L"] if "pl" in y else None
        if self.pl:
            self.csha.append(load(y["pl"])[1])
        self.fl = None
        if "fl" in y:
            t = load(y["fl"])
            self.fl = t[0].get("F", t[0])
            self.csha.append(t[1])
            self.need_rec = True
        fs = set(self.fl["map"]["feats"]) if self.fl and self.fl["map"] else set()
        fs |= {f for c, _ in self.nx + ([self.mid] if self.mid else []) for w in c.values() for f in w["feats"]}
        self.need_scal = self.pl is not None or any("S" in w for c, _ in self.nx for w in c.values())
        self.need_rec |= bool(fs & {"a", "ml", "a2", "a3", "m2", "m3"}) or self.need_scal
        self.need_mem |= any(f[:2] == "pm" for f in fs)
        if y.get("md") == "x" or y.get("ct") == "T" or (y.get("iv", "").split(":") + ["", ""])[1] in ("T", "R", "E", "Q"):
            self.online = False
        self.exact_hs |= y.get("md") == "x"


def arm_id13(arm, impl, dtype):
    return hashlib.sha256((arm_id12(arm, impl, dtype) + str(sorted(arm.y3.items()))).encode() + open(__file__, "rb").read()).hexdigest()[:12]


class Rig13(Rig12):
    def pickc(self, c, si, j):
        w0 = "c" if si not in self.arm.win else "f" if si == min(self.arm.win) else "l"
        return next((c[t] for t in (f"{si}.{j}", f"{w0}.{j}") if t in c), None)

    def ft13(self, f, X, Y, Zc, j, si, e):
        """observables of lane j (0-based) after the call; Zc = the states the chain hands on"""
        x, y, av = X[j], Y[j], self.arm.win[si][0] - self.arm.segs[si][0] if si in self.arm.win else None
        if f == "d":
            return Zc[j] - x
        if f == "dr":
            return Y[j - 1] - x
        if f == "e1":
            return Y[0] - X[1]
        if f == "en":
            return Y[av] - X[av + 1] if av is not None else torch.zeros_like(x)
        if f == "u":
            return y - x
        if f == "u1":
            return Y[1] - X[1]
        if f == "x":
            return x
        if f == "y":
            return y
        if f == "h":
            return Zc[j + 1] - y
        if f in ("a", "ml"):
            return sum(t[:, 0].float() for t in [self.pick("a" if f == "a" else "m", l, [self.arm.segs[si][0] + j]) for l in range(self.L)])
        if f == "e1o":                                             # part of e2 orthogonal to the observed change of its own lane
            e, u = Y[0] - X[1], Y[1] - X[1]
            return e - (e * u).sum(-1, keepdim=True) / u.pow(2).sum(-1, keepdim=True).clamp_min(1e-12) * u
        if f == "p3p2":
            return X[2] - X[1]
        if f in ("p2", "p3"):
            return X[int(f[1]) - 1]
        if f in ("h2", "y3", "y4"):
            return Y[int(f[1]) - 2]
        if f == "u2":
            return Y[2] - X[2]
        if f in ("a2", "a3", "m2", "m3"):                          # branch sums of an Ouro lane (depth)
            return sum(t[:, 0].float() for t in [self.pick(f[0], l, [int(f[1])]) for l in range(self.L)])
        if f == "mx":                                              # Ouro: middle error handed over by the chosen middle state
            return Zc[j] - x
        return self.phi(f, si, self._st13, self._av13, e)

    def corr10(self, X, Y, a, W, S, si, e, pos, kmax):
        k = self.arm.y3
        if "ru" in k and si in self._ru:                           # the inputs this window really used
            X = self._ru[si]
        if not k or W == 1 or si not in self.arm.win:
            return super().corr10(X, Y, a, W, S, si, e, pos, kmax)
        assert self.arm.h10 is not None, "an H field is needed ('hx:A=0' = nothing)"
        self._st13, self._av13, Yc, mid = self._st, self._av, Y, None
        if self.arm.segs[si][1] == 3 and self.fam == "ouro" and k.get("md", "r") != "r":
            if k["md"] == "x":
                mid = self.hs[a + 2]
            else:
                w = self.pickc(self.arm.mid[0], si, 1)
                ft = lambda f: self.ft13(f, X, Y, torch.cat([X[:1], Y]), 1, si, e)  # noqa: E731
                T2 = apply_map(w, [ft(f) for f in w["feats"]])
                mid = Y[1] + self.arm.mid[1] * (T2 + w["geo"] * ft("e1o") if w.get("geo") else T2)
                mid = V.retract(mid, Y[1]) if V.NORM["on"] else mid
        iv1 = self.iv(si, 1) if self.fam == "ouro" and W == 3 else None
        if iv1 is not None:                                        # intervention on the middle state that the last corrector reads
            z_ = Y[1] if mid is None else mid
            q_ = self.ivec(iv1, torch.zeros_like(z_), torch.zeros_like(z_), a + 1, X[1], Y[0] - X[1], Y[1], e, pos, kmax, z_)
            self.inj = q_.norm(dim=-1) / z_.norm(dim=-1).clamp_min(EPS)
            mid = V.retract(z_ + q_, Y[1]) if V.NORM["on"] else z_ + q_
        if mid is not None:
            if k.get("lk") != "0":
                Yc = torch.stack([Y[0], mid, Y[2]])
        Z = super().corr10(X, Yc, a, W, S, si, e, pos, kmax)       # lf_v12's chain; the last lane's own output is untouched by the substitution
        Zc = Z
        if mid is not None:
            Z = torch.stack([Z[0], Z[1], mid if k.get("mw") == "1" else Y[1], Z[3]])
        if self.arm.fl is not None:
            Z[3] = self.last13(X, Y, Y[1] if mid is None or k.get("lk") == "0" else mid, a, W, S, si, e, pos, kmax)
        if not any(q in k for q in ("nx", "hb", "pl", "iv")):
            return Z
        Z, hb = list(Z), float(k.get("hb", 1))
        for j in range(1, W):
            if self.fam == "ouro" and j != W - 1:
                continue
            x, y = X[j], Y[j]
            H_ = Zc[j + 1] - y
            N_, any_ = torch.zeros_like(y), False
            ws = [(self.pickc(c, si, j), g) for c, g in self.arm.nx]
            if self.arm.need_scal:
                g_ = lambda f: self.ft13(f, X, Y, Zc, j, si, e)  # noqa: E731
                base = (g_("d"), y - x, x, y, g_("e1"), g_("v"), g_("b"), g_("a"), H_)
            for w, g in ws:
                if w is None:
                    continue
                any_ = True
                s = scalars(*base, torch.zeros_like(y)) if "S" in w else None
                N_ = N_ + g * apply_map(w, [self.ft13(f, X, Y, Zc, j, si, e) for f in w["feats"]], s)
            if "cn" in k:
                N_ = clipto(N_, float(k["cn"]) * (y - x).norm(dim=-1))
            if "ct" in k and any_:
                N_ = self.control(k["ct"], N_, a + j, x, Zc[j] - x, y, e, pos, kmax)
            if self.arm.pl is not None:
                q = self.pickc(self.arm.pl, si, j)
                if q is not None:
                    c = self.policy(q, scalars(*base, N_))
                    H_, N_, any_ = c[:, :1] * H_, c[:, 1:2] * N_, True
            iv = self.iv(si, j)
            if not any_ and hb == 1 and iv is None:
                continue
            z = y + hb * H_ + N_
            if iv is not None:
                q_ = self.ivec(iv, H_, N_, a + j, x, Zc[j] - x, y, e, pos, kmax, z)
                self.inj = q_.norm(dim=-1) / z.norm(dim=-1).clamp_min(EPS)
                z = z + q_
            Z[j + 1] = V.retract(z, y) if V.NORM["on"] else z
        return torch.stack(Z)

    def last13(self, X, Y, z3, a, W, S, si, e, pos, kmax):
        w, y, x = self.arm.fl, Y[2], X[2]
        q = w["beta"] * orth(z3 - x, y - x)
        base = y
        if "cal" in self.arm.xh and not w.get("repl"):             # N's calibrated part, always computed from the raw y3
            base = super().corr10(X, Y, a, W, S, si, e, pos, kmax)[3] - w["beta"] * orth(Y[1] - x, y - x)
        s = scal_last(X, Y, z3, self.x0, self.ft13("a3", X, Y, None, 2, si, e), w["beta"])
        t = ((s - w["sm"]) / w["ss"]).clamp(-3, 3)
        f = [torch.ones_like(t[:, :1]), t] + ([torch.cos(t @ w["Om"] + w["ph"])] if w["Om"].shape[1] else [])
        b = float(self.arm.y3["fz"]) if "fz" in self.arm.y3 else (torch.cat(f, -1) @ w["b"])[:, None]
        self.bl_ = b
        z = base + b * q
        if w["map"] and self.arm.y3.get("fm") != "0":
            m, Zc = w["map"], torch.stack([X[0], Y[0], z3])
            v = torch.cat([self.ft13(g, X, Y, Zc, 2, si, e) - m["m"][n] for n, g in enumerate(m["feats"])], -1) @ m["V"]
            z = z + (v @ m["U"].T if m["U"] is not None else v) + m["mu"]
        if "ct" in self.arm.y3:                                    # negative controls act on the change against N
            zN = super().corr10(X, Y, a, W, S, si, e, pos, kmax)[3]
            z = zN + self.control(self.arm.y3["ct"], z - zN, a + 2, x, z3 - x, y, e, pos, kmax)
        if "cn" in self.arm.y3:                                    # norm limit relative to |y - x|
            z = y + clipto(z - y, float(self.arm.y3["cn"]) * (y - x).norm(dim=-1))
        return V.retract(z, y) if V.NORM["on"] else z

    def policy(self, q, s):
        """predicted loss change of scales c = (c_H, c_N):  l(c) = c' g(I) + c' B c / 2,  g(I) = G [1, s~]; minimised in the box, then the reference scale is kept unless the predicted gain exceeds the margin"""
        t = torch.cat([torch.ones_like(s[:, :1]), ((s - q["sm"]) / q["ss"]).clamp(-3, 3)], -1)
        ls = t @ q["G"].T                                          # [B, n actions]: predicted loss of every action relative to the reference action
        ls = ls + q["bias"]
        i = ls.argmin(-1)
        best = ls.gather(-1, i[:, None])[:, 0]
        i = torch.where(best < -q["margin"], i, torch.full_like(i, int(q["ref"])))
        self.act_ = i
        return q["C"][i]

    def control(self, c, N_, i, x, d, y, e, pos, kmax):
        n = N_.norm(dim=-1, keepdim=True)
        if c == "neg":
            return -N_
        if c == "rnd":
            return n * unit(self.rnd(N_, pos + 7 * i))
        if c == "tok":
            return n * unit(N_.roll(1, 0))
        if c == "T":
            return self.F_diag(i, x + d, e, pos, kmax) - y
        raise ValueError(c)

    def iv(self, si, j):
        if "iv" not in self.arm.y3:
            return None
        w, k, g = self.arm.y3["iv"].split(":")
        return (k, float(g)) if w == f"{si}.{j}" else None

    def ivec(self, iv, H_, N_, i, x, d, y, e, pos, kmax, z=None):
        k, g = iv
        if k == "h":
            return g * H_
        if k == "n":
            return g * N_
        if k == "d":
            return g * d
        if k == "r":
            return g * d.norm(dim=-1, keepdim=True) * unit(self.rnd(d, pos + 7 * i))
        if k == "T":
            return g * (self.F_diag(i, x + d, e, pos, kmax) - y)
        if k in ("E", "Q", "R"):
            v = self.hn_[i + 1] - z if k != "R" else self.F_diag(i, x + d, e, pos, kmax) - y
            return g * (v if k == "E" else v.norm(dim=-1, keepdim=True) * unit(self.rnd(d, pos + 7 * i)))
        raise ValueError(k)

    # ---------------------------------------------------------------- which state the next window reads
    def raw_at(self, i):
        return self.raw_[i - 1] if i - 1 in self.raw_ else self.x0

    def newp(self, si, first, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, consumed):
        ru = self.arm.y3.get("ru", "")
        if "n" not in ru or first or self.arm.y3.get("rw", str(si)) != str(si) or not consumed:
            return super().newp(si, first, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, consumed)
        c, t = {k: (self.raw_at(k) if k else com[0]) for k in com}, {k: self.raw_at(k) for k in tail}      # the anchor and the step it is extrapolated from
        return super().newp(si, first, a, i, c[a], c[a] - c[a - 1], c, t, avail, teacher, e, pos, kmax, consumed)

    def group(self, i0, X, e, pos, kmax, oracle=False):
        ru = self.arm.y3.get("ru", "")
        if ru and not oracle and X.shape[0] > 1 and i0 > 0:
            si = next(n for n, (a, W, _) in enumerate(self.arm.segs) if a == i0 and W == X.shape[0])
            if self.arm.y3.get("rw", str(si)) == str(si):
                X, av = X.clone(), self.arm.win[si][0] if si in self.arm.win else i0 + X.shape[0] - 1
                if "s" in ru:
                    X[0] = self.raw_at(i0)
                if "c" in ru:
                    for k in range(1, X.shape[0]):
                        if i0 + k <= av:
                            X[k] = self.raw_at(i0 + k)
                self._ru[si] = X
        return super().group(i0, X, e, pos, kmax, oracle)

    def run10(self, h0, e, pos, kmax):
        self._ru, self.act_ = {}, None
        return super().run10(h0, e, pos, kmax)
