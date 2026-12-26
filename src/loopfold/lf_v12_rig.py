"""lf_v12 executor (docs/LF_V12_TRAJECTORY_CORRECTION.md): one trajectory model estimated twice. Extends lf_v11_rig without changing it; a string without new keys is executed by lf_v11's code (tests: bitwise).

Coefficient files (lf_v12/coef/<model>/<key>.pt, looked up before lf_v11's): P as lf_v11; T {window: feats, m, V, mu [K',H], D [K',H,r], G [r,H]} prior q_k = b + mu_k + D_k V'(phi - m);
H {window.lane: feats, U, V}, a low-rank map of the innovation nu, U = eta D_k (SHARED), C_k (RELAXED) or free (IND).
new features of H   nu = first new output - q_1     n3 = second new output - q_2 (evaluated at the PREDICTED input: a proxy, not a state); o2 = second new output - second new input     qm = q_k - y_k (prior mix)
rf = fixed random ReLU features of (v, b, previous token's final state)
new keys of hx      cl=<j+j..> only these lanes get the calibrated term   ad=<depth> the A= term only at this depth   cw=1 calibrated term in the first window only
                    fr=1  gain times the fraction of nu that the shared columns explain (observable)
                    mq=<g>:mw=o|p  z = y + g (q - y), q prior (o) or updated (p) trajectory, added to the other terms
                    on=<eta>[:ol=<lam>:oc=<cap>:op=1:oi=1]  ONLINE dictionary: the columns are the displacements of the neighbours P selected, one coefficient vector for all distances, solved from nu;
                      |term| <= cap |nu|;  op=1 neighbour order rolled for the corrected distances (correspondence broken);  oi=1 coefficients solved per output from its own y_k - q_k (not shared)
new keys of m       ow=d|m|b|c   ORACLE direction / length / both / best coefficients on the selected neighbours, against the sequential state of the same history
                    sg=<r0>+<w>[+<f>][_..]  calibrated step times f + (1 - f) clip((rho - r0) / w, 0, 1), rho = |c|^2 / (|c|^2 + s^2(phi)): expected share of the step that is right; log s^2 is a closed-form regression on observable scalars (entry SG of the coefficient file)
                    ga=1  calibrated step times (1 + cos(calibrated, online step)) / 2, both known before the call
"""
from __future__ import annotations

import hashlib
import json
import os

import torch

from . import lf_v11_rig as R11
from .lf_v10_rig import Mem, clipto, solve_spd, take
from .lf_v11_rig import ALLOW, Arm11, Eng10, Rig11, arm_id11, low  # noqa: F401
from .lf_v8_rig import EPS, cos, unit

COEF12 = os.path.join(os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")), "lf_v12/coef")
PX12, HX12 = ("ow", "ga", "sg"), ("cl", "ad", "cw", "fr", "mq", "mw", "on", "ol", "oc", "op", "oi")
_coef11 = R11.coef


def coef(model, key):
    if (model, key) in R11._C or not os.path.exists(f"{COEF12}/{model}/{key}.pt"):
        return _coef11(model, key)
    keep, R11.COEF = R11.COEF, COEF12
    try:
        return _coef11(model, key)
    finally:
        R11.COEF = keep


RF, _G = 8192, {}


def rf(v, b, pm):
    """fixed random features (seeded, never trained): |v| relu(G' [v^, b^, pm^]), G ~ N(0, 1), x^ = x / |x|"""
    H = v.shape[-1]
    if (H, v.device) not in _G:
        _G[(H, v.device)] = torch.randn(3 * H, RF, generator=torch.Generator().manual_seed(12)).to(v.device) / 3 ** .5
    return v.norm(dim=-1, keepdim=True) * torch.relu(torch.cat([unit(v), unit(b), unit(pm)], -1) @ _G[(H, v.device)])


SGN = ["|c|/|v|", "cos(c,v)", "cos(c,b)", "cos(c,pm-b)", "log|v|/|b|", "cos(v,b)", "cos(b,pm)", "log|pm-b|/|b|"]


def sgu(c, v, b, pm):
    """observable scalars of a predicted step (one more argument of the shrinkage, no state is added)"""
    n, g = (lambda x: x.norm(dim=-1).clamp_min(EPS)), pm - b
    return torch.stack([n(c) / n(v), cos(c, v), cos(c, b), cos(c, g), (n(v) / n(b)).log(), cos(v, b), cos(b, pm), (n(g) / n(b)).log()], -1).float()


_low11 = R11.low


def low12(c, phi, r=None):
    out = _low(c, phi, r)
    if "sg" not in c:
        return out
    k, q, iv, ib, ip = c["sg"]
    z = torch.cat([(sgu(out, phi[iv], phi[ib], phi[ip]) - q["m"]) / q["sd"], torch.ones_like(out[:, :1])], -1)
    v2 = phi[iv].pow(2).sum(-1).clamp_min(EPS)
    e = out.pow(2).sum(-1) / v2
    rho = e / (e + (z @ q["lognoise"]).clamp(-20, 20).exp())
    return out * (k[2] + (1 - k[2]) * ((rho - k[0]) / k[1]).clamp(0, 1))[:, None]


def _low(c, phi, r=None):
    """lf_v11's map; blocks may have different widths when 'rf' is a feature (then m is one flat vector)"""
    if c.get("m") is None or c["m"].dim() == 2:
        return _low11(c, phi, r)
    A, U = (c["V"], c["U"]) if r is None else (c["V"][:, :r], c["U"][:, :r])
    out, i = 0.0, 0
    for f in phi:
        n = f.shape[-1]
        out, i = out + (f - c["m"][i:i + n]) @ A[i:i + n], i + n
    return out @ U.T + c["mu"]


R11.low = low12
R11.coef = coef                                                    # the only hook into lf_v11: where a key is looked up


def strip(s, names):
    head, *mask = s.split("/")
    k, *kv = head.split(":")
    if k not in ("m", "hx"):
        return s, {}
    ex = dict(t.split("=") for t in kv if t.split("=")[0] in names)
    return "/".join([":".join([k] + [t for t in kv if t.split("=")[0] not in names])] + mask), ex


def gate(s, k):
    """'<r0>+<w>[+<f>]', one per distance separated by '_' (last one repeated); '1' = no gate"""
    t = s.split("_")
    t = t[min(k, len(t)) - 1]
    return (-9.0, 1.0, 0.0) if t == "1" else tuple(map(float, (t + "+0").split("+")[:3]))


class Arm12(Arm11):
    def __init__(self, s, D, model):
        name, _, body = s.partition("=")
        body, _, hist = body.partition("@")
        p = (body.split("|") + [""] * 5)[:5]
        q = list(p)
        first, amp, later = p[2].partition("&")
        (f1, y1), (f2, y2) = strip(first, PX12), strip(later, PX12)
        q[2] = f1 + amp + f2
        q[1], self.yh = strip(p[1], HX12)
        super().__init__(f"{name}=" + "|".join(q) + (f"@{hist}" if hist else ""), D, model)
        self.raw, self.fields, self.y9 = s, p, (y1, y2 if amp else y1)
        self.T = self.cH.get("T") if self.cH else None
        if self.T:
            fs = {f for w in self.T.values() for f in w["feats"]}
            self.layers |= {int(f[1:]) for f in fs if R11.lf(f)}
            self.need_rec |= bool(self.layers)
            self.need_mem |= any(f[:2] == "pm" for f in fs)
        self.need_mem |= any("rf" in w["feats"] for c in self.cP if c for w in c["P"].values())
        for n, y in enumerate(self.y9):
            if "sg" in y and self.cP[n]:
                C = self.cP[n]
                pm = f"pm{D}"
                self.cP = list(self.cP)
                self.cP[n] = dict(C, P={k: dict(w, sg=(gate(y["sg"], int(k.split(".")[1])), C["SG"][k], w["feats"].index("v"), w["feats"].index("b"), w["feats"].index(pm))) for k, w in C["P"].items()})
        self.lanes_c = {int(t) for t in self.yh["cl"].split("+")} if "cl" in self.yh else None
        if any("ow" in y for y in self.y9):
            self.exact_hs, self.online = True, False
        if self.lanes_c is not None or "cw" in self.yh:
            z = next(iter(self.cH["H"].values()))["U"][:, :1] * 0      # a switched-off lane keeps its other terms (lf_v11 skips a lane without an entry)
            on = lambda k: (self.lanes_c is None or int(k.split(".")[1]) in self.lanes_c) and ("cw" not in self.yh or k.split(".")[0] == str(min(self.win)))  # noqa: E731
            self.cH = dict(self.cH, H={k: v if on(k) else dict(feats=["d"], U=z, V=z) for k, v in self.cH["H"].items()})
        assert "mq" not in self.yh or self.T, "mq needs a trajectory prior in the coefficient file"


def arm_id12(arm, impl, dtype):
    return hashlib.sha256((arm_id11(arm, impl, dtype) + json.dumps(arm.fields)).encode() + open(__file__, "rb").read()).hexdigest()[:12]


class Rig12(Rig11):
    def __init__(self, E, arm, ret=None, mem=None):
        super().__init__(E, arm, ret, mem)
        self.w1 = min(arm.win, default=None)
        self.ext = "on" in arm.yh
        if self.ext:                                               # one more distance: the last output of the window, nobody's input
            o, m = arm.p9[0], self.mems[self.w1][0]
            assert len(self.mems[self.w1]) == 1 and not o("ks") and not o("cp")
            self.mems[self.w1] = [Mem(E.B, m.M, m.K + 1, E.H, m.F.shape[-1] if m.F is not None else 0, E.dev)]

    # ---------------------------------------------------------------- P
    def newp(self, si, first, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, consumed):
        p = super().newp(si, first, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, consumed)
        y = self.arm.y9[0 if first else 1]
        if not y or not consumed or v is None:
            return p
        st = {**com, **tail}
        bb, k = st[avail], i - avail - 1
        if y.get("ga") and si in self.cals and si in self._J:
            J = self._J[si][0][k]
            c = self.cals[si][k]
            s = (1 + cos(c, J)[:, None]) / 2
            p = p + torch.where((J.norm(dim=-1, keepdim=True) > 0), (s - 1) * c, 0.0)
        if "ow" in y and not torch.equal(p, bb):
            t, q = teacher[i] - bb, p - bb
            nt, nq = t.norm(dim=-1, keepdim=True), q.norm(dim=-1, keepdim=True)
            if y["ow"] == "c":
                m = self.mems[si][0]
                ix, kp = m.sel
                X = take(m.W, ix)[:, :, k] * kp[..., None]
                nx = X.norm(dim=-1, keepdim=True).clamp_min(EPS)
                c0 = self.cals[si][k] if si in self.cals else 0.0
                co = solve_spd((X / nx) @ (X / nx).transpose(1, 2) + 1e-3 * torch.eye(X.shape[1], device=X.device)[None], ((X / nx) @ (t - c0)[..., None])[..., 0])
                p = bb + c0 + (co[..., None] * X / nx).sum(1)
            else:
                p = bb + {"d": t * nq / nt.clamp_min(EPS), "m": q * nt / nq.clamp_min(EPS), "b": t}[y["ow"]]
        return p

    # ---------------------------------------------------------------- trajectory prior of the corrector (after the call, but from pre-call information only)
    def prior(self, si, e):
        """-> b, mu + D a- for every k of window si"""
        if si not in self._q:
            t = self.arm.T[str(si)]
            ph = [self.phi(f, si, self._st, self._av, e) for f in t["feats"]]
            a = 0.0
            for n, f in enumerate(ph):
                H = f.shape[-1]
                a = a + (f - t["m"][n]) @ t["V"][n * H:(n + 1) * H]
            self._q[si] = (self._st[self._av], t["mu"][:, None] + torch.einsum("khr,br->kbh", t["D"], a))
        return self._q[si]

    def phi(self, f, si, st, av, e):
        if f in ("nu", "n3"):
            X, Y, a = self._xy
            b, d = self.prior(si, e)
            n = 0 if f == "nu" else 1
            return Y[av - a + n] - b - d[n]
        if f == "rf":
            return rf(st[av] - st[av - 1], st[av], self.mem[self.D])
        if f == "o2":
            return self._xy[1][1] - self._xy[0][2]
        return super().phi(f, si, st, av, e)

    # ---------------------------------------------------------------- H
    def A0(self, op, i, x, y, d, e, pos, kmax):
        if "ad" in self.arm.yh and i != int(self.arm.yh["ad"]):
            return torch.zeros_like(d)
        return super().A0(op, i, x, y, d, e, pos, kmax)

    def corr10(self, X, Y, a, W, S, si, e, pos, kmax):
        h = self.arm.yh
        self._xy = (X, Y, a)
        Z = super().corr10(X, Y, a, W, S, si, e, pos, kmax)
        if not h or not any(k in h for k in ("fr", "mq", "on")) or si not in self.arm.win:
            return Z
        Z, av = list(Z), self._av
        new = lambda j: a + j + 1 - av                             # distance of output j + 1 from the anchor  # noqa: E731
        has = self.arm.T is not None and str(si) in self.arm.T
        if "fr" in h and has:
            t = self.arm.T[str(si)]
            nu = self.phi("nu", si, self._st, av, e)
            r = (nu @ t["G"].T) @ t["D"][0].T
            f = (1 - (nu - r).pow(2).sum(-1, keepdim=True) / nu.pow(2).sum(-1, keepdim=True).clamp_min(EPS)).clamp(0, 1)
            for j in range(1, W):
                w = self.arm.cH["H"].get(f"{si}.{j}")
                if w is not None and w["feats"] == ["nu"] and self.arm.h10.on(a + j, si):
                    Z[j + 1] = Z[j + 1] - (1 - f) * float(self.arm.xh.get("cg", 1)) * low(w, [self.phi(q, si, self._st, av, e) for q in w["feats"]])
        if "mq" in h and has:
            b, d = self.prior(si, e)
            for j in range(1, W):
                k = new(j)
                if k < 2 or not self.arm.h10.on(a + j, si):
                    continue
                q = b + d[k - 1]
                if h.get("mw", "p") == "p":
                    q = q + (self.phi("nu", si, self._st, av, e) @ self.arm.T[str(si)]["G"].T) @ self.arm.T[str(si)]["D"][k - 1].T
                Z[j + 1] = Z[j + 1] + float(h["mq"]) * (q - Y[j])
        if "on" in h and si == self.w1:
            m = self.mems[si][0]
            ix, kp = m.sel
            w = take(m.W, ix) * kp[..., None, None]                 # [B,n,K',H]
            c0, J = self.cal1(si, m.K), torch.where(self._J[si][1][..., None], self._J[si][0], 0.0)
            q = self._st[av][None] + c0 + J
            nu = Y[av - a] - q[0]

            def sol(L, o):
                n = L.norm(dim=-1).clamp_min(EPS)
                U = L / n[..., None]
                x = solve_spd(U @ U.transpose(1, 2) + float(h.get("ol", .01)) * torch.eye(U.shape[1], device=U.device)[None], (U @ o[..., None])[..., 0])
                return torch.where(kp, x / n, 0.0)
            x = sol(w[:, :, 0], nu)
            for j in range(1, W):
                k = new(j)
                if k < 2 or not self.arm.h10.on(a + j, si):
                    continue
                wk = w[:, :, k - 1]
                if h.get("op"):
                    n = kp.sum(1, keepdim=True).clamp_min(1)        # valid slots come first (topk order): cyclic shift among them
                    r = torch.where(kp, (torch.arange(kp.shape[1], device=kp.device)[None] + 1) % n, torch.arange(kp.shape[1], device=kp.device)[None])
                    wk = take(wk, r)
                xk = sol(wk, Y[j] - q[k - 1]) if h.get("oi") else x
                g = clipto((xk[..., None] * wk).sum(1), float(h.get("oc", 1)) * nu.norm(dim=-1))
                ok = kp.any(1) & torch.isfinite(g).all(-1)
                self.used[("O", si, a + j)] = ok
                Z[j + 1] = Z[j + 1] + float(h["on"]) * torch.where(ok[:, None], g, 0.0)
        return torch.stack(Z)

    def cal1(self, si, K):
        """calibrated steps for K distances; the extra last one repeats the deepest fitted step (the same rule when it is stored)"""
        c = self.cals.get(si)
        if c is None:
            return torch.zeros(K, self.Bd, self.H, device=self._st[self._av].device)
        return torch.cat([c, c[-1:].expand(K - c.shape[0], -1, -1)])[:K]

    # ---------------------------------------------------------------- one token
    def run10(self, h0, e, pos, kmax):
        self._q, self._xy = {}, None
        return super().run10(h0, e, pos, kmax)

    def remember(self, allY, pin, com, e, pos, kmax):
        if not self.ext:
            return super().remember(allY, pin, com, e, pos, kmax)
        si = self.w1
        q = self.mems.pop(si)
        super().remember(allY, pin, com, e, pos, kmax)
        self.mems = {si: q, **self.mems}
        op, (key, f, bb, av), (a, Y) = self.arm.p9[0], self.obs[si], allY[si]
        assert op("t", "tr") == "tr"
        K = q[0].K
        q[0].push(key[0], torch.stack([Y[av + k - a] for k in range(K)]) - bb - self.cal1(si, K), f)
