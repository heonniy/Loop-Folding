"""lf_v11 executor (docs/LF_V11_PREDICT_CORRECT.md). Extends lf_v10_rig without changing it: every lf_v8 .. lf_v10 string keeps its meaning (tests: bitwise parity).

P  m:...[:cal=<key>:cg=<g>:cr=<r>:off=1:gs=<g1>+<g2>..:eb=1:fx=<g>]     prediction of EVERY new input of a window, one displacement per distance k
     cal   calibrated part  c_k = cg_k (cg=<g1>+<g2>.., last repeated) * (mu_k + U_k V_k' phi), phi = observable states only (see FEATURES); coefficients from a ridge fit on other documents
     off=1 no request memory; otherwise the memory stores (observed target - c_k) and its prediction is ADDED to c_k (profile prior + centred online residual)
     gs    gain per distance (last value repeated). fx=<g>: explicit damped extrapolation b + sum g^q v from the FIRST window on (lf_v8's ex copies b there)
     sv=1  control: the observed targets are permuted among the VALID slots of the same request (lf_v10's sh can read empty slots or keep the pairing)
     cp    |calibrated step| <= cp_k * |v| (cp=<c1>+<c2>.., last repeated);  tp: |whole step| <= tp_k * |v|   (v = last available step, observable)
     nr=1  the predicted state is put on the sphere of b (radial, the metric of the model's output norm)
     lf   [with f=] every search signal of lf_v10 plus r<l>: residual stream after layer l of the first call; pv: the previous token's h3 - h1 (Ouro) / final - first
H  hx:...[:cal=<key>:cg=<g>:cr=<r>:cc=<c>:nr=1]     calibrated correction per lane j >= 1, added to hx's own terms. The spec lives in the coefficient file:
     lane -> (base y | p, features, mean, U, V). Features: d = z - x (chained), dr = raw y[j-1] - x[j], e1 = y[0] - x[1], en = first error of a NEW input,
     u = y[j] - x[j], phi of P, one (intercept). A lane whose features are all differences has A(0) = 0 exactly.
     cc    |correction| <= cc * |reference|, reference = d (or e1 when d is absent)
K  lf_v10, plus kx:...:dz=1 : nothing new; dx=<k|h|kh|0> may now be combined with recorded internals (lane 0 of the first call only)
Coefficients: $LF_RAW/lf_v11/coef/<model>/<key>.pt (never committed; sha256 in every config).
"""
from __future__ import annotations

import hashlib
import json
import os

import torch

from . import corrop_v3 as V
from . import lf_v10_rig as R10
from .lf_v8_rig import EPS, unit
from .lf_v10_rig import ALLOW, Arm10, Eng10, Mem, Op10, Rig10, arm_id10, clipto  # noqa: F401

COEF = os.path.join(os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")), "lf_v11/coef")
PX, HX = ("cal", "cg", "cr", "off", "gs", "fx", "nr", "sv", "cp", "tp"), ("cal", "cg", "cr", "cc", "nr", "sv")
_C = {}


def coef(model, key):
    """-> (dict, sha256); cached on the GPU"""
    if (model, key) not in _C:
        f = f"{COEF}/{model}/{key}.pt"
        b = open(f, "rb").read()
        d = torch.load(f, map_location="cpu", weights_only=True)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        mv = lambda x: {k: mv(v) for k, v in x.items()} if isinstance(x, dict) else (x.to(dev) if torch.is_tensor(x) else x)  # noqa: E731
        _C[(model, key)] = (mv(d), hashlib.sha256(b).hexdigest())
    return _C[(model, key)]


def split_op(s, names):
    """remove the lf_v11 keys from an operator string -> (lf_v10 string, {key: value})"""
    if s.split(":")[0].split("/")[0] not in ("m", "hx"):
        return s, {}
    head, *mask = s.split("/")
    k, *kv = head.split(":")
    ex = dict(t.split("=") for t in kv if t.split("=")[0] in names)
    return "/".join([":".join([k] + [t for t in kv if t.split("=")[0] not in names])] + mask), ex


def lf(f):
    return f is not None and (f[0] == "r" and f[1:].isdigit())


class Arm11(Arm10):
    def __init__(self, s, D, model):
        name, _, body = s.partition("=")
        body, _, hist = body.partition("@")
        p = (body.split("|") + [""] * 5)[:5]
        mods = [m for m in p[4].split(",") if m]
        dx = [m for m in mods if m.startswith("dx=")]
        self.model, q = model, list(p)
        first, amp, later = p[2].partition("&")
        (f1, x1), (f2, x2) = split_op(first, PX), split_op(later, PX)
        q[2] = f1 + amp + f2
        q[1], xh = split_op(p[1], HX)
        swapf = []                                                # new search signals: checked here, lf_v10 sees a known one
        for t in (f1, f2):
            sig = [u[2:] for u in t.split("/")[0].split(":") if u.startswith("f=")]
            swapf.append(sig[0] if sig and (lf(sig[0]) or sig[0] == "pv") else None)
        q[2] = "&".join((t.replace(f"f={w}", "f=h1") if w else t) for t, w in zip((f1, f2), swapf)) if amp else (f1.replace(f"f={swapf[0]}", "f=h1") if swapf[0] else f1)
        hold = bool(dx) and ("at" in str(q) or "ml" in str(q))
        assert not hold, "first-call sums and the delayed lane: use r<l>"
        super().__init__(f"{name}=" + "|".join(q) + (f"@{hist}" if hist else ""), D)
        self.raw, self.fields = s, p
        self.x9 = (x1, x2 if amp else x1)
        self.f9 = (swapf[0], swapf[1] if amp else swapf[0])
        self.xh = xh
        self.v10 = not (x1 or x2 or xh or any(self.f9))
        self.cP = tuple(coef(model, x["cal"])[0] if "cal" in x else None for x in self.x9)
        self.cH = coef(model, xh["cal"])[0] if "cal" in xh else None
        self.csha = sorted({coef(model, x["cal"])[1] for x in (*self.x9, xh) if "cal" in x})
        fs = {f for c in self.cP if c for w in c["P"].values() for f in w["feats"]} | ({f for w in self.cH["H"].values() for f in w["feats"]} if self.cH else set()) | {f for f in self.f9 if f}
        self.layers = {int(f[1:]) for f in fs if lf(f)}
        if self.layers:
            self.need_rec = True                                  # lf_v10 forbids need_rec with dx because its users read lane j of a call; r<l> reads lane 0 only (checked)
        if any(f[:2] == "pm" for f in fs) or "pv" in fs:
            self.need_mem = True


def arm_id11(arm, impl, dtype):
    return hashlib.sha256((arm_id10(arm, impl, dtype) + json.dumps(arm.csha)).encode() + open(__file__, "rb").read()).hexdigest()[:12]


def low(c, phi, r=None):
    """mu + U V' (phi - m); phi list of [B,H] -> [B,H]. r <= stored rank (the factors are ordered by explained output energy)"""
    A, U = c["V"], c["U"]
    if r is not None and r < A.shape[1]:
        A, U = A[:, :r], U[:, :r]
    H, out = phi[0].shape[-1], 0.0
    for n, f in enumerate(phi):
        out = out + (f - c["m"][n] if c.get("m") is not None else f) @ A[n * H:(n + 1) * H]
    out = out @ U.T
    return out + c["mu"] if c.get("mu") is not None else out


class Rig11(Rig10):
    def __init__(self, E, arm, ret=None, mem=None):
        super().__init__(E, arm, ret, mem)
        self.cals = {}
        self.fdim = {si: arm.f9[0 if si == min(arm.win) else 1] for si in self.mems}

    # ---------------------------------------------------------------- observable features before the parallel call
    def phi(self, f, si, st, av, e):
        if f == "v":
            return st[av] - st[av - 1]
        if f == "v2":
            return (st[av - 1] - st[av - 2]) if av >= 2 else torch.zeros_like(st[av])
        if f == "b":
            return st[av]
        if f == "x0":
            return self.x0
        if f == "ha":
            return st[self.arm.segs[si][0]]
        if f == "e":
            return e[:, 0].float()
        if f == "pv":
            return self.mem[3 if self.fam == "ouro" else self.D] - self.mem[1]
        if f[:2] == "pm":
            return self.mem[int(f[2:])]
        assert lf(f), f
        return self.rec0.r[int(f[1:])][:self.Bd, 0].float()

    def feat(self, k, b, st, av, e):
        f = self.arm.f9[0 if self._si == min(self.arm.win) else 1]
        return self.phi(f, self._si, st, av, e) if f else super().feat(k, b, st, av, e)

    # ---------------------------------------------------------------- P
    def newp(self, si, first, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, consumed):
        self._si, n = si, 0 if first else 1
        x, op = self.arm.x9[n], self.arm.p9[n]
        if consumed:
            self.anc[i] = tail[avail] if avail in tail else com[avail]
            self._st, self._av = {**com, **tail}, avail
        if not x or v is None or not consumed:
            return super().newp(si, first, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, consumed)
        st = {**com, **tail}
        k, K = i - avail - 1, self.arm.win[si][1]
        if si not in self.cals:
            bb, c = st[avail], torch.zeros(K, *b.shape, device=b.device)
            if "cal" in x:
                gg, r = [float(t) for t in x.get("cg", "1").split("+")], int(x["cr"]) if "cr" in x else None      # one gain per distance, the last one repeated
                C, ph = self.arm.cP[n]["P"], {}
                rows = []
                for q in range(K):
                    w = C[self.pkey(C, si, q + 1)]
                    for f in w["feats"]:
                        if f not in ph:
                            ph[f] = self.phi(f, si, st, avail, e)
                    rows.append(gg[min(q, len(gg) - 1)] * low(w, [ph[f] for f in w["feats"]], r))
                c = torch.stack(rows)
                if "cp" in x:                                      # online confidence proxy: a long predicted step is shortened to cp * |v|
                    cp = [float(t) for t in x["cp"].split("+")]
                    nv = (bb - st[avail - 1]).norm(dim=-1)
                    c = clipto(c, torch.stack([cp[min(q, len(cp) - 1)] * nv for q in range(K)]))      # no host tensor: capturable as a CUDA graph
            if "fx" in x:
                g, vv = float(x["fx"]), bb - st[avail - 1]
                c = c + torch.stack([sum(g ** t for t in range(1, q + 2)) * vv for q in range(K)])
            self.cals[si] = c
        c = self.cals[si]
        if not op.on(i, si):
            return st[avail]
        p = st[avail] + c[k]
        if x.get("off") != "1":
            keep = None
            if x.get("sv") and si not in self._J:
                m = self.mems[si][0]
                ix, self.changed[si] = perm_valid(m.ok)
                keep, m.W = m.W, m.W.gather(1, ix[..., None, None].expand_as(m.W))
            q = super().newp(si, first, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, consumed) - st[avail]
            if keep is not None:
                m.W = keep
            if "gs" in x:
                gs = [float(t) for t in x["gs"].split("+")]
                q = q * gs[min(k, len(gs) - 1)]
            if "tp" in x:                                          # the same bound for the whole displacement (calibrated + online)
                tp = [float(t) for t in x["tp"].split("+")]
                p = st[avail] + clipto(p + q - st[avail], tp[min(k, len(tp) - 1)] * (st[avail] - st[avail - 1]).norm(dim=-1))
            else:
                p = p + q
        return V.retract(p, st[avail]) if x.get("nr") and V.NORM["on"] else p

    def pkey(self, C, si, k):
        w = "f" if si == min(self.arm.win) else "l"
        return next(t for t in (f"{si}.{k}", f"{w}.{k}") if t in C)

    # ---------------------------------------------------------------- H
    def corr10(self, X, Y, a, W, S, si, e, pos, kmax):
        xh = self.arm.xh
        if not xh:
            return super().corr10(X, Y, a, W, S, si, e, pos, kmax)
        op = self.arm.h10
        if self.arm.cH is None:                                    # sv alone: lf_v10's pair corrector with permuted responses
            P, ix = self.pr["H"], None
            ix, self.changed["H"] = perm_valid(P.ok)
            keep, P.R = P.R, P.R.gather(2, ix[..., None].expand_as(P.R))
            Z = super().corr10(X, Y, a, W, S, si, e, pos, kmax)
            P.R = keep
            return Z
        C, Xn, A = self.arm.cH["H"], [X[0], Y[0]], op("A", "0")
        assert not op("pm") and not op("sw") and not op("cs") and A != "T", "not combined with calibrated terms"
        g, r = float(xh.get("cg", 1)), int(xh["cr"]) if "cr" in xh else None
        w0 = "c" if si not in self.arm.win else "f" if si == min(self.arm.win) else "l"      # c: every input of the window is carried
        av = self.arm.win[si][0] if si in self.arm.win else None
        for j in range(1, W):
            i, x, y, d = a + j, X[j], Y[j], Xn[j] - X[j]
            c = next((C[t] for t in (f"{si}.{j}", f"{w0}.{j}") if t in C), None)
            if c is None or not op.on(i, si, j + 1 <= S):
                Xn.append(y)
                continue

            def ft(f):
                if f == "d":
                    return d
                if f == "dr":
                    return Y[j - 1] - x
                if f == "e1":
                    return Y[0] - X[1]
                if f == "en":
                    return Y[av - a] - X[av + 1 - a] if av is not None else torch.zeros_like(d)
                if f == "u":
                    return y - x
                if f == "u1":
                    return Y[1] - X[1]
                return self.phi(f, si, self._st, self._av, e)
            U = g * low(c, [ft(f) for f in c["feats"]], r)
            if "cc" in xh:
                ref = d if "d" in c["feats"] else Y[0] - X[1]
                U = clipto(U, float(xh["cc"]) * ref.norm(dim=-1))
            b = X[j + 1] if c.get("base") == "p" else y
            if A != "0":
                U = U + self.A0(op, i, x, y, d, e, pos, kmax)
            if op("u"):
                U = U + self.uterm(op, i, j, X, Y, x, y, d, pos, si)
            if op("rs"):
                assert not xh.get("sv")
                U = U + self.pair_h(op, op("rs"), i, si, x, y, d, e, pos, kmax)
            z = b + U
            Xn.append(V.retract(z, y) if xh.get("nr") and V.NORM["on"] else z)
        return torch.stack(Xn)

    def uterm(self, op, i, j, X, Y, x, y, d, pos, si):
        """hx's u= term (lf_v10_rig.corr10), reusable next to a calibrated correction: gm |d| unit(u orthogonal to d and y - x)"""
        w, n1 = self.direction(op("u"), i, j, X, Y, d, pos), unit(y - x)
        n2, q = d - (d * n1).sum(-1, keepdim=True) * n1, w - (w * n1).sum(-1, keepdim=True) * n1
        q = q - (q * unit(n2)).sum(-1, keepdim=True) * unit(n2)
        w0 = w.norm(dim=-1, keepdim=True)
        good = (q.norm(dim=-1, keepdim=True) > 1e-3 * w0) & (w0 > 0) & (d.norm(dim=-1, keepdim=True) > 0)
        self.used[("H", si, i)] = good[:, 0]
        return torch.where(good, op.num("gm") * d.norm(dim=-1, keepdim=True) * unit(q), 0.0)

    # ---------------------------------------------------------------- one token
    def run10(self, h0, e, pos, kmax):
        self.cals, self.anc, self.changed, self._st, self._av = {}, {}, {}, None, None
        return super().run10(h0, e, pos, kmax)

    def remember(self, allY, pin, com, e, pos, kmax):
        if not any(self.arm.x9):
            return super().remember(allY, pin, com, e, pos, kmax)
        mems, self.mems = self.mems, {}
        super().remember(allY, pin, com, e, pos, kmax)
        self.mems = mems
        w1 = min(self.arm.win, default=None)
        for si, q in mems.items():
            n = 0 if si == w1 else 1
            if self.arm.x9[n].get("off") == "1":
                continue
            op, (key, f, bb, av), (a, Y), K = self.arm.p9[n], self.obs[si], allY[si], self.arm.win[si][1]
            t = op("t", "tr")
            assert t in ("o", "tr", "tc"), t
            c = self.cals.get(si, torch.zeros(K, *bb.shape, device=bb.device))
            W = torch.stack([(Y[av - a] if t == "o" else Y[av + k - a] if t == "tr" else com[av + k + 1]) - bb - (c[0] if t == "o" else c[k]) for k in range(K)])
            for m_, m in enumerate(q):
                m.push(key[m_], W[m_:m_ + 1] if op("sep") else W, f)


def perm_valid(ok):
    """A6: cyclic shift among the valid slots of each request. ok [..,M] -> slot index [..,M] (identity on empty slots), changed [..] (needs >= 2 valid slots)"""
    n = ok.sum(-1, keepdim=True)
    order = torch.argsort((~ok).int(), dim=-1, stable=True)       # valid slots first, in slot order
    rank = torch.argsort(order, dim=-1)
    ix = order.gather(-1, (rank + (n // 2).clamp_min(1)) % n.clamp_min(1))
    return torch.where(ok, ix, torch.arange(ok.shape[-1], device=ok.device).expand_as(ok)), n[..., 0] >= 2
