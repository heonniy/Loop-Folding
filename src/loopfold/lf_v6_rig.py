"""lf_v6 rollout rig: lf_v5_rig.Rig5 (every V4/V5 executor unchanged) + the V6 executors and diagnostics.

Huginn multi-start lanes ('sv:' arms, Rig5.run_sv semantics kept; new keys, all optional):
  comb=avg|aaL|aaR|aaC|aaH|best|orc   avg: equal weights; aaL: V5 affine residual minimisation (ridge 1e-8, unchanged);
          aaR: same with ridge lam * mean diag (Gram); aaC: aaR then weights clipped to [-clip, 1+clip] and renormalised;
          aaH: Anderson over the last TWO lane rounds (2M residual columns, outputs combined); best: the lane with the smallest
          last residual (per row); orc: DIAGNOSTIC oracle affine weights that best reproduce the same-map sequential final
          (needs the reference pass; never deployable)
  lam=, clip=                          ridge (relative) and clip for aaR / aaC / aaH
  life=j                               secondary lanes (index >= 1) evaluate only the last j of the R-1 lane rounds; they enter
                                       from their own start state (causal), lane 0 runs all rounds (live evals counted)
  starts: s0 pf pfb s0b pfx (V5) + pf2 (final state two tokens back) + mix (mw s0 + (1 - mw) pf, mw=0.5 default):
          a SINGLE lane from mix is a serial executor (no extra lanes) whose start already averages the two starts
  kvr=sec|secx                         last-bank K/V repair from the lanes' OWN actual K/V responses (no backbone call):
          the last lane round evaluated inputs Xp_m (scratch slot m holds their K/V); the final round evaluated x_c = evin[D-1]
          (slot D-1). Target input t = final (best available estimate of the fixed point). gamma = ridge LS of
          (t - x_c) ~ sum_m gamma_m (Xp_m - x_c); K/V += sg * sum_m gamma_m (KV_m - KV_c) (multisecant transfer of the actual
          per-layer response). secx: + the lxe projection (fitted lx profile) of the unexplained remainder r = t - x_c - U gamma.
  dump=1                               return lane inputs/outputs, combination, final (+ reference) for offline analysis

Ouro two-round affine response interpolation ('o2:' arms, P3 map, extra scratch slots read the last bank):
  R1  h1 = F_0(h0)                                         (+ F_3(h0) if 'h0' in pts)
  R2  h2 = F_1(h1) | F_3(x_i) for the R2 points x_i        one grouped round
  Under 0_1_3_3 depths 2 and 3 read the same bank, so F_2 == F_3 =: F and every lane output is an actual response of the
  ONE function needed for both remaining loops. h3 = F(h2) and h4 = F(h3) are estimated by affine interpolation of the
  actual responses: c = argmin ||sum c_i (x_i - t)|| (sum c = 1, ridge lam), F(t) ~ sum c_i F(x_i) + ao (t - sum c_i x_i)
     z3 = Fhat(h2),  final = Fhat(z3)   (optionally retracted onto the output sphere: ret=1)
  Bank 3 K/V (kvi=1): the same affine weights applied to the points' actual K/V (response transfer, all layers); kvi=0: the
  K/V of the point nearest to z3. Points: h0 h1 (actual states), e1 = h1 + (h1 - h0) (anchored extrapolation, retracted),
  p2 p3 (fitted V5 predictors, profile key 'key'), n2 n3 (learned predictor module, profile key 'net', training gate only).
  pts=h1, ao=0 is exactly the V5 2-round 'c' executor.

Diagnostics (suffixes, never deployable): '@hx' the committed/readout final is the same-map sequential reference;
'@kx=K|V|KV[:a-b]' the committed source-bank K (V, both) of layers a..b is replaced by the reference pass's exact conditional
values; '@km' measure per-layer relative K/V error of the committed values vs the reference (stats). The reference is the
same-map sequential D-loop trajectory of the same token under the SAME (own) history, computed in scratch before the method.
"""
from __future__ import annotations

import torch

from . import corrop_v3 as V
from .lf_v5_rig import Arm5, Rig5


class Arm6(Arm5):
    def __init__(self, s):
        raw = s
        self.kx = self.hx = self.km = None
        parts = s.split("@")
        keep = [parts[0]]
        for t in parts[1:]:
            if t.startswith("kx="):
                w, _, rng = t[3:].partition(":")
                a, _, b = rng.partition("-")
                self.kx = (w, int(a) if a else None, int(b) if b else None)
            elif t == "hx":
                self.hx = True
            elif t == "km":
                self.km = True
            else:
                keep.append(t)
        s = "@".join(keep)
        name, _, body = s.partition("=")
        self.o2 = None
        if body.startswith("o2:"):
            spec, _, rest = body.partition("|")
            self.o2 = dict(t.split("=") for t in spec[3:].split(",") if t)
            s = f"{name}=jac" + ("|" + rest if rest else "")
        super().__init__(s)
        self.raw = raw
        if self.sv is not None:
            spec = body.partition("|")[0]
            kv = dict(t.split("=") for t in spec[3:].split(",") if t)
            for k in ("lam", "clip", "sg", "mw"):
                if k in kv:
                    self.sv[k] = float(kv[k])
            for k in ("life", "dump"):
                if k in kv:
                    self.sv[k] = int(kv[k])
            if "kvr" in kv:
                self.sv["kvr"] = kv["kvr"]

    @property
    def need_ref(self):
        return bool(self.kx or self.hx or self.km or (self.sv is not None and self.sv.get("comb") == "orc")
                    or (self.d4 is not None and (self.d4["pred"][:2] in ("or", "on", "ot", "oc") or self.d4["pred"].endswith("d"))))


def affine_weights(Rm, lam):
    """Rm [M,B,H] residual columns -> affine weights c [M,B] minimising ||sum c_m r_m|| (sum c = 1, ridge lam * mean diag)"""
    M = Rm.shape[0]
    G = torch.einsum("ibh,jbh->bij", Rm.double(), Rm.double())
    G = G + max(lam, 1e-10) * G.diagonal(dim1=1, dim2=2).mean(-1).clamp_min(1e-30)[:, None, None] * torch.eye(M, dtype=G.dtype, device=G.device)
    z = torch.linalg.solve_ex(G, torch.ones(G.shape[0], M, 1, dtype=G.dtype, device=G.device))[0][..., 0]
    return (z / z.sum(-1, keepdim=True)).T.float()


class Rig6(Rig5):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.ref = None
        self.prev2 = None
        self._kvsec = None
        self.net = None  # learned predictor (training gate), set by the runner

    # ---------------------------------------------------------------- dispatch + reference pass
    def run_arm(self, h0, e, pos, kmax, ex="full"):
        arm = self.arms[0]
        E = self.E
        self.ref = None
        if getattr(arm, "need_ref", False):
            assert len(self.arms) == 1
            xs = [h0]
            for i in range(self.D):
                xs.append(self.group(i, xs[-1][None], e, pos, kmax, oracle=True)[0])
            src = E._srct
            self.ref = {"x": torch.stack(xs), "K": E.Ks[:, src].clone(), "V": E.Vs[:, src].clone()}
        pprev = self.prev
        if getattr(arm, "o2", None) is not None:
            res = self.run_o2(h0, e, pos, kmax)
        else:
            res = super().run_arm(h0, e, pos, kmax, ex)
        self.prev2 = pprev
        if getattr(arm, "hx", None):
            xc = res["xc"].clone()
            xc[-1] = self.ref["x"][-1]
            res = dict(res, final=self.ref["x"][-1], xc=xc)
            self.prev = xc
        return res

    # ---------------------------------------------------------------- Huginn multi-start lanes (V6 options)
    def _comb(self, cf, X, Xp, Yl, hist):
        """combination of the lane outputs X (= Yl) after the last lane round; hist = [(Xin, Yout)] of earlier rounds"""
        c_ = cf["comb"]
        M = X.shape[0]
        if c_ == "avg" or Yl is None:
            return X.mean(0), None
        Rm = Yl - Xp
        if c_ == "aaL":
            c = affine_weights(Rm, 1e-8)
        elif c_ in ("aaR", "aaC"):
            c = affine_weights(Rm, cf.get("lam", 1e-3))
            if c_ == "aaC":
                cl = cf.get("clip", 0.5)
                c = c.clamp(-cl, 1 + cl)
                c = c / c.sum(0, keepdim=True)
        elif c_ == "aaH":
            Xi, Yo = [Xp], [Yl]
            if hist:
                Xi.append(hist[-1][0])
                Yo.append(hist[-1][1])
            Xi, Yo = torch.cat(Xi), torch.cat(Yo)
            c = affine_weights(Yo - Xi, cf.get("lam", 1e-3))
            return torch.einsum("mb,mbh->bh", c, Yo), c
        elif c_ == "best":
            i = Rm.norm(dim=-1).argmin(0)  # [B]
            c = torch.nn.functional.one_hot(i, M).T.float()
        elif c_ == "orc":
            t = self.ref["x"][-1]
            c = affine_weights(X - t[None], 1e-8)
        else:
            raise ValueError(c_)
        return torch.einsum("mb,mbh->bh", c, X), c

    def run_sv(self, h0, e, pos, kmax):
        cf = self.arms[0].sv
        new = any(k in cf for k in ("life", "kvr", "dump")) or cf["comb"] not in ("avg", "aaL", "last") or \
            any(s_ in ("pf2", "mix") for s_ in (cf["lanes"].split("+") if cf["lanes"] else [cf["st"]]))
        if not new:
            self._kvsec = None
            return super().run_sv(h0, e, pos, kmax)
        assert not cf.get("every") and not cf.get("term"), "V6 lane options run with late combination only"
        D, R = self.D, cf["R"]
        pf = self.prev[D] if self.prev is not None else h0
        pf2 = self.prev2[D] if self.prev2 is not None else pf
        starts = cf["lanes"].split("+") if cf["lanes"] else [cf["st"]]
        mw = cf.get("mw", 0.5)
        st = {"s0": h0, "pf": pf, "pf2": pf2, "mix": mw * h0 + (1 - mw) * pf,
              "pfb": self.prev[D - 1] if self.prev is not None else h0,
              "s0b": self.E.s0[torch.arange(self.E.B, device=h0.device), (pos - 1).clamp_min(0)].float() if self.E.fam == "huginn" else h0}
        if "pfx" in starts:
            st["pfx"] = torch.roll(pf, 1, 0) if pf.shape[0] > 1 else h0
        X = torch.stack([st[s_] for s_ in starts])
        M = X.shape[0]
        nl = R - 1
        life = min(cf.get("life", nl), nl)
        live = 0
        hist = []
        Xp = Yl = None
        for k in range(nl):
            act = M if k >= nl - life else 1  # secondary lanes enter for the last 'life' rounds
            Y = self.group_lanes(list(range(act)), X[:act], e, pos, kmax)
            live += act
            if act < M:
                Y = torch.cat([Y, X[act:]])  # inactive lanes keep their start state (no evaluation)
            if Xp is not None:
                hist.append((Xp, Yl))
            Xp, Yl = X, Y
            X = Y
        if M == 1:
            x, c = X[0], None
        else:
            x, c = self._comb(cf, X, Xp, Yl, hist)
        final = self.group_lanes([D - 1], x[None], e, pos, kmax)[0]
        live += 1
        self.evin[D - 1] = x
        self._kvsec = (Xp, x, final) if cf.get("kvr") and M > 1 else None
        xcs = torch.stack([h0] + [x] * (D - 1) + [final])
        self.prev = xcs
        res = {"final": final, "xc": xcs, "live": live}
        if cf.get("dump"):
            parts = [Xp, Yl, x[None], final[None]]
            if self.ref is not None:
                parts += [self.ref["x"][-1][None], self.ref["x"][-2][None]]
            res["dump"] = torch.cat(parts)
        if c is not None and not torch.cuda.is_current_stream_capturing():
            self._stat("w_min", float(c.min(0).values.mean()))
            self._stat("w_max", float(c.max(0).values.mean()))
            self._stat("w_n", 1.0)
        return res

    # ---------------------------------------------------------------- D4 two-round: V6 predictors (diagnostic + learned)
    def _d4_preds(self, cf, h0, h1):
        """(p2, p3) for the R2 lanes. 'or<r>': DIAGNOSTIC displacement-size sweep along the deployed direction,
        p_k = x_k + r (h1 - x_k) with x_k the same-history sequential state (r = 1: the 'c' executor, r = 0: exact input);
        'on<r>': same norm ||r (h1 - x_k)||, isotropic random direction (direction selectivity in the actual metric);
        'ot<r>': same norm along the local trajectory tangent x_k - x_{k-1};
        'oc<s>': the 'c' input h1 plus an isotropic random displacement of norm s ||h1 - x_k|| (cost of off-line error);
        'nn': learned predictor module (training gate)."""
        p = cf["pred"]
        if p[:2] in ("or", "on", "ot", "oc"):
            r = float(p[2:])
            out = []
            for k in (2, 3):
                x = self.ref["x"][k]
                d = h1 - x
                if p[:2] in ("on", "oc"):
                    z = torch.randn(d.shape, device=d.device, generator=self._gen())
                    z = z / z.norm(dim=-1, keepdim=True) * d.norm(dim=-1, keepdim=True)
                    out.append(x + r * z if p[:2] == "on" else h1 + r * z)
                    continue
                if p[:2] == "ot":
                    t = x - self.ref["x"][k - 1]
                    d = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-30) * d.norm(dim=-1, keepdim=True)
                out.append(x + r * d)
            return out[0], out[1]
        return None

    def _gen(self):
        if not hasattr(self, "_g"):
            self._g = torch.Generator(device="cuda").manual_seed(1234)
        return self._g

    def run_d4(self, h0, e, pos, kmax, collect=False):
        cf = self.arms[0].d4
        pr = cf["pred"]
        if pr[:2] not in ("or", "on", "ot", "oc") and pr not in ("cd", "nn", "nnd", "cp"):
            return super().run_d4(h0, e, pos, kmax, collect=collect)
        probes = pr in ("cd", "nn", "nnd", "cp")  # R1 probes F_1(h0), F_3(h0) in the same grouped call (slots 1, 3 are
        # rewritten by R2, so the committed banks are unchanged)
        q = self.prev if self.prev is not None else h0[None].expand(5, -1, -1)
        if probes:
            Y1 = self.group_lanes([0, 1, 3], h0[None].repeat(3, 1, 1), e, pos, kmax)
            h1, a10, a30 = Y1[0], Y1[1], Y1[2]
        else:
            h1 = self.group_lanes([0], h0[None], e, pos, kmax)[0]
        self.evin[0] = h0
        if pr in ("nn", "nnd"):
            p2, p3 = self.net(h0, h1, a10, a30, q[1], q[2], q[3], q[4])
        elif pr in ("cd", "cp"):
            p2 = p3 = h1
        else:
            p2, p3 = self._d4_preds(cf, h0, h1)
        Y2 = self.group_lanes([1, 2, 3], torch.stack([h1, p2, p3]), e, pos, kmax)
        h2, y3, y4 = Y2[0], Y2[1], Y2[2]
        self.evin[1], self.evin[2], self.evin[3] = h1, p2, p3
        xcs = torch.stack([h0, h1, h2, y3, y4])
        res = {"final": y4, "xc": xcs, "live": 6 if probes else 4}
        if pr.endswith("d") and pr != "nn":  # training / analysis dump (teacher = same-history sequential reference)
            res["dump"] = torch.cat([torch.stack([h0, h1, a10, a30, h2, y3, y4, p2, p3]), q[1:5], self.ref["x"]])
        self.prev = xcs
        return res

    # ---------------------------------------------------------------- Ouro two-round affine response interpolation
    def _point(self, nm, h0, h1):
        if nm == "h0":
            return h0
        if nm == "h1":
            return h1
        if nm == "e1":
            return V.retract(2 * h1 - h0, h1)
        if nm in ("p2", "p3"):
            P = self.prof["d4"][self.arms[0].o2["key"]]["pred"]
            return self._pred(P, int(nm[1]), h0, h1)
        if nm in ("n2", "n3"):
            return self.net(h0, h1)[int(nm[1]) - 2]
        raise ValueError(nm)

    def run_o2(self, h0, e, pos, kmax):
        cf = self.arms[0].o2
        E, D = self.E, self.D
        assert D == 4 and E.D > 4, "o2 arms need extra scratch slots (--xslots)"
        assert E.bidx[2] == E.bidx[3] and all(b == E.bidx[3] for b in E.bidx[4:]), "o2 needs F_2 == F_3 (map 0_1_3_3) and extra slots on bank 3"
        pts = cf.get("pts", "h1").split("+")
        lam, ao = float(cf.get("lam", 1e-3)), float(cf.get("ao", 0.0))
        slot = {nm: 4 + i for i, nm in enumerate(pts)}
        assert 4 + len(pts) <= E.D, f"need {len(pts)} extra slots"
        r1 = [0] + ([slot["h0"]] if "h0" in pts else [])
        Y1 = self.group_lanes(r1, h0[None].repeat(len(r1), 1, 1), e, pos, kmax)
        h1 = Y1[0]
        xs, ys = {}, {}
        if "h0" in pts:
            xs["h0"], ys["h0"] = h0, Y1[1]
        r2 = [n for n in pts if n != "h0"]
        X2 = torch.stack([h1] + [self._point(n, h0, h1) for n in r2])
        Y2 = self.group_lanes([1] + [slot[n] for n in r2], X2, e, pos, kmax)
        h2 = Y2[0]
        for i, n in enumerate(r2):
            xs[n], ys[n] = X2[1 + i], Y2[1 + i]
        Xs = torch.stack([xs[n] for n in pts])
        Ys = torch.stack([ys[n] for n in pts])
        ret = cf.get("ret", "1") == "1"

        def fhat(t):
            c = affine_weights(Xs - t[None], lam) if len(pts) > 1 else torch.ones(1, t.shape[0], device=t.device)
            xin = torch.einsum("mb,mbh->bh", c, Xs)
            out = torch.einsum("mb,mbh->bh", c, Ys) + ao * (t - xin)
            if ret:
                out = V.retract(out, Ys[0])
            if not torch.cuda.is_current_stream_capturing():
                self._stat("o2_hull", float(((t - xin).norm(dim=-1) / (Xs - t[None]).norm(dim=-1).min(0).values.clamp_min(1e-30)).mean()))
                self._stat("o2_n", 0.5)
            return out, c

        z3, _ = fhat(h2)
        final, c4 = fhat(z3)
        src3 = E.src.index(3)
        if cf.get("kvi", "1") == "1":
            sl = [slot[n] for n in pts]
            E.Ks[:, 3] = torch.einsum("mb,lmbkd->lbkd", c4, E.Ks[:, sl].float()).to(E.Ks.dtype)
            E.Vs[:, 3] = torch.einsum("mb,lmbkd->lbkd", c4, E.Vs[:, sl].float()).to(E.Vs.dtype)
        else:
            i = (Xs - z3[None]).norm(dim=-1).argmin(0)  # [B]
            sl = torch.tensor([slot[n] for n in pts], device=h0.device)[i]
            ar = torch.arange(E.B, device=h0.device)
            E.Ks[:, 3] = E.Ks[:, sl, ar]
            E.Vs[:, 3] = E.Vs[:, sl, ar]
        assert src3 is not None
        self.evin[0], self.evin[1], self.evin[2], self.evin[3] = h0, h1, h2, z3
        xcs = torch.stack([h0, h1, h2, z3, final])
        self.prev = xcs
        res = {"final": final, "xc": xcs, "live": len(r1) + 1 + len(r2)}
        if cf.get("dump", "0") == "1":
            parts = [xcs, Xs, Ys]
            if self.ref is not None:
                parts.append(self.ref["x"])
            res["dump"] = torch.cat(parts)
        return res

    # ---------------------------------------------------------------- commit: secant K/V repair + diagnostic swaps
    def commit(self, res, e, posids, active=None):
        arm = self.arms[0]
        sv = getattr(arm, "sv", None) or {}
        kvr = sv.get("kvr") if self._kvsec is not None else None
        diag = getattr(arm, "kx", None) or getattr(arm, "km", None)
        if not kvr and not diag:
            return super().commit(res, e, posids, active=active)
        assert len(self.arms) == 1 and getattr(arm, "lv", None) is None
        E, D = self.E, self.D
        src = E._srct
        K = E.Ks[:, src].clone()
        Vv = E.Vs[:, src].clone()
        p = E.P - 1
        if kvr:
            Xp, xc, final = self._kvsec
            d = final - xc
            U = Xp - xc[None]  # [M,B,H]
            M = U.shape[0]
            G = torch.einsum("ibh,jbh->bij", U.double(), U.double())
            G = G + 1e-3 * G.diagonal(dim1=1, dim2=2).mean(-1).clamp_min(1e-30)[:, None, None] * torch.eye(M, dtype=G.dtype, device=G.device)
            rhs = torch.einsum("mbh,bh->bm", U.double(), d.double())[..., None]
            gam = torch.linalg.solve_ex(G, rhs)[0][..., 0].float() * sv.get("sg", 1.0)  # [B,M]
            Kl, Vl = E.Ks[:, :M].float(), E.Vs[:, :M].float()  # lanes' own K/V at Xp  [L,M,B,nkv,hd]
            Kc, Vc = E.Ks[:, D - 1].float(), E.Vs[:, D - 1].float()
            K[:, p] = (Kc + torch.einsum("bm,lmbkd->lbkd", gam, Kl - Kc[:, None])).to(K.dtype)
            Vv[:, p] = (Vc + torch.einsum("bm,lmbkd->lbkd", gam, Vl - Vc[:, None])).to(Vv.dtype)
            r = d - torch.einsum("bm,mbh->bh", gam, U)
            if kvr == "secx":
                assert self._lx is not None, "secx needs the lx profile (lxe:<key> in the arm)"
                P = self.project(torch.stack([xc + r, xc]), e)
                dP = (P[:, 0] - P[:, 1]) * self._lx[:, :, None, None]
                K[:, p] = (K[:, p].float() + self.rot_k(dP[0].unflatten(-1, (E.nkv, E.hd)), posids)).to(K.dtype)
                Vv[:, p] = (Vv[:, p].float() + dP[1].unflatten(-1, (E.nkv, E.hd))).to(Vv.dtype)
            if not torch.cuda.is_current_stream_capturing():
                self._stat("sec_expl", float((1 - r.norm(dim=-1) / d.norm(dim=-1).clamp_min(1e-30)).mean()))
                self._stat("sec_d", float((d.norm(dim=-1) / xc.norm(dim=-1)).mean()))
                self._stat("sec_n", 1.0)
        elif self._lx is not None and arm.lx:
            xf = res["xc"][D]
            xl = self.evin[D - 1] if (arm.lxe and self.evin[D - 1] is not None) else res["xc"][D - 1]
            P = self.project(torch.stack([xf, xl]), e)
            dP = (P[:, 0] - P[:, 1]) * self._lx[:, :, None, None]
            K[:, p] = (K[:, p].float() + self.rot_k(dP[0].unflatten(-1, (E.nkv, E.hd)), posids)).to(K.dtype)
            Vv[:, p] = (Vv[:, p].float() + dP[1].unflatten(-1, (E.nkv, E.hd))).to(Vv.dtype)
        if diag and self.ref is not None and not torch.cuda.is_current_stream_capturing():
            Kr, Vr = self.ref["K"].float(), self.ref["V"].float()
            for nm, A_, B_ in (("K", K, Kr), ("V", Vv, Vr)):
                err = ((A_.float() - B_).flatten(3).norm(dim=-1) / B_.flatten(3).norm(dim=-1).clamp_min(1e-30)).mean(-1)  # [L,P]
                for l_ in range(err.shape[0]):
                    for q_ in range(err.shape[1]):
                        self._stat(f"err{nm}_b{q_}_l{l_:02d}", float(err[l_, q_]))
            self._stat("err_n", 1.0)
        if getattr(arm, "kx", None):
            w, a, b = arm.kx
            ls = slice(a, None if b is None else b + 1)
            if "K" in w:
                K[ls] = self.ref["K"][ls].to(K.dtype)
            if "V" in w:
                Vv[ls] = self.ref["V"][ls].to(Vv.dtype)
        return E.commit(K=K, V=Vv, active=active)
