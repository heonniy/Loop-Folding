"""Dec16 with the same rule and far fewer kernels.  Dec16 stays the reference (scripts/lf_v16_fastgate.py compares every state, K, V and logit).
  P  the maps of all new depths share one feature vector: one product with the joined V, one batched product with the joined U (means and biases folded in as an extra column)
     retrieval: unit keys and displacements / |v| are stored, their Gram matrix is kept up to date with the similarities of the search itself, selection + solve is one kernel
  H  all observable scalars come from one Gram matrix of the lane's vectors; the vectors are laid out so that the map reads them without a copy
  K  the corrections of all final depths of a token are made in one batch after its output is fixed: no lane of the same token reads them, so the result is that of correcting at once"""
import torch
from . import corrop_v3 as V
from .kernels import lf_v16_kernels as KN
from .lf_v16_fold import EPS, Dec16

LG = [(0, 5), (1, 5), (2, 7), None, None, None, None, (6, 5), None, (7, 8), None, (3, 1), None]                                     # order of lf_v13_rig.scalars[:13]; vectors d u e1 la lm x y v b
CS = [None, None, None, (0, 1), (2, 0), (2, 1), (0, 6), None, (1, 8), None, (3, 1), None, (7, 2)]


def fit_for(arm):
    P, H = arm.P, arm.H
    return arm.method == "ours" and (bool(arm.pc) or not P and bool(arm.H or arm.K)) and not (set(P) - {"int", "hist", "M", "k", "lam", "nr", "beta", "gain", "carry"}) and P.get("carry", 1) and (not H or arm.hc is not None and not (set(H) - {"key", "gain", "chain", "nr"}) and all(
        m.get("feats", [])[:3] == ["d", "u", "e1"] and m["feats"][3:] in ([], ["la", "lm"]) for m in arm.hc.values()))


def fold(m, g=1.):
    """(V [FH, r + 1], o [r + 1], U [r + 1, H]):  x = phi V + o,  x U = g (U'V'(phi - m) + mu)"""
    V_, z = m["V"], torch.zeros_like(m["V"][:, :1])
    return torch.cat([V_, z], 1), torch.cat([-(m["m"].reshape(-1) @ V_), torch.ones(1, device=V_.device)]), g * torch.cat([m["U"], m["mu"][None]])


class Fast16(Dec16):
    def __init__(self, E, arm):
        assert fit_for(arm), "this arm runs on Dec16"
        super().__init__(E, arm)
        P, B, H, dev = arm.P, E.B, E.H, E.dev
        self.Kq, g = [], P.get("gain")
        self.ig = 1 / V._gain(torch.zeros(1, H, device=dev)).reshape(-1).float() ** 2 if V.NORM["on"] else torch.ones(H, device=dev)
        new, self.pw = self.newk(), {}
        for w, n in new.items():
            if n and arm.pc:
                h = self.hist and w in self.wh
                ms = [arm.pc[f"{w}.{k + 1}"] for k in range(n)]
                assert all(m["feats"] == ms[0]["feats"] for m in ms)
                gn = [float(g[min(k, len(g) - 1)]) if g else 1. for k in range(n)]
                F = [fold(m, q) for m, q in zip(ms, gn)]
                be = [(m.get("beta", 0.) if P.get("beta") is None else float(P["beta"])) for m in ms]
                if h:
                    F2 = [fold(dict(m["res"], m=m["m"]), -b * q) if m.get("res") is not None else fold(dict(V=m["V"] * 0, U=m["U"] * 0, mu=m["mu"] * 0, m=m["m"])) for m, b, q in zip(ms, be, gn)]
                    F = F + F2
                self.pw[w] = dict(f=ms[0]["feats"], V=torch.cat([f[0] for f in F], 1).contiguous(), o=torch.cat([f[1] for f in F]), n=n, h=h,
                                  U=torch.stack([torch.cat([F[k][2], F[n + k][2]]) if h else F[k][2] for k in range(n)]).contiguous(), be=torch.tensor([b * q for b, q in zip(be, gn)], device=dev)[None, :, None])
        if self.hist:
            assert len(self.wh) == 1
            self.w0, M = self.wh[0], self.M
            self.HV, self.HW = {self.w0: torch.zeros(B, M, H, device=dev)}, {self.w0: torch.zeros(B, M, new[self.w0] * H, device=dev)}
            self.GM = torch.zeros(B, M, M, device=dev)
        gh = float(arm.H.get("gain", 1.))
        self.hw = {k: dict(zip("VoU", fold(m, gh)), F=len(m["feats"]), m=m, b=(gh * m["b"]) if "b" in m else None) for k, m in (arm.hc or {}).items()}
        lp, cp = [q for q in LG if q], [q for q in CS if q]
        ix = lambda q: torch.tensor(q, device=dev)  # noqa: E731
        self.i1, self.i2, self.ic, self.ca, self.cb = ix([p for p, _ in lp]), ix([r for _, r in lp]), ix([p * 9 + r for p, r in cp]), ix([p for p, _ in cp]), ix([r for _, r in cp])
        self.od = ix([i for i, q in enumerate(LG) if q] + [i for i, q in enumerate(CS) if q])           # position of every computed scalar in the fitted order
        self.dg = ix([i * 10 for i in range(9)])
        for w in self.hw.values():
            if w["b"] is not None:
                w["bs"], w["sm"], w["is"] = w["b"][1:][self.od], w["m"]["sm"][self.od].contiguous().float(), (1 / w["m"]["ss"][self.od]).contiguous().float()
                w["bw"] = torch.cat([w["b"][:1], w["bs"]]).contiguous().float()
        self.kw = {}
        for nm, c in arm.kc.items():
            r = arm.K[nm]
            for d, m in c.items():
                V_, o, _ = fold(dict(V=m["V"], m=m["m"], U=m["V"][:1].T * 0, mu=m["V"][0, :1] * 0))
                U = torch.cat([torch.cat([m["UK"], m["bK"][:, None]], 1) * float(r[2]), torch.cat([m["UV"], m["bV"][:, None]], 1) * float(r[3])], 2)
                self.kw[(nm, d)] = dict(f=m["feats"], V=V_.contiguous(), o=o, U=U.contiguous())
        ty = [w.get("type") for w in E.W[E.n_pre:E.n_pre + E.L]]
        ks = sorted(E.cs, key=str)
        self.ro = (torch.stack([E.cs[t][0] for t in ks]).contiguous(), torch.stack([E.cs[t][1] for t in ks]).contiguous(), torch.tensor([ks.index(t) if len(ks) > 1 else 0 for t in ty], dtype=torch.int32, device=dev))
        self.pre_kv(torch.zeros(1, H, device=dev), None if E.fam == "ouro" else torch.zeros(1, H, device=dev, dtype=E.dtype))            # builds the projection table outside of any graph

    def keep(self, p, b):
        return p * ((b * b) @ self.ig / ((p * p) @ self.ig).clamp_min(1e-30)).sqrt()[..., None]

    def predict(self, w, st, av, n):
        if not self.pw:                                             # P off: the reference code copies the deepest known state
            return super().predict(w, st, av, n)
        q, b, B, H = self.pw[w], st[av], self.E.B, self.E.H
        x = torch.addmm(q["o"], torch.cat([self.feat(f, st, av) for f in q["f"]], -1), q["V"])
        if q["h"]:
            v = b - st[av - 1]
            nv = v.norm(dim=-1, keepdim=True)
            self.u = v / nv.clamp_min(EPS)
            self.nv = nv
            self.s = s = torch.bmm(self.HV[w], self.u[:, :, None])[..., 0]
            c = KN.pick(s, self.hok, self.GM, self.a.P.get("lam", .01), int(self.a.P.get("k", 4)))
            J = torch.bmm((c * nv)[:, None], self.HW[w]).view(B, n, H)
            be = q["be"].reshape(-1)
            x = x.view(B, 2, n, -1) * torch.stack([torch.ones_like(nv[:, 0]), self.hok.any(1).float()], 1)[:, :, None, None]
            x = x.permute(2, 0, 1, 3).reshape(n, B, -1)
            r, Jn = torch.bmm(x, q["U"]), J.transpose(0, 1)
            self.J = J
        else:
            r, Jn, be = torch.bmm(x.view(B, n, -1).transpose(0, 1), q["U"]), None, None
        return list(KN.pout(r.contiguous(), b.contiguous(), None if Jn is None else Jn.contiguous(), be, self.ig, bool(self.a.P.get("nr"))).unbind(0))

    def correct(self, w, k, xs, ys, zprev, st, av):
        m = self.hw.get(f"{w}.{k}")
        x, y = xs[k], ys[k]
        if m is None:
            return y
        B, H, j0 = self.E.B, self.E.H, self.a.starts[w]
        if m["b"] is not None:                                     # observables, gain and features in one kernel, then two products and the gain term
            la, lm = (t[k * B:(k + 1) * B] for t in self.acc)
            phi, c = KN.hobs(zprev, x, y, ys[0], xs[1], la, lm, st[j0 - 1], st[j0], m["sm"], m["is"], m["bw"], m["F"] == 5)
            self.bs = c[:, 0]
            z = torch.addmm(y, torch.addmm(m["o"], phi, m["V"]), m["U"])
            z = torch.baddbmm(z[:, None], c[:, None], phi.view(B, m["F"], H)[:, :2])[:, 0]
            return self.keep(z, y) if self.a.H.get("nr") else z
        if k == 1 or self.e1 is None:
            self.e1 = ys[0] - xs[1]
            self.v1 = st[j0] - st[j0 - 1] if m["b"] is not None else None
        d, u = zprev - x, y - x
        a = [t[k * B:(k + 1) * B] for t in self.acc] if m["F"] == 5 or m["b"] is not None else []
        S = torch.stack([d, u, self.e1] + a + ([x, y, self.v1, st[j0]] if m["b"] is not None else []), 1)
        z = y + torch.addmm(m["o"], S[:, :m["F"]].reshape(B, -1), m["V"]) @ m["U"]
        if m["b"] is not None:
            G = torch.bmm(S, S.transpose(1, 2)).view(B, 81)
            nr = G[:, self.dg].sqrt().clamp_min(EPS)
            s = torch.cat([(nr[:, self.i1] / nr[:, self.i2]).clamp(1e-4, 1e4).log(), G[:, self.ic] / (nr[:, self.ca] * nr[:, self.cb])], 1)
            self.bs = bs = m["b"][0] + ((s - m["sm"]) * m["is"]).clamp(-3, 3) @ m["bs"]
            z = z + torch.bmm(torch.stack([bs, -bs * G[:, 1] / G[:, 10].clamp_min(1e-12)], 1)[:, None], S[:, :2])[:, 0]
        return self.keep(z, y) if self.a.H.get("nr") else z

    def fix_kv(self, w, k, dep, xs, ys, z, st, av):
        nm, r = self.a.krule(dep)
        if r is not None:
            self.Kq.append((nm, r, w, k, dep, xs[k], ys[k], z[k], (xs, ys, st, av)))

    def flush(self):
        """K, V of every final depth whose input changed"""
        if not self.Kq:
            return
        E, q, self.Kq = self.E, self.Kq, []
        pj, rg, out = [t for t in q if t[1][0] == "proj"], [t for t in q if t[1][0] == "ridge"], []
        sh = (E.L, -1, E.B, E.nkv, E.hd)
        if pj:
            n = len(pj)
            k, v = (t.view(E.L, 2, n, E.B, E.nkv, E.hd) for t in self.pre_kv(torch.cat([t[7] for t in pj] + [t[5] for t in pj]), None if self.e is None else self.e.repeat(2 * n, 1)))
            g = self.E.ix(("g", *[float(t[1][1]) for t in pj]), lambda t: torch.tensor(t[1:], device=E.dev)[None, :, None, None, None])
            o = []
            for t in (k, v):
                d = (t[:, 0] - t[:, 1]) * g
                d[0] = t[0, 0]
                o.append(d)
            out.append(o)
        for t in rg:
            c, d = self.kw[(t[0], str(t[4]) if (t[0], str(t[4])) in self.kw else f"{t[2]}.{t[3]}")], t[7] - t[5]
            f = torch.cat([self.hfeat(f, t[8][0], t[8][1], d, t[3], t[8][2], t[8][3]) for f in c["f"]], -1)
            r = torch.matmul(torch.addmm(c["o"], f, c["V"])[None].to(c["U"].dtype), c["U"]).float().view(E.L, E.B, 2, E.nkv, E.hd)
            out.append((r[:, :, 0].reshape(sh), r[:, :, 1].reshape(sh)))
        q = pj + rg
        i32 = lambda t: torch.tensor(t[1:], dtype=torch.int32, device=E.dev)  # noqa: E731
        dK, dV = (torch.cat([o[i] for o in out], 1).contiguous() if len(out) > 1 else out[0][i].contiguous() for i in (0, 1))
        KN.kvfix(dK, dV, E.Kb, E.Vb, E.ix(("d", *[E.bidx[t[4]] for t in q]), i32), E.ix(("f", *[int(t[1][0] == "proj") for t in q]), i32), self.pos.to(torch.int32), *self.ro, E.mode == 1)

    def remember(self, obs):
        known, av, n, ys, j0 = obs[self.w0]
        i, good = self.hptr % self.M, self.act & (self.nv[:, 0] > 0)
        D = (torch.cat([ys[av - j0 + k] for k in range(n)], -1) - known[av].repeat(1, n)) / self.nv.clamp_min(EPS)
        s = self.s.scatter(1, i[:, None], 1.)
        self.HV[self.w0][self.ar, i], self.HW[self.w0][self.ar, i], self.GM[self.ar, i], self.GM[self.ar, :, i] = self.u, D, s, s
        self.hok[self.ar, i] = good
        self.hptr += good

    def state(self):
        return super().state() + ([self.GM] if self.hist else [])


def make(E, arm):
    return Fast16(E, arm) if fit_for(arm) else Dec16(E, arm)
