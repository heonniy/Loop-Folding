"""S0 of docs/LF_V16_METHOD_MATH500.md: the four frozen lf_v14 programs (lo8, g13, M64_nr, hm1) on the V16 decoder, with the stored lf_v11-v14 coefficients.  Development check only: these coefficients were fitted on other data and read
the previous token's states, so no V16 arm uses this module.  The retrieval (Dec16.search), the native projection (Dec16.pre_kv / proj_fix), rotation, bank writes and the lane call are the V16 code; the formulas around them are written out here."""
import types
import torch
from . import corrop_v3 as V
from .lf_v16_fold import EPS, Dec16
from .lf_v13_rig import orth, scal_last                               # pure functions of observed states
from .lf_v12_rig import rf, sgu

SPEC = dict(lo8=dict(P=dict(cal="Wmix", cg=[1, 1], cp=[9, .3], tp=[9, .45], sg=[(.45, .1, 0.), (.55, .1, .6)], M=16, k=8, vw=.5), mid=("C2_R11024", 1.), last=("G1d3", .25), kq=("kvl22048", 1., 1., [2, 3], range(8))),
            g13=dict(P=dict(cal="Wmix", cg=[1, 1], cp=[9, .2], tp=[9, .3], sg=[(.5, .1, 0.), None], M=16, k=4, vw=.5), last=("G1px", .5), kq=("kvl21024", 1.3, 1.3, [2], None), dl=(.25, [3])),
            M64_nr=dict(P=dict(cal="Wmix", cg=[.75], M=64, k=8, vw=.75), PL=dict(cal="WLmix", cg=[.5]), chain=("Uu", .25, .1), nx=("hl256", .5, 0), dl=(.5, None), mix=.5),
            hm1=dict(P=dict(cal="Wmix", cg=[.75], M=32, k=8, vw=.75), PL=dict(cal="WLmix", cg=[.5]), chain=("Uu", .25, .1), nx=("hl256", .5, 1), ru=1, dl=(.5, None), mix=.5))
unit = lambda t: t / t.norm(dim=-1, keepdim=True).clamp_min(EPS)  # noqa: E731
clip = lambda q, m: q * (m / q.norm(dim=-1).clamp_min(EPS)).clamp(max=1)[:, None]  # noqa: E731
ret = lambda p, y: V.retract(p, y) if V.NORM["on"] else p  # noqa: E731


def amap(w, phi, scale=None):
    x = torch.cat(phi, -1)
    x = x - w["m"].reshape(-1) if w.get("m") is not None else x
    x = x @ w["V"]
    x = x @ w["U"].T if w.get("U") is not None else x
    return x + w["mu"] if w.get("mu") is not None else x


class Port14:
    """token(ids, pos, over): over = None or the original's {window: (Y, attention sums, MLP sums)} + taps, so that every operator is compared on identical inputs"""

    def __init__(self, E, name, segs, load, proj_seed=10):
        self.E, self.s, self.segs, B, H = E, SPEC[name], segs, E.B, E.H
        P = self.s["P"]
        a = types.SimpleNamespace(P=dict(M=P["M"], k=P["k"], lam=.01, sim="v+V", simw=P["vw"], med=1, conf=1), D=E.D)
        d = self.d = Dec16.__new__(Dec16)                              # the V16 methods on this module's own state
        z = lambda *s, t=torch.float32: torch.zeros(*s, dtype=t, device=E.dev)  # noqa: E731
        self.w1 = next(i for i, (_, W, _) in enumerate(segs) if W > 1)
        self.K1 = segs[self.w1][1] - 1
        d.E, d.a, d.M, d.ar, d.e = E, a, P["M"], torch.arange(B, device=E.dev), None
        d.HV, d.HW, d.HF, d.hok, d.hptr = {0: z(B, d.M, H)}, {0: z(B, d.M, self.K1, H)}, {0: z(B, d.M, 64)}, z(B, d.M, t=torch.bool), z(B, t=torch.long)
        g = torch.Generator().manual_seed(proj_seed)
        self.kvP = ((torch.randint(0, 2, (E.L, E.nkv * E.hd, 64), generator=g).float() * 2 - 1) / 8).to(E.dev)
        self.kvf, self.mem = z(B, 64), z(E.D + 1, B, H)
        self.c = {k: load(v[0] if isinstance(v, tuple) else v["cal"]) for k, v in self.s.items() if k in ("P", "PL", "mid", "last", "kq", "chain", "nx")}

    def phi(self, f, st, av):
        if f == "v":
            return st[av] - st[av - 1]
        if f == "v2":
            return st[av - 1] - st[av - 2] if av >= 2 else 0 * st[av]
        if f == "b":
            return st[av]
        if f == "e":
            return self.d.e.float()
        if f == "rf":
            return rf(st[av] - st[av - 1], st[av], self.mem[self.E.D])
        return self.mem[int(f[2:])] if f[:2] == "pm" else self.taps[int(f[1:])]

    def pred(self, w, st, av, n, first):
        o, cs, P, C = [], [], self.s["P" if first else "PL"], self.c["P" if first else "PL"]
        b, v = st[av], st[av] - st[av - 1]
        nv = v.norm(dim=-1)
        if first:
            self.d.kvf = self.kvf
            J = self.d.search(0, v)
            self.key = (v, self.kvf.clone(), b, av)
        for k in range(n):
            m = C["P"].get(f"{w}.{k + 1}") or C["P"][f"{'f' if first else 'l'}.{k + 1}"]
            c = amap(m, [self.phi(f, st, av) for f in m["feats"]])
            sg = P.get("sg")
            if sg and sg[k]:
                r0, wd, fl = sg[k]
                q = C["SG"][f"{w}.{k + 1}"]
                t = torch.cat([(sgu(c, v, b, self.mem[self.E.D]) - q["m"]) / q["sd"], torch.ones_like(c[:, :1])], -1)
                e = c.pow(2).sum(-1) / v.pow(2).sum(-1).clamp_min(EPS)
                c = c * (fl + (1 - fl) * ((e / (e + (t @ q["lognoise"]).clamp(-20, 20).exp()) - r0) / wd).clamp(0, 1))[:, None]
            c = P["cg"][min(k, len(P["cg"]) - 1)] * c
            c = clip(c, P["cp"][min(k, 1)] * nv) if "cp" in P else c
            cs.append(c)
            q = c + J[:, k] if first else c
            q = clip(q, P["tp"][min(k, 1)] * nv) if "tp" in P else q
            o.append(ret(b + q, b) if first else b + q)       # nr=1 is an option of the first window only
        if first:
            self.cs = torch.stack(cs, 1)
        return o

    def corr(self, w, X, Y, acc, st, av, fresh, x0):
        W, B, s, c = len(X), self.E.B, self.s, self.c
        if "last" in s:                                                # Ouro
            if W == 1:
                return [X[0], Y[0]]
            asum, msum = (acc[i].view(W, B, -1) for i in (0, 1))
            e1, z3 = Y[0] - X[1], Y[1]
            if "mid" in s:
                m = c["mid"]["N"]["1.1"]
                u = Y[1] - X[1]
                F = dict(e1=e1, u1=u, p2=X[1], a2=asum[1], m2=msum[1], u2=Y[2] - X[2], p3p2=X[2] - X[1])
                t = amap(m, [F[f] for f in m["feats"]])
                if m.get("geo"):
                    t = t + m["geo"] * (e1 - (e1 * u).sum(-1, keepdim=True) / u.pow(2).sum(-1, keepdim=True).clamp_min(1e-12) * u)
                z3 = ret(Y[1] + s["mid"][1] * t, Y[1])
            m = c["last"].get("F", c["last"])
            q = m["beta"] * orth(z3 - X[2], Y[2] - X[2])
            t = ((scal_last(torch.stack(X), torch.stack(Y), z3, x0, asum[2], m["beta"]) - m["sm"]) / m["ss"]).clamp(-3, 3)
            z = Y[2] + (torch.cat([torch.ones_like(t[:, :1]), t], -1) @ m["b"])[:, None] * q
            F = dict(d=z3 - X[2], e1=e1, u2=Y[2] - X[2])
            self.z3 = z3
            return [X[0], Y[0], Y[1], ret(z + amap(m["map"], [F[f] for f in m["map"]["feats"]]), Y[2])]
        Z, C = [X[0], Y[0]], c["chain"]["H"]
        cls = "c" if not fresh else "f" if w == self.w1 else "l"
        for j in range(1, W):
            m = C.get(f"{w}.{j}") or C.get(f"{cls}.{j}")
            if m is None:
                Z.append(Y[j])
                continue
            d, x, y = Z[j] - X[j], X[j], Y[j]
            F = dict(d=d, u=y - x, e1=Y[0] - X[1])
            n1, a = unit(y - x), acc[0].view(W, B, -1)[j]
            n2, q = d - (d * n1).sum(-1, keepdim=True) * n1, a - (a * n1).sum(-1, keepdim=True) * n1
            q = q - (q * unit(n2)).sum(-1, keepdim=True) * unit(n2)
            ok = (q.norm(dim=-1, keepdim=True) > 1e-3 * a.norm(dim=-1, keepdim=True)) & (d.norm(dim=-1, keepdim=True) > 0)
            Z.append(y + s["chain"][1] * amap(m, [F[f] for f in m["feats"]]) + torch.where(ok, s["chain"][2] * d.norm(dim=-1, keepdim=True) * unit(q), 0.))
        if fresh and W > 1:
            N, o = c["nx"]["N"], list(Z)
            for j in range(W - 1 if s["nx"][2] else 1, W):
                m = N.get(f"{w}.{j}") or N.get(f"{cls}.{j}")
                if m is not None:
                    F = dict(d=Z[j] - X[j], u=Y[j] - X[j], e1=Y[0] - X[1])
                    o[j + 1] = ret(Z[j + 1] + s["nx"][1] * amap(m, [F[f] for f in m["feats"]]), Y[j])
            Z = o
        return Z

    def token(self, h, e, pos, over=None, lay=()):
        E, d, s, B = self.E, self.d, self.s, self.E.B
        d.e, d.pos, log = e, pos, []
        x0 = h = h.float() if "mix" not in s else s["mix"] * h.float() + (1 - s["mix"]) * self.mem[E.D]
        com, tail, raw, evin, accs, p32 = {0: h}, {}, {}, {}, {}, pos.to(torch.int32)
        for w, (a, W, S) in enumerate(self.segs):
            st = {**com, **tail}
            X = [st[j] for j in range(a, a + W) if j in st]
            av, n = a + len(X) - 1, W - len(X)
            X = X + (self.pred(w, st, av, n, w == self.w1) if n else [])
            for j in range(W):
                evin[a + j] = X[j]
            if s.get("ru") and W > 1 and a > 0:                        # the window starts from the uncorrected output
                X = [raw[a - 1]] + X[1:]
            acc = tuple(torch.zeros(W * B, E.H, device=E.dev) for _ in range(2))
            taps = {l: None for l in lay} if w == 0 else None
            Y = E.lanes_call(tuple(range(a, a + W)), torch.cat([x.to(E.dtype) for x in X]), p32.repeat(W), None if e is None else e.repeat(W, 1), acc=acc, tap=taps).float().view(W, B, E.H).unbind(0)
            free = Y
            if taps is not None:
                self.taps = taps
            if over is not None:
                mine, X = X, list(over[w][2].unbind(0)[:W])             # the correction is compared on the original's used inputs too
                Y, acc = over[w][0].unbind(0), over[w][1]
                if w == 0:
                    self.taps = over["taps"]
            Z = self.corr(w, X, list(Y), acc, st, av, n > 0, x0)
            for j in range(W):
                raw[a + j], accs[a + j] = Y[j], (acc[0].view(W, B, -1)[j], acc[1].view(W, B, -1)[j])
            if w == self.w1:
                obs = torch.stack([Y[av + k - a] - self.key[2] - self.cs[:, k] for k in range(self.K1)], 1)
            log.append((X if over is None else mine, free, Z))
            if over is not None:                                       # the next window starts from the original's adopted states: errors do not travel between operators
                Z = over[w][3].unbind(0)
                for j in range(W):
                    evin[a + j] = over["evin"][a + j] if a + j in over["evin"] else evin[a + j]
            for j in range(1, S + 1):
                com[a + j] = Z[j]
            tail = {a + j: Z[j] for j in range(S + 1, W + 1)}
        self.kv0 = self.own(pos)
        cnt = [i for i in range(E.D) if not torch.equal(com[i], evin[i])]
        if "dl" in s:
            for i in s["dl"][1] or self.stale:
                d.proj_fix(i, com[i], evin[i], s["dl"][0])
        kvf = self.kvsum(pos)
        if "kq" in s:
            _, gk, gv, deps, ls = s["kq"]
            for i in deps:
                m = self.c["kq"]["K"][str(i)]
                F = dict(d=com[i] - evin[i], u=raw[i] - evin[i], dy=raw[i - 1] - evin[i], x=evin[i], la=accs[i][0], lm=accs[i][1])
                q = (torch.cat([F[f] for f in m["feats"]], -1) - m["m"].reshape(-1)) @ m["V"]
                k, v = (torch.einsum("br,lrc->lbc", q, m[u]) + m[t][:, None] for u, t in (("UK", "bK"), ("UV", "bV")))
                if ls is not None:
                    on = torch.tensor([float(l in ls) for l in range(E.L)], device=E.dev)[:, None, None]
                    k, v = k * on, v * on
                d.add_kv(i, d.rot(gk * k.view(E.L, B, E.nkv, E.hd), pos), gv * v.view(E.L, B, E.nkv, E.hd))
        ix, v = d.hptr % d.M, self.key[0]                               # request memory, after the outputs of this token are final
        d.HV[0][d.ar, ix], d.HW[0][d.ar, ix], d.HF[0][d.ar, ix], d.hok[d.ar, ix] = v, obs, self.key[1], v.norm(dim=-1) > 0
        d.hptr += 1
        self.kvf = kvf
        self.mem = torch.stack([com[i] for i in range(E.D + 1)])
        return com, log, cnt

    def own(self, pos):
        E = self.E
        return torch.stack([torch.stack([b[:, E.bidx[i]][:, self.d.ar, :, pos] for i in range(E.D)]) for b in (E.Kb, E.Vb)]).float()       # [2,D,B,L,nkv,hd]

    def kvsum(self, pos):
        q = [self.E.Vb[:, self.E.bidx[i]][:, self.d.ar, :, pos].float() for i in (2, 1)]
        return torch.einsum("blh,lhk->bk", (q[0] - q[1]).flatten(3) if q[0].dim() == 5 else (q[0] - q[1]).flatten(2), self.kvP)
