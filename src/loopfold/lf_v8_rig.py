"""lf_v8 executor: pre-backbone predictor (P), post-backbone hidden corrector (H), K/V write corrector (K)
(docs/LF_V8_Predictor_Hidden_KV.md). Extends lf_v7_rig without changing it; same engine, banks and attention kernel.

Arm   name=<sched>|<H>|<P>|<K>|<mods>[@<hist>]        sched, mods, hist: lf_v7 grammar
masks '/d2,3' depths  '/r1,7' rounds  '/cm' outputs committed in this round  '/tl' outputs carried  '/V' '/K' one of K, V  '/l0' '/l+' layers
  H   any lf_v7 string (jac, ret, T, ..) | a:<al> A(d) = al d | pp:<c|p|b>:<g1>:<g2> A(d) = g1 Pd + g2 (d - Pd), P = projection on
      the current lane's update (c), the previous lane's (p) or both (b) | T/<mask> exact response (ORACLE, masked)
      a, pp keep the norm of the uncorrected output (lf_v2 retraction)
  P   c cl lin geo (lf_v7) | va:g h_a + g v_a | vn:g the same with the previous token's norm ratio | ex:g last available state + sum g^q
      (last difference), constant when no tail exists | pt:g h_a + g (m_i - m_a), m = the PREVIOUS token's committed states | ptc:g the same
      from the last available state | ptx, ptxc: m of another document (negative control) | ptn:g direction of pt, size |v_a| x past ratio
      | pw:w w h_a + (1-w) m_i | at:g, ml:g first-loop attention / MLP residual, size g |v_a| (Ouro)
      ORACLE: or:h, or:h2, or:F2 | er:<+|-|o>:eps exact + eps |h*-h_a| along (h*-h_a), against it, or orthogonal | proj:<set> LS projection of
      h* - base on observable directions: v v_a, d last difference, a / m loop-1 residuals, g adapter change, p previous token, x shuffled
  K   '' latest evaluation | l0 first core layer re-projected at the adopted input (exact for that layer) | dl:g l0 + g (P_l(z) - P_l(x)) in
      the later layers | cond re-evaluation at the adopted inputs (ORACLE)
      Only STALE depths (last evaluated input is not the adopted input; static per schedule) are touched, after the token is finished.
All cross-token state is kept in ONE preallocated buffer updated in place, so a replayed CUDA graph carries it from token to token.
"""
from __future__ import annotations

import hashlib
import json

import torch

from . import corrop_v3 as V
from . import lf_v2_kv as LK
from . import lf_v7_rig as R7
from .lf_v7_rig import EPS, Arm7, Rig7, swap

ALLOW = ("ouro14t", "ouro26t", "huginn")
P7 = ("", "c", "cl", "lin", "geo")
P_ONLINE = ("va", "vn", "ex", "pt", "ptc", "ptx", "ptxc", "ptn", "pw", "at", "ml")
P_ORACLE = ("or", "er", "proj")
P_MEM = ("vn", "pt", "ptc", "ptx", "ptxc", "ptn", "pw")


class Op:
    """'<kind>:<arg>:..[/mask]..'"""

    def __init__(self, s):
        self.raw, p = s, s.split("/")
        q = p[0].split(":")
        self.kind, self.arg = q[0], q[1:]
        self.deps = self.rounds = self.region = None
        self.kv, self.layers = "KV", None
        for m in p[1:]:
            if m in ("cm", "tl"):
                self.region = m
            elif m in ("K", "V", "KV"):
                self.kv = m
            elif m in ("l0", "l+"):
                self.layers = m
            elif m[0] in "dr":
                r = set()
                for t in m[1:].split(","):
                    lo, _, hi = t.partition("-")
                    r |= set(range(int(lo), int(hi or lo) + 1))
                setattr(self, "deps" if m[0] == "d" else "rounds", r)
            else:
                raise ValueError(f"mask {m} in {s}")

    def f(self, i=0):
        return float(self.arg[i])

    def on(self, depth, si, committed=None):
        return ((self.deps is None or depth in self.deps) and (self.rounds is None or si in self.rounds)
                and (self.region is None or committed is None or (self.region == "cm") == committed))


class Arm8(Arm7):
    def __init__(self, s, D):
        name, _, body = s.partition("=")
        body, _, h = body.partition("@")
        p = (body.split("|") + [""] * 5)[:5]
        h0 = p[1].split(":")[0].split("/")[0]
        self.hop = Op(p[1]) if h0 in ("a", "pp") or (h0 == "T" and "/" in p[1]) else None
        self.pop = None if p[2] in P7 else Op(p[2])
        self.kop = Op(p[3]) if p[3] else None
        super().__init__(f"{name}={p[0]}|{'jac' if self.hop else p[1]}|{'c' if self.pop else p[2]}|{p[4]}" + (f"@{h}" if h else ""), D)
        assert not self.kf, "first-evaluation writes are an lf_v7 diagnostic"
        self.raw, self.fields = s, p
        assert self.pop is None or self.pop.kind in P_ONLINE + P_ORACLE, s
        assert self.hop is None or self.hop.kind != "pp" or self.hop.arg[0] in "cpb", s
        assert self.kop is None or self.kop.kind in ("l0", "dl", "cond"), s
        src = self.pop.arg[0] if self.pop is not None and self.pop.kind == "proj" else ""
        self.need_mem = self.mix is not None or (self.pop is not None and (self.pop.kind in P_MEM or any(c in src for c in "px")))
        self.need_res = self.pop is not None and (self.pop.kind in ("at", "ml") or any(c in src for c in "am"))
        self.online = (self.online and not (self.hop is not None and self.hop.kind == "T") and not (self.pop is not None and self.pop.kind in P_ORACLE)
                       and not (self.kop is not None and self.kop.kind == "cond"))
        # static lane table: (round, depth, output committed?, horizon if the input is newly predicted else 0)
        self.table, tail = [], set()
        for si, (a, W, S) in enumerate(self.segs):
            last = max([t for t in tail if t < a + W], default=a)
            for j in range(W):
                i = a + j
                self.table.append((si, i, j + 1 <= S, 0 if j == 0 or i in tail else i - last))
            tail = set() if self.cold else set(range(a + S + 1, a + W + 1))
        lastj = {}
        for si, (a, W, S) in enumerate(self.segs):
            for j in range(W):
                lastj[a + j] = j
        self.stale = [i for i, j in sorted(lastj.items()) if j > 0]


def arm_id8(arm, impl, dtype):
    src = b"".join(open(m, "rb").read() for m in (R7.__file__, __file__))
    return hashlib.sha256(json.dumps([arm.fields, impl, dtype]).encode() + src).hexdigest()[:12]


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(EPS)


def cos(a, b):
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(EPS)


def project_on(t, S, ridge=1e-6):
    """least squares projection of t [B,H] on the rows S (list of [B,H]); zero rows contribute nothing"""
    U = torch.stack([unit(s) for s in S], 1)
    G = U @ U.transpose(1, 2) + ridge * torch.eye(len(S), device=t.device)[None]
    c = torch.linalg.solve_ex(G, (U @ t[..., None]))[0]
    return (U.transpose(1, 2) @ c)[..., 0]


def pp_response(d, u, up, which, g1, g2):
    """parallel / orthogonal damping of d relative to observed updates"""
    if which == "b":
        P = project_on(d, [u, up])
    else:                                  # one direction: closed form of the same ridge solution, no linear solver per lane
        s = unit(u if which == "c" else up)
        P = s * ((s * d).sum(-1, keepdim=True) / (1 + 1e-6))
    return g1 * P + g2 * (d - P)


class Rig8(Rig7):
    def __init__(self, E, arm, ret=None, mem=None):
        super().__init__(E, arm, ret)
        self.mem = mem                 # [D+1,B,H] previous token's committed states (in place)
        self.own_mem = True            # forks read their owner's buffer and must not write it
        self.diag, self.lane_log = False, {}
        self._hooks, self._acc = [], None
        self.nK = 0
        if arm.kop is not None:
            self.k_deps = [i for i in arm.stale if arm.kop.deps is None or i in arm.kop.deps]
            self._kidx = torch.tensor(self.k_deps, device=E.dev, dtype=torch.long)
        if arm.need_res:
            assert self.fam == "ouro"
            for ly in E.m.model.layers[:E.L]:
                self._hooks += [ly.input_layernorm_2.register_forward_hook(lambda m, i, o: self._res(0, o)),
                                ly.post_attention_layernorm_2.register_forward_hook(lambda m, i, o: self._res(1, o))]

    def close(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def _res(self, n, o):
        if self._acc is not None:
            self._acc[n] = self._acc[n] + o[:, 0].float()

    # ---------------------------------------------------------------- P
    def predict8(self, si, a, i, b, v, com, tail, avail, teacher, e, pos, kmax, consumed):
        """input of the new lane at depth i. avail: deepest available state index < i"""
        op, m = self.arm.pop, self.mem
        if v is None or not op.on(i, si) or (op.kind in P_ORACLE and not consumed):   # round 0 has no observed update
            return b
        st = {**com, **tail}
        k = op.kind
        g = op.f() if k in P_ONLINE else None
        if k == "va":
            return b + g * v
        if k == "ex":
            if avail == a:
                return b
            dv = st[avail] - st[avail - 1]
            return st[avail] + sum(g ** q for q in range(1, i - avail + 1)) * dv
        if k in ("vn", "ptn"):
            past = (m[a] - m[a - 1]).norm(dim=-1, keepdim=True)
            ok = past > 1e-6 * m[a].norm(dim=-1, keepdim=True)
            mv = m[i] - m[a]
            u = v * (mv.norm(dim=-1, keepdim=True) / past.clamp_min(EPS)) if k == "vn" else mv * (v.norm(dim=-1, keepdim=True) / past.clamp_min(EPS))
            self.bad[i] = ~ok[:, 0]
            return torch.where(ok, b + g * u, b)
        if k in ("pt", "ptx"):
            u = m[i] - m[a]
            return b + g * (u.roll(1, 0) if k == "ptx" else u)
        if k in ("ptc", "ptxc"):
            u = m[i] - m[avail]
            return st[avail] + g * (u.roll(1, 0) if k == "ptxc" else u)
        if k == "pw":
            return g * b + (1 - g) * m[i]
        if k in ("at", "ml"):
            return b + g * v.norm(dim=-1, keepdim=True) * unit(self.res[0 if k == "at" else 1])
        if k == "or":
            return {"h": lambda: teacher[i].clone(), "h2": lambda: teacher[2].clone(), "F2": lambda: self.F_diag(2, b, e, pos, kmax)}[op.arg[0]]()
        t = teacher[i] - b
        if k == "er":
            w = {"+": t, "-": -t}.get(op.arg[0])
            if w is None:
                g_ = torch.Generator(device=b.device).manual_seed(int(pos[0]) * 64 + i)
                w = torch.randn(b.shape, device=b.device, generator=g_)
                w = w - (w * unit(t)).sum(-1, keepdim=True) * unit(t)
            return teacher[i] + float(op.arg[1]) * t.norm(dim=-1, keepdim=True) * unit(w)
        base = st[avail]
        S = []
        for c in op.arg[0]:
            if c == "v":
                S.append(v)
            elif c == "d":
                S.append(st[avail] - st[avail - 1])
            elif c in "am":
                S.append(self.res["am".index(c)])
            elif c == "g":
                S.append(self.E.m.transformer.adapter(torch.cat([base[:, None].to(self.E.dtype), e], -1))[:, 0].float() - base)
            else:
                u = m[i] - m[avail]
                S.append(u.roll(1, 0) if c == "x" else u)
        return base + project_on(teacher[i] - base, S)

    # ---------------------------------------------------------------- H
    def correct8(self, X, Y, a, W, S, si, e, pos, kmax):
        op, Xn = self.arm.hop, [X[0], Y[0]]
        for j in range(1, W):
            i, y = a + j, Y[j]
            if not op.on(i, si, j + 1 <= S):
                Xn.append(y)
                continue
            d = Xn[j] - X[j]
            if op.kind == "T":
                Xn.append(self.F_diag(i, Xn[j], e, pos, kmax))
                continue
            U = op.f() * d if op.kind == "a" else pp_response(d, y - X[j], Y[j - 1] - X[j - 1], op.arg[0], op.f(1), op.f(2))
            Xn.append(V.retract(y + U, y) if V.NORM["on"] else y + U)
        return torch.stack(Xn)

    # ---------------------------------------------------------------- K
    def kv_write(self, evin, com, e, pos, kmax):
        """rewrite the scratch K/V of stale depths; runs after the token's logits-relevant states are final"""
        op, E = self.arm.kop, self.E
        dep = self.k_deps
        if not dep:
            return
        n = len(dep)
        if op.kind == "cond":
            s = self._keep()
            self.group(0, torch.stack([com[i] for i in range(self.D)]), e, pos, kmax, oracle=True)
            q = self._keep()
            self._put(s)
            ls = slice(0, 1) if op.layers == "l0" else (slice(1, None) if op.layers == "l+" else slice(None))
            for i in dep:
                if "K" in op.kv:
                    E.Ks[ls, i] = q[0][ls, i]
                if "V" in op.kv:
                    E.Vs[ls, i] = q[1][ls, i]
            return
        self.nK += n
        h = LK.Rig.__new__(LK.Rig)
        h.E, h.fam = E, E.fam
        h.set_rope(pos[:, None])
        z = torch.stack([com[i] for i in dep])
        full = op.kind == "dl"
        x = torch.cat([z, torch.stack([evin[i] for i in dep])]) if full else z
        P = h.project(x, e, layers=None if full else [0])        # [2, n(x2), L or 1, B, C] pre-RoPE
        P = P.unflatten(-1, (E.nkv, E.hd))
        idx = self._kidx                                         # banks are the identity map
        for w, (nm, B_) in enumerate((("K", E.Ks), ("V", E.Vs))):
            if nm not in op.kv:
                continue
            r = (lambda t: h.rot(t)) if nm == "K" else (lambda t: t)
            if op.layers != "l+":
                B_[0].index_copy_(0, idx, r(P[w, :n, :1])[:, 0].to(E.dtype))
            if full and op.layers != "l0":
                dl = r(P[w, :n, 1:] - P[w, n:, 1:]) * op.f()    # [n,L-1,B,nkv,hd]
                B_[1:].index_add_(1, idx, dl.transpose(0, 1).to(E.dtype))

    # ---------------------------------------------------------------- one token
    def run8(self, h0, e, pos, kmax):
        arm, D = self.arm, self.D
        if arm.mix is not None:
            h0 = arm.mix * h0 + (1 - arm.mix) * self.mem[D]
        self.cerr, self.bad, self.lane_log = [], {}, {}
        oracleP = bool(arm.orc) or (arm.pop is not None and arm.pop.kind in P_ORACLE)
        teacher = self.teacher(h0, e, pos, kmax) if oracleP or self.diag else None
        com, tail, src, step, seen, evin, pin, cur, ln = {0: h0}, {}, {}, {}, set(), {}, {}, 0, 0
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
                if arm.pop is not None:
                    p = self.predict8(si, a, i, b, v, com, tail, max([t for t in tail if t < i], default=a), teacher, e, pos, kmax, i < a + W)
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
            if arm.need_res and a == 0:
                self._acc = [torch.zeros_like(b), torch.zeros_like(b)]
            Y = self.group(a, X[:W], e, pos, kmax)
            if arm.need_res and a == 0:
                u = b + self._acc[0] + self._acc[1]              # input of the loop's output norm
                sc = self.E.m.model.norm.weight.float() * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + 1e-6)
                self.res, self._acc = [sc * t for t in self._acc], None
            for j in range(W):
                evin[a + j] = XL[j]
            if arm.hop is not None:
                Z = self.correct8(X, Y, a, W, S, si, e, pos, kmax)
            else:
                ps = torch.stack([step.get(a + j, torch.zeros_like(b)) for j in range(W)]) if any(a + j in step for j in range(W)) else None
                Z = self.correct(X, Y, a, W, ps, si, e, pos, kmax)
            if self.diag:
                self._log(ln, X, Y, Z, a, W, b, teacher, e, pos, kmax)
            ln += W
            if self.trace is not None:
                self.trace.append({"round": si, "depths": list(range(a, a + W)), "inputs": prov[:W], "commit": list(range(a + 1, a + S + 1)),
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
        if arm.kop is not None:
            self.kv_write(evin, com, e, pos, kmax)
        xc = torch.stack([com[i] for i in range(D + 1)])
        if self.mem is not None and self.own_mem and arm.need_mem:
            self.mem.copy_(xc)
        return {"final": com[D], "xc": xc, "pin": pin}

    def _log(self, ln, X, Y, Z, a, W, b, hs, e, pos, kmax):
        """per lane, against the sequential run h* under THIS arm's history. A = applied correction, T = exact response"""
        for j in range(W):
            i, n_ = a + j, hs[a + j + 1].norm(dim=-1).clamp_min(EPS)
            r = {"zerr": (Z[j + 1] - hs[i + 1]).norm(dim=-1) / n_, "yerr": (Y[j] - hs[i + 1]).norm(dim=-1) / n_,
                 "xerr": (X[j] - hs[i]).norm(dim=-1) / hs[i].norm(dim=-1).clamp_min(EPS)}
            if j:
                t, p, d = hs[i] - b, X[j] - b, Z[j] - X[j]
                r["pres"], r["pcos"], r["prat"] = (p - t).norm(dim=-1) / t.norm(dim=-1).clamp_min(EPS), cos(p, t), p.norm(dim=-1) / t.norm(dim=-1).clamp_min(EPS)
                T, A = self.F_diag(i, Z[j], e, pos, kmax) - Y[j], Z[j + 1] - Y[j]
                r["ierr"], r["rerr"] = (Y[j] + T - hs[i + 1]).norm(dim=-1) / n_, (A - T).norm(dim=-1) / n_
                r["tcos"], r["trat"], r["tgain"] = cos(A, T), A.norm(dim=-1) / T.norm(dim=-1).clamp_min(EPS), T.norm(dim=-1) / d.norm(dim=-1).clamp_min(EPS)
                r["dcos"] = cos(d, T)
            self.lane_log[ln + j] = r
