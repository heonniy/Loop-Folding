"""lf_v16 decode rules (docs/LF_V16_METHOD_MATH500.md). Four methods, one program per token, nothing else:
  full_depth       D sequential calls
  depth_reduction  the first R depths, sequential, then stop
  naive_parallel   windows [W,1]: unknown inputs = copy of the deepest known state, outputs are the next estimates (Jacobi), the deepest output of the last call is read
  ours             windows [W,S]: predict unknown inputs (P), run all lanes in one call, correct the outputs in depth order (H), correct K/V of the stale depths before the next token (K),
                   commit S outputs, carry the others into the next call; the last committed state is read
There is no pipe, no draft, no verification, no rollback, no lane of another token: a token step reads tokens that are finished and writes only its own position.

arm = dict(method, wins, P, H, K)   (P, H, K only for ours)
  P  int    None | "copy" | "lin:<g>" (damped extrapolation) | coefficient key: one ridge map per new depth, phi = observable features of this token
     hist   0 | 1: retrieval over the last M finished tokens of the same request.  Stored: v and the displacements y - b that were OBSERVED (raw parallel outputs)
            top-k positive cosine of v, ridge weights (lam) that rebuild the current v from the normalised old ones, same weights on the displacements divided by the old |v|
     M k lam ; beta None = fitted with the map | number ; sim "v" | "v+V" ; comb "ridge" | "mean" | "wmean" ; shuf 1 = pairing broken ; hdt "fp32" | "bf16"
     gain   per distance (list) ; cap: |step| <= cap_k |v| (list or None) ; nr 1: the predicted state keeps the norm of b ; carry 0 = later windows predict again instead of reusing z
     hwin   "first" | "all" windows that search
  H  key    None | "id:<g>" | coefficient key: z = y + g [ b(s) q + U V'(phi - m) + mu ],  q = d orthogonal to y - x, d = (adopted - used) input, b(s) = B [1, s~]
     gain ; chain 1: d uses the corrected previous output, 0: the raw one ; nr
     simw weight of cos(v) next to the V sketch (sim "v+V") ; med 1 = |rebuilt displacement| <= lower median of the neighbours' ; conf 1 = times the explained share of v
  K  {depth or "*": ["ridge", key, gK, gV] | ["proj", g]} ; a carried depth is evaluated again, so only final depths are corrected
     proj: K_l, V_l += g [P_l(adopted) - P_l(used)], P_l = the layer's own input norm + projection of the state that enters the loop (Dory: + key norm); layer 0 is exact: P_0(adopted)
"""
from __future__ import annotations

import hashlib
import json
import os

import torch

from . import corrop_v3 as V
from .kernels import lf_v15_kernels as K
from .lf_v13_rig import orth, scalars
from .lf_v15_engine import Eng15
from .lf_v9_rig import solve_spd

COEF = os.path.join(os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")), "lf_v16/coef")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("lf_v16_fold.py", "lf_v15_engine.py", "kernels/lf_v15_kernels.py"))
EPS, _C = 1e-9, {}
NS = 13                                                            # observable scalars of a lane (lf_v13_rig.scalars without the entries that describe a correction)


def coef(model, key):
    if (model, key) not in _C:
        f = f"{COEF}/{model}/{key}.pt"
        d = torch.load(f, map_location="cuda" if torch.cuda.is_available() else "cpu", weights_only=True)
        _C[(model, key)] = (d, hashlib.sha256(open(f, "rb").read()).hexdigest())
    return _C[(model, key)]


def keepnorm(p, b):
    """p on the sphere of b: the gain metric of the model's output norm where there is one, else the plain norm"""
    return V.retract(p, b) if V.NORM["on"] else p * (b.norm(dim=-1, keepdim=True) / p.norm(dim=-1, keepdim=True).clamp_min(EPS))


class Arm16:
    def __init__(self, name, c, model, D):
        c = json.loads(json.dumps(c))
        self.name, self.c, self.model, self.D = name, c, model, D
        self.method = m = c["method"]
        self.wins = [tuple(w) for w in c["wins"]]
        assert m in ("full_depth", "depth_reduction", "naive_parallel", "ours"), m
        assert set(c) <= {"method", "wins", "P", "H", "K"}, c
        cur = 0
        for W, S in self.wins:
            assert 1 <= S <= W and cur + W <= D, (name, self.wins)
            cur += S
        if m == "ours":
            assert cur == D, "ours covers every depth"
        elif m == "naive_parallel":
            assert all(S == 1 for _, S in self.wins)
        else:
            assert all(w == (1, 1) for w in self.wins) and (m != "full_depth" or cur == D)
        self.P, self.H, self.K = c.get("P") or {}, c.get("H") or {}, c.get("K") or {}
        if m != "ours":
            assert not (self.P or self.H or self.K), "operators belong to ours"
        self.calls, self.lanes = len(self.wins), sum(w for w, _ in self.wins)
        self.starts = [sum(s for _, s in self.wins[:i]) for i in range(len(self.wins))]
        self.first = next((i for i, (W, _) in enumerate(self.wins) if W > 1), None)
        P, H = self.P, self.H
        self.pc = coef(model, P["int"])[0]["P"] if P.get("int") not in (None, "copy") and not str(P.get("int")).startswith("lin") else None
        self.hc = coef(model, H["key"])[0]["H"] if H.get("key") and not H["key"].startswith("id") else None
        self.kc = {}
        for d, r in self.K.items():
            assert r[0] in ("ridge", "proj"), r
            if r[0] == "ridge":
                self.kc[d] = coef(model, r[1])[0]["K"]
        ks = [P.get("int") if self.pc is not None else None, H.get("key") if self.hc is not None else None] + [r[1] for r in self.K.values() if r[0] == "ridge"]
        self.sha = [coef(model, k)[1] for k in ks if k]
        self.hist = bool(P.get("hist"))
        self.feats = {f for w in (self.pc or {}).values() for f in w["feats"]} | {f for w in (self.hc or {}).values() for f in w.get("feats", [])} | {f for q in self.kc.values() for w in q.values() for f in w["feats"]}
        self.tapl = sorted({int(f[1:]) for f in self.feats if f[0] == "r" and f[1:].isdigit()})
        self.need_acc = self.hc is not None and any("b" in w for w in self.hc.values()) or bool({"la", "lm"} & self.feats)

    def id(self):
        return hashlib.sha256((json.dumps([self.c, self.sha, self.model], sort_keys=True)).encode() + SRC).hexdigest()[:12]

    def krule(self, dep):
        return (str(dep), self.K[str(dep)]) if str(dep) in self.K else ("*", self.K["*"]) if "*" in self.K else (None, None)


class Eng16(Eng15):
    """lanes_call of the shared engine + read-only observation of lane 0's residual stream and an optional log of the inputs that really enter the backbone"""
    seen = None

    def ix(self, t, mk=None):
        """constant index / gain tensors, made once outside of any graph"""
        if t not in self._ix and mk is not None:
            self._ix[t] = mk(t)
        return super().ix(t)

    def lanes_call(self, depths, X, pos, e=None, acc=None, tap=None):
        if self.seen is not None:
            self.seen.append((tuple(depths), X.detach().float().clone()))
        self.calls += 1
        self.lane_n += len(depths)
        ws = self.W[self.n_pre:self.n_pre + self.L]
        dep, X = self.ix(tuple(self.bidx[d] for d in depths)), X.to(self.dtype)
        if self.fam == "huginn":
            u = torch.cat([X, e], -1) @ self.adapt_w()
        else:
            u = self.l2(X) + e if self.fam == "dory" else X
        x = torch.empty_like(u)
        K.resnorm(u, None, None, ws[0]["n1"], u, x, 3 if self.mode != 2 else 4)
        u = x if self.mode == 2 else u
        for l, w in enumerate(ws):
            if tap is not None and l in tap:
                tap[l] = u[:self.B].float()
            nxt = ws[l + 1]["n1"] if l < self.L - 1 else self.m.model.norm.weight if self.fam == "ouro" else ws[0]["n1"]
            u, x, h2 = self.block(w, x, u, nxt, self.Kb[l], self.Vb[l], None, None, dep, None, pos, acc)
        return x if self.fam == "ouro" else h2


class Dec16:
    """B requests + step(): one fixed program over GPU tensors (one CUDA graph for every token)"""

    def __init__(self, E, arm):
        self.E, self.a, B, H = E, arm, E.B, E.H
        z = lambda *s, t=torch.long: torch.zeros(*s, dtype=t, device=E.dev)  # noqa: E731
        self.tok, self.pos, self.plen, self.lim, self.fin, self.steps = z(B), z(B), z(B), z(B), z(B), z(B)
        self.act, self.out, self.ar = z(B, t=torch.bool), z(B, E.T), torch.arange(B, device=E.dev)
        self.stop = torch.zeros(E.m.config.vocab_size + 1, dtype=torch.bool, device=E.dev)
        self.force = self.log = self.teach = self.tap = self.oracle = self.edit = None       # tests, fits and diagnostics only (never set by the evaluation runner)
        self.hist = arm.hist and int(arm.P.get("M", 16)) > 0
        self.pm = any(f[:2] == "pm" for f in arm.feats)
        if self.pm:
            self.mem = z(E.D + 1, B, H, t=torch.float32)
        if self.hist:
            M, dt = int(arm.P.get("M", 16)), torch.bfloat16 if arm.P.get("hdt") == "bf16" else torch.float32
            self.M = M
            self.wh = [w for w, (W, _) in enumerate(arm.wins) if W > 1 and (w == arm.first or arm.P.get("hwin", "first") == "all")]
            self.KN = self.newk()
            self.HV = {w: z(B, M, H, t=dt) for w in self.wh}
            self.HW = {w: z(B, M, self.KN[w], H, t=dt) for w in self.wh}
            self.HF = {w: z(B, M, 64) .float() for w in self.wh} if arm.P.get("sim") == "v+V" else None
            self.hok, self.hptr = z(B, M, t=torch.bool), z(B)
            if self.HF is not None:
                g = torch.Generator().manual_seed(16)
                self.kvP = (torch.randint(0, 2, (E.L * E.nkv * E.hd, 64), generator=g).float() * 2 - 1).to(E.dev) / 8
        self.fr = None

    def newk(self):
        """new inputs of every window (the others are committed or carried)"""
        o, known = {}, 0
        for w, (W, S) in enumerate(self.a.wins):
            j0 = self.a.starts[w]
            o[w] = j0 + W - 1 - max(known, j0) if W > 1 else 0
            known = (j0 + W) if self.a.P.get("carry", 1) else j0 + S
        return o

    def stops(self, s):
        self.stop[torch.tensor(s, device=self.E.dev)] = True

    def begin(self, b, ids, lim, seed=0):
        """Full prefill of row b (the same for every method), first token from it, empty history"""
        E, L = self.E, len(ids)
        E.set_s0(b, seed)
        r = E.prefill(b, torch.tensor(ids), depth=E.D, capture_pos=[L - 1])
        t = r["logits_last"].argmax()
        if self.pm:
            self.mem[:, b] = r["states"][:, -1].float()
        if self.hist:
            self.hok[b], self.hptr[b] = False, 0
        self.tok[b], self.pos[b], self.plen[b], self.lim[b], self.out[b, L], self.steps[b] = t, L, L, lim, t, 0
        self.fin[b] = torch.where(self.stop[t], 1, 2 if lim <= 1 else 0)
        self.act[b] = self.fin[b] == 0
        return r["logits_last"]

    # ---------------------------------------------------------------- P
    def feat(self, f, st, av, w=None, k=None):
        """observables before the parallel call"""
        if f == "b":
            return st[av]
        if f == "v":
            return st[av] - st[av - 1]
        if f == "v2":
            return st[av - 1] - st[av - 2] if av >= 2 else torch.zeros_like(st[av])
        if f == "s0":
            return st[0]
        if f == "e":
            return self.e.float()
        if f == "ah":                                              # Huginn: what the state adds to the adapter output at the anchor
            return (st[av].to(self.E.dtype) @ self.E.adapt_w()[:self.E.H]).float()
        if f == "ae":
            return (self.e @ self.E.adapt_w()[self.E.H:]).float()
        if f == "bn":                                              # Dory: the normalised state that enters the loop
            return st[av] / st[av].norm(dim=-1, keepdim=True).clamp_min(EPS) * self.E.H ** .5
        if f == "vn":
            return self.feat("bn", st, av) - self.feat("bn", st, av - 1)
        if f == "nv":                                              # size of the move, spread over the width so that it is one more linear input
            return ((st[av] - st[av - 1]).norm(dim=-1, keepdim=True) / st[av].norm(dim=-1, keepdim=True).clamp_min(EPS)) * st[av]
        if f[:2] == "pm":
            return self.mem[int(f[2:])]
        if f[0] == "r" and f[1:].isdigit():
            return self.taps[int(f[1:])]
        raise ValueError(f)

    def search(self, w, v):
        """displacements [B,K,H] rebuilt from the request's own finished tokens; 0 where the history is empty"""
        P, B = self.a.P, self.E.B
        HV, HW, ok = self.HV[w].float(), self.HW[w].float(), self.hok
        nj, nv = HV.norm(dim=-1), v.norm(dim=-1)
        U, u = HV / nj[..., None].clamp_min(EPS), v / nv[:, None].clamp_min(EPS)
        s = (U @ u[..., None])[..., 0]
        if self.HF is not None:
            F = self.HF[w]
            s = float(P.get("simw", .75)) * s + (1 - float(P.get("simw", .75))) * ((F / F.norm(dim=-1, keepdim=True).clamp_min(EPS)) @ (self.kvf / self.kvf.norm(dim=-1, keepdim=True).clamp_min(EPS))[..., None])[..., 0]
        s, ix = s.masked_fill(~ok, -1.0).topk(min(int(P.get("k", 4)), self.M), dim=1)
        keep = (s > 0).float()
        g = lambda t, i: t.gather(1, i.view(*i.shape, *[1] * (t.dim() - 2)).expand(-1, -1, *t.shape[2:]))  # noqa: E731
        jx = (ix + 1 + self.hptr[:, None]) % self.hptr[:, None].clamp(1, self.M) if P.get("shuf") else ix      # control: another finished token's displacements
        X, D = g(U, ix) * keep[..., None], g(HW, jx) / nj.gather(1, jx).clamp_min(EPS)[..., None, None] * keep[..., None, None]
        cb = P.get("comb", "ridge")
        if cb == "ridge":
            c = solve_spd(X @ X.transpose(1, 2) + float(P.get("lam", .01)) * torch.eye(X.shape[1], device=X.device)[None], (X @ u[..., None])[..., 0])
        else:
            c = keep if cb == "mean" else s.clamp_min(0)
            c = c / c.sum(1, keepdim=True).clamp_min(EPS)
        self.fr = (1 - ((X * c[..., None]).sum(1) - u).pow(2).sum(-1)).clamp(0, 1)
        J = (D * (c * nv[:, None])[..., None, None]).sum(1)
        if P.get("med"):
            nw, c0 = (g(HW, jx) * keep[..., None, None]).norm(dim=-1), keep.sum(1).long()      # [B,k,K]
            md = nw.sort(1, descending=True).values.gather(1, ((c0 - 1).clamp_min(0) // 2)[:, None, None].expand(-1, 1, nw.shape[2]))[:, 0]
            J = J * (md / J.norm(dim=-1).clamp_min(EPS)).clamp(max=1)[..., None]
        return J * self.fr[:, None, None] if P.get("conf") else J

    def predict(self, w, st, av, n):
        """n new inputs of window w from the deepest known state st[av]"""
        P, b = self.a.P, st[av]
        v = b - st[av - 1]
        nv, it = v.norm(dim=-1), P.get("int")
        J = self.search(w, v) if self.hist and w in self.wh else None
        self.J = J
        c = self.a.pc
        ph, o = {}, []
        for k in range(n):
            q = torch.zeros_like(b)
            beta = P.get("beta")
            if c is not None:
                m = c[f"{w}.{k + 1}"]
                r = 0.
                for i, f in enumerate(m["feats"]):
                    if f not in ph:
                        ph[f] = self.feat(f, st, av)
                    r = r + (ph[f] - m["m"][i]) @ m["V"][i * b.shape[1]:(i + 1) * b.shape[1]]
                q = r @ m["U"] + m["mu"]
                beta = m.get("beta", 0.) if beta is None else beta
            elif it is not None and str(it).startswith("lin"):
                g = float(it.split(":")[1])
                q = sum(g ** t for t in range(1, k + 2)) * v
            if J is not None:
                j = J[:, k]
                if c is not None and m.get("res") is not None:      # the map was fitted next to the history term: remove what both explain
                    r = 0.
                    for i, f in enumerate(m["feats"]):
                        r = r + (ph[f] - m["m"][i]) @ m["res"]["V"][i * b.shape[1]:(i + 1) * b.shape[1]]
                    has = self.hok.any(1)[:, None]
                    q = torch.where(has, q - beta * (r @ m["res"]["U"] + m["res"]["mu"]), q)
                q = q + (1. if beta is None else beta) * j
            g = P.get("gain")
            q = q * float(g[min(k, len(g) - 1)]) if g else q
            cp = P.get("cap")
            if cp:
                q = q * (float(cp[min(k, len(cp) - 1)]) * nv / q.norm(dim=-1).clamp_min(EPS)).clamp(max=1)[:, None]
            p = b + q
            o.append(keepnorm(p, b) if P.get("nr") else p)
        self.ph = ph
        return o

    # ---------------------------------------------------------------- H
    def hfeat(self, f, xs, ys, d, k, st, av):
        """observables of lane k after the call"""
        x, y = xs[k], ys[k]
        if f == "d":
            return d
        if f == "u":
            return y - x
        if f == "x":
            return x
        if f == "y":
            return y
        if f == "e1":                                              # first observed prediction error of the call
            return ys[0] - xs[1]
        if f == "dr":
            return ys[k - 1] - x
        if f in ("la", "lm"):
            return self.acc[0 if f == "la" else 1][k * self.E.B:(k + 1) * self.E.B]
        if f[:2] == "ys":
            return ys[int(f[2:])]
        return self.feat(f, st, av)

    def lscal(self, xs, ys, d, k, st, j0):
        a = self.acc[0][k * self.E.B:(k + 1) * self.E.B]
        v = st[j0] - st[j0 - 1]
        o = torch.zeros_like(d)
        return scalars(d, ys[k] - xs[k], xs[k], ys[k], ys[0] - xs[1], v, st[j0], a, o, o)[:, :NS]

    def correct(self, w, k, xs, ys, zprev, st, av):
        """raw output ys[k] of the lane with used input xs[k]; zprev = adopted value of that input"""
        H, x, y = self.a.H, xs[k], ys[k]
        key = H.get("key")
        if key is None:
            return y
        d = zprev - x
        if key.startswith("id"):
            c = float(key.split(":")[1]) * d
        else:
            m = self.a.hc.get(f"{w}.{k}")
            if m is None:
                return y
            c = torch.zeros_like(y)
            if "b" in m:
                s = ((self.lscal(xs, ys, d, k, st, self.a.starts[w]) - m["sm"]) / m["ss"]).clamp(-3, 3)
                self.bs = m["b"][0] + s @ m["b"][1:]
                c = c + self.bs[:, None] * orth(d, y - x)
            if m.get("feats"):
                r, n = 0., y.shape[1]
                for i, f in enumerate(m["feats"]):
                    r = r + (self.hfeat(f, xs, ys, d, k, st, av) - m["m"][i]) @ m["V"][i * n:(i + 1) * n]
                c = c + r @ m["U"] + m["mu"]
        if H.get("cap"):
            c = c * (float(H["cap"]) * (y - x).norm(dim=-1) / c.norm(dim=-1).clamp_min(EPS)).clamp(max=1)[:, None]
        z = y + float(H.get("gain", 1.)) * c
        return keepnorm(z, y) if H.get("nr") else z

    # ---------------------------------------------------------------- K, V
    def rot(self, k, pos, inv=False):
        """[L, B, nkv, hd] pre-RoPE change -> at position pos, with the rotary table of every layer (Dory has one per attention type)"""
        E, hd = self.E, self.E.hd
        if not hasattr(self, "rt"):
            ty = [w.get("type") for w in E.W[E.n_pre:E.n_pre + E.L]]
            self.rt = None if len(E.cs) == 1 else (sorted(E.cs), torch.tensor([sorted(E.cs).index(t) for t in ty], device=E.dev))
        if self.rt is None:
            cs = next(iter(E.cs.values()))
            c, s = cs[0][pos].float()[:, None], cs[1][pos].float()[:, None]
        else:
            c, s = (torch.stack([E.cs[t][i][pos].float() for t in self.rt[0]])[self.rt[1]][:, :, None] for i in (0, 1))
        r = torch.stack([-k[..., 1::2], k[..., ::2]], -1).flatten(-2) if E.mode == 1 else torch.cat([-k[..., hd // 2:], k[..., :hd // 2]], -1)
        return k * c + (-1 if inv else 1) * r * s

    def add_kv(self, dep, dK, dV):
        """[L,B,nkv,hd] onto the entries this token wrote at depth dep"""
        E = self.E
        b = E.bidx[dep]
        for bank, t in ((E.Kb, dK), (E.Vb, dV)):
            if t is not None:
                bank[:, b][:, self.ar, :, self.pos] += t.transpose(0, 1).to(E.dtype)

    def pre_kv(self, h, e):
        """K, V [L,N,nkv,hd] (before RoPE) that every core layer makes of a loop input h [N,H] arriving at it unchanged: norm + projection only, no attention, no MLP"""
        E = self.E
        if not hasattr(self, "kvw"):
            o, n = slice(E.nh * E.hd, (E.nh + 2 * E.nkv) * E.hd), slice(E.n_pre, E.n_pre + E.L)
            self.kvw = torch.stack([m["qkv"][:, o] if m["n1"] is None else m["qkv"][:, o] * m["n1"][:, None] for m in E.W[n]])
            b = [m.get("bias") for m in E.W[n]]
            self.kvb = None if b[0] is None else torch.stack([t.view(2, -1)[1] for t in b]).view(E.L, 1, E.nkv, E.hd).float()
        h = h.to(E.dtype)
        if E.fam == "huginn":
            h = torch.cat([h, e], -1) @ E.adapt_w()
        if E.fam == "dory":
            x = E.l2(E.l2(h) + e)
        else:
            x = h.float()
            x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)).to(E.dtype)
        k, v = (x[None] @ self.kvw).float().view(E.L, -1, 2, E.nkv, E.hd).unbind(2)
        if self.kvb is not None:
            k = k + self.kvb
        return (k / k.norm(dim=-1, keepdim=True).clamp_min(1e-12) if E.fam == "dory" else k), v

    def proj_fix(self, dep, z, x, g, first=True):
        E, B = self.E, self.E.B
        k, v = self.pre_kv(torch.cat([z, x]), None if self.e is None else self.e.repeat(2, 1))
        dK, dV = g * (k[:, :B] - k[:, B:]), g * (v[:, :B] - v[:, B:])
        if first:                                                  # exact at the first core layer
            b = E.bidx[dep]
            for bank, t in ((E.Kb, self.rot(k[:, :B], self.pos)), (E.Vb, v[:, :B])):
                bank[0, b][self.ar, :, self.pos] = t[0].to(E.dtype)
            dK[0], dV[0] = 0, 0
        self.add_kv(dep, self.rot(dK, self.pos), dV)

    def fix_kv(self, w, k, dep, xs, ys, z, st, av):
        """K, V of depth dep were made from xs[k]; the adopted input is z[k]"""
        nm, r = self.a.krule(dep)
        if r is None:
            return
        E, B, d = self.E, self.E.B, z[k] - xs[k]
        if r[0] == "proj":
            return self.proj_fix(dep, z[k], xs[k], float(r[1]))
        c = self.a.kc[nm]
        m = c[str(dep)] if str(dep) in c else c[f"{w}.{k}"]
        p, n = 0., E.H
        for i, f in enumerate(m["feats"]):
            p = p + (self.hfeat(f, xs, ys, d, k, st, av) - m["m"][i]) @ m["V"][i * n:(i + 1) * n]
        t = [None if g == 0 else g * (torch.einsum("br,lrc->lbc", p, m[u]) + m[b][:, None]).view(E.L, B, E.nkv, E.hd) for g, u, b in ((float(r[2]), "UK", "bK"), (float(r[3]), "UV", "bV"))]
        self.add_kv(dep, None if t[0] is None else self.rot(t[0], self.pos), t[1])

    # ---------------------------------------------------------------- one token
    def step(self):
        E, a, B, pos, ours = self.E, self.a, self.E.B, self.pos, self.a.method == "ours"
        p32 = pos.to(torch.int32)
        h, e = E.head_call(self.tok, p32)
        self.e = e
        if E.fam == "huginn":
            h = E.s0[self.ar, pos]
        if self.teach is not None:                                 # offline: Full on this arm's own history; the arm overwrites its K/V afterwards
            q = [h.float()]
            for d in range(E.D):
                q.append(E.lanes_call((d,), q[-1].to(E.dtype), p32, e).float())
            self.teach(q)
        st, carry, obs = {0: h.float()}, {}, {}
        if self.hist and self.HF is not None:
            self.kvf = self.kv_sum()
        for w, (W, S) in enumerate(a.wins):
            j0 = a.starts[w]
            known = {**st, **carry}
            xs = []
            while len(xs) < W and j0 + len(xs) in known:
                xs.append(known[j0 + len(xs)])
            av, n = j0 + len(xs) - 1, W - len(xs)
            if n:
                xs = xs + (self.predict(w, known, av, n) if ours and a.P else [known[av]] * n)
                if self.edit is not None:
                    xs = self.edit("P", w, xs)
            acc = tuple(torch.zeros(W * B, E.H, device=E.dev) for _ in range(2)) if a.need_acc and W > 1 else None
            taps = {l: None for l in a.tapl} if w == 0 and a.tapl else None
            ys = list(E.lanes_call(tuple(range(j0, j0 + W)), torch.cat([x.to(E.dtype) for x in xs]), p32.repeat(W), None if e is None else e.repeat(W, 1), acc=acc, tap=taps).float().view(W, B, E.H).unbind(0))
            self.acc = acc
            if taps is not None:
                self.taps = taps
            z = [xs[0], ys[0]]
            for k in range(1, W):
                zk = self.correct(w, k, xs, ys, z[k] if a.H.get("chain", 1) else ys[k - 1], known, av) if ours else ys[k]
                if self.edit is not None:
                    zk = self.edit("H", (w, k), zk)
                z.append(zk)
            if n and ours:
                obs[w] = (known, av, n, ys, j0)
            if self.log is not None:
                self.log.append(dict(w=w, j0=j0, W=W, S=S, av=av, new=n, known=known, xs=xs, ys=ys, z=z, acc=acc, J=getattr(self, "J", None) if n else None))
            if ours and a.K:
                for k in range(1, S):                              # depths this window makes final; a carried depth is evaluated again by the next window
                    self.fix_kv(w, k, j0 + k, xs, ys, z, known, av)
            for k in range(1, S + 1):
                st[j0 + k] = z[k]
            keep = not ours or a.P.get("carry", 1)
            carry = {j0 + k: z[k] for k in range(S + 1, W + 1)} if keep else {}
            last = z[W]
        fin = last if a.method == "naive_parallel" else st[a.starts[-1] + a.wins[-1][1]]
        self.fin_state, self.st = fin, st
        lg = self.lg = E.m.lm_head(E.tail_call(fin.to(E.dtype), p32))
        if self.tap is not None:
            self.tap(dict(st=st, lg=lg))
        self.flush()
        if self.hist:                                              # written after the output of this token is fixed
            self.remember(obs)
        if self.pm:
            self.mem.copy_(torch.where(self.act[None, :, None], torch.stack([st[j] for j in range(E.D + 1)]), self.mem))
        cand = lg.argmax(-1) if self.force is None else self.force
        self.steps += self.act
        self.pos += self.act
        q = self.pos.clamp(max=E.T - 1)
        self.out[self.ar, q] = torch.where(self.act, cand, self.out[self.ar, q])
        if self.force is None:
            self.fin.copy_(torch.where(self.act & self.stop[cand], 1, torch.where(self.act & (self.pos - self.plen + 1 >= self.lim), 2, self.fin)))
        self.tok.copy_(torch.where(self.act, cand, self.tok))
        if self.force is None:
            self.act.copy_(self.fin == 0)

    def flush(self):
        """K, V corrections that were put off to the end of the token (lf_v16_fast); here they were made at once"""

    def kv_sum(self):
        """fixed random projection of the previous token's V difference between depths 2 and 1"""
        E, p = self.E, (self.pos - 1).clamp_min(0)
        d = (E.Vb[:, E.bidx[2]][:, self.ar, :, p] - E.Vb[:, E.bidx[1]][:, self.ar, :, p]).float()
        return d.reshape(E.B, -1) @ self.kvP

    def remember(self, obs):
        i = (self.hptr % self.M)
        good = self.act
        for w in self.wh:
            known, av, n, ys, j0 = obs[w]
            v, b = known[av] - known[av - 1], known[av]
            D = torch.stack([ys[av - j0 + k] for k in range(n)], 1) - b[:, None]      # observed: h(av+1) - b, raw y(av+2) - b, ..
            good = good & (v.norm(dim=-1) > 0)
            self.HV[w][self.ar, i] = torch.where(good[:, None], v.to(self.HV[w].dtype), self.HV[w][self.ar, i])
            self.HW[w][self.ar, i] = torch.where(good[:, None, None], D.to(self.HW[w].dtype), self.HW[w][self.ar, i])
            if self.HF is not None:
                self.HF[w][self.ar, i] = torch.where(good[:, None], self.kvf, self.HF[w][self.ar, i])
        self.hok[self.ar, i] = self.hok[self.ar, i] | good
        self.hptr += good

    def state(self):
        o = [self.tok, self.pos, self.act, self.fin, self.out, self.steps]
        if self.pm:
            o.append(self.mem)
        if self.hist:
            o += [*self.HV.values(), *self.HW.values(), self.hok, self.hptr] + (list(self.HF.values()) if self.HF is not None else [])
        return o

    def capture(self):
        S = torch.cuda.Stream()
        sv = [t.clone() for t in self.state()]
        S.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(S):
            self.step(), self.step()
        torch.cuda.current_stream().wait_stream(S)
        for t, s in zip(self.state(), sv):
            t.copy_(s)
        c0 = (self.E.calls, self.E.lane_n)
        G = torch.cuda.CUDAGraph()
        with torch.cuda.graph(G):
            self.step()
        assert (self.E.calls - c0[0], self.E.lane_n - c0[1]) == (self.a.calls, self.a.lanes), "backbone calls differ from the schedule"
        return G


def baselines(prof):
    """the three reference methods of a plan profile"""
    D, w = prof["depth"], prof["windows"]
    return dict(full_depth=dict(method="full_depth", wins=[[1, 1]] * D), depth_reduction=dict(method="depth_reduction", wins=[[1, 1]] * len(w)),
                naive_parallel=dict(method="naive_parallel", wins=[[W, 1] for W, _ in w]))
