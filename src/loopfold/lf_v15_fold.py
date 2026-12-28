"""lf_v15 decode rules on the fused engine, written for speed: a token step is a fixed program over GPU tensors (one CUDA graph for every token).

An arm is a dict (configs/lf_v15/arms.json):
  path   depths that are evaluated for a token, e.g. [0,1,2,3] (Full), [0,1,3]
  wins   calls: [[j0, W, S], ..]  lanes = path[j0 : j0+W], the first S outputs are committed, the others are carried to the next call. Default: one lane per call (sequential)
  delay  1: the first call also carries the LAST depth of the PREVIOUS token at that token's last adopted input; its K/V replace the ones made from a predicted input before anyone reads them
         2: the same lane sits in the last call, next to the current token's last-depth lane: both tokens of that bank share one pass over its keys
         3: like 1, for a first call that also holds the current token's last depth: the extra lane writes its K/V before the reads (more memory traffic than 2, fewer kernels: faster at small batch)
  ver    1: that lane's output is the exact output of the sequential path for the previous token. If its greedy token differs from the emitted one, the step is discarded and
            repeated with the right token (only legal when every input except the last lane's is exact: last window W = 2, all others 1). Output = greedy output of the sequential path
  pipe   1: one call per token. Lanes: path[0] of the current token t, path[j] of token t - j on its exact input (j = 1 .. n - 1), and a draft lane: path[-1] of token t on a predicted input.
         The exact last lane gives the path's own greedy token for position t - n + 2; it is final. If the draft fed there was another one, decoding goes back to that position (n - 1 steps lost).
         Output = greedy output of the sequential path; P only changes how often drafts are right. n = 2 is ver + delay 3
  P      copy | ex:<g> (damped extrapolation b + sum g^t v) | <coefficient key>   inputs of lanes whose predecessor has not finished       H  0 | id:<g> | <coefficient key>   output += A(z - x), z the adopted, x the used input
  K      0 | <g>  one-lane K/V delta for stale lanes (projection of g (z - x))               mix  Huginn: h0 = mix s0 + (1 - mix) previous token's final state
Nothing here reads a reference trajectory; coefficients are closed-form ridge fits on other documents (scripts/lf_v15_fit.py)."""
from __future__ import annotations

import hashlib
import json
import os

import torch

COEF = os.path.join(os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")), "lf_v15/coef")
_C = {}
SRC = b"".join(open(os.path.join(os.path.dirname(__file__), f), "rb").read() for f in ("lf_v15_fold.py", "lf_v15_engine.py", "kernels/lf_v15_kernels.py"))  # the code this process runs


def coef(model, key):
    if (model, key) not in _C:
        f = f"{COEF}/{model}/{key}.pt"
        d = torch.load(f, map_location="cuda", weights_only=True)
        _C[(model, key)] = (d, hashlib.sha256(open(f, "rb").read()).hexdigest())
    return _C[(model, key)]


class Arm15:
    def __init__(self, name, c, model, D):
        c = dict(c)
        self.name, self.c, self.model = name, c, model
        self.path = list(c.pop("path", range(D)))
        n = self.n = len(self.path)
        self.wins = [tuple(w) for w in c.pop("wins", [[j, 1, 1] for j in range(n)])]
        self.delay, self.ver = int(c.pop("delay", 0)), bool(c.pop("ver", 0))
        self.pipe = bool(c.pop("pipe", 0))
        self.P, self.H, self.K, self.mix, self.keep = c.pop("P", "copy"), c.pop("H", "0"), float(c.pop("K", 0)), c.pop("mix", None), c.pop("keep", None)
        assert not c, c
        cur = 0
        for j, W, S in self.wins:
            assert j == cur and 1 <= S <= W and j + W <= n, (name, self.wins)
            cur = j + S
        assert cur == n, name
        if self.ver:
            assert self.delay and self.wins[-1][1] == 2 and all(w[1] == 1 for w in self.wins[:-1]), name
        assert not (self.delay and self.mix is not None), "the next token's start needs the finished previous token"
        self.calls, self.lanes = len(self.wins), sum(w[1] for w in self.wins) + bool(self.delay)
        self.lag = int(self.ver)                                   # steps after which the exact distribution of a position is known
        if self.pipe:
            assert n >= 2 and not (self.delay or self.ver or self.mix is not None or self.K) and self.H == "0", name
            self.wins, self.calls, self.lanes, self.ver, self.lag = [(0, n, n)], 1, n + 1, True, n - 1
        self.ex = float(self.P[3:]) if self.P.startswith("ex:") else 0.0
        self.cp = None if self.P == "copy" or self.ex else coef(model, self.P)[0]
        self.ch = None if self.H == "0" or self.H.startswith("id") else coef(model, self.H)[0]
        self.sha = [coef(model, k)[1] for k in (self.P, self.H) if (model, k) in _C]

    def id(self):
        return hashlib.sha256((json.dumps([self.path, self.wins, self.delay, self.ver, self.P, self.H, self.K, self.mix, self.sha, self.pipe]) + self.model).encode() + SRC).hexdigest()[:12]

    def banks(self, D):
        """bank map: only depths on the path keep a bank"""
        return [d if d in self.path else self.path[0] for d in range(D)]


class Dec15:
    """state of B requests + step(): one captured program"""

    def __init__(self, E, arm):
        self.E, self.a, B, H = E, arm, E.B, E.H
        z = lambda *s, t=torch.long: torch.zeros(*s, dtype=t, device=E.dev)  # noqa: E731
        self.tok, self.pos, self.plen, self.lim = z(B), z(B), z(B), z(B)
        self.act, self.fin = z(B, t=torch.bool), z(B)
        self.out = z(B, E.T)
        self.hp = z(B, H, t=E.dtype)                               # input of the last depth, previous token
        self.mem = z(arm.n + 1, B, H, t=torch.float32)            # states of the previous token along the path
        self.miss, self.steps = z(B), z(B)
        self.ar = torch.arange(B, device=E.dev)
        self.force = None                                          # teacher forcing: next ids [B]
        self.ref = None                                            # replay: token table [B,T] fed whatever the arm predicts; a verified arm still pays for its own wrong drafts
        self.dc = z(B)
        self.tap = None
        self.teach = None                                          # offline only: callable(states of the sequential path on this arm's own history, before the arm runs)
        self.log = None                                            # offline only: list of (window, phi or None, known states, inputs, raw outputs, adopted)
        if E.fam != "ouro":
            self.ep = z(B, H, t=E.dtype)                           # injected stream of the previous token
        ids = E.m.config.vocab_size
        self.stop = torch.zeros(ids + 1, dtype=torch.bool, device=E.dev)
        if arm.pipe:
            assert E.fam == "ouro", "pipe: Ouro only"
            self.X = z(arm.n + 1, B, E.T, H, t=E.dtype)            # by position: 0 embedding, j input of path[j], n output of the draft lane
            self.vf = z(B)                                         # last position whose token is final

    def stops(self, s):
        self.stop[torch.tensor(s, device=self.E.dev)] = True

    def begin(self, b, ids, lim, seed=0):
        """Full prefill of row b, first token from it"""
        E, a, L = self.E, self.a, len(ids)
        E.set_s0(b, seed)
        cp = list(range(max(0, L - a.n), L)) if a.pipe else [L - 1]
        r = E.prefill(b, torch.tensor(ids), depth=E.D, capture_pos=cp)
        st, t = r["states"][:, -1], r["logits_last"].argmax()
        if a.pipe:
            self.X[:-1, b, cp[0]:L], self.X[-1, b, cp[0]:L], self.vf[b] = r["states"][a.path], r["states"][-1], L
        self.mem[:-1, b], self.mem[-1, b] = st[a.path].float(), st[-1].float()
        self.hp[b] = st[a.path[-1]]
        if E.fam != "ouro":
            self.ep[b] = r["e"][0]
        self.tok[b], self.pos[b], self.plen[b], self.lim[b], self.out[b, L] = t, L, L, lim, t
        self.miss[b] = self.steps[b] = 0
        stop = self.stop[t]
        self.fin[b] = torch.where(stop, 1, 2 if lim <= 1 else 0)
        self.act[b] = self.fin[b] == 0
        return r["logits_last"]

    # ---------------------------------------------------------------- predictor / corrector
    def predict(self, w, st, j0, av, K):
        """inputs av+1 .. av+K (path indices) from the states st known so far. phi = known states and the previous token's states"""
        a, b = self.a, st[av]
        if a.ex and av:
            v = b - st[av - 1]
            return [b + sum(a.ex ** t for t in range(1, k + 2)) * v for k in range(K)]
        if a.cp is None:
            return [b] * K
        c = a.cp["P"][str(w)]
        phi = torch.cat([self.feat(f, st, av) for f in c["feats"]], -1) - c["m"]
        d = ((phi @ c["V"]) @ c["U"] + c["mu"]).view(b.shape[0], -1, b.shape[1])
        nv = (b - st[av - 1]).norm(dim=-1) if av else None
        o = []
        for k in range(K):
            q = d[:, k]
            if nv is not None and c.get("cp") is not None:
                q = q * (c["cp"] * nv / q.norm(dim=-1).clamp_min(1e-9)).clamp(max=1)[:, None]
            p = b + q
            if c.get("nr"):                                        # the state of a depth lives on the output norm's sphere
                p = p * (b.norm(dim=-1) / p.norm(dim=-1).clamp_min(1e-9))[:, None]
            o.append(p)
        return o

    def feat(self, f, st, av):
        if f == "b":
            return st[av]
        if f[0] == "s":
            return st[int(f[1:])]
        if f[:2] == "pm":
            return self.mem[int(f[2:])]
        if f == "e":
            return self.e.float()
        raise ValueError(f)

    def correct(self, w, k, y, x, z):
        """output y of lane k of call w, used input x, adopted input z -> adopted output"""
        a = self.a
        if a.H == "0":
            return y
        d = z - x
        if a.ch is None:
            return y + float(a.H[3:]) * d
        c = a.ch["H"].get(f"{w}.{k}")
        if c is None:
            return y
        phi = torch.cat([dict(d=d, u=y - x, x=x, y=y)[f] for f in c["feats"]], -1)
        r = (phi - c["m"] if c.get("m") is not None else phi) @ c["V"]
        r = r @ c["U"] if c.get("U") is not None else r
        return y + (r + c["mu"] if c.get("mu") is not None else r)

    # ---------------------------------------------------------------- one token
    def step_pipe(self):
        E, a, B, n, pos, ar, X = self.E, self.a, self.E.B, self.a.n, self.pos, self.ar, self.X
        p32 = pos.to(torch.int32)
        at = lambda k: (pos - k).clamp_min(0)  # noqa: E731
        h, _ = E.head_call(self.tok, p32)
        ex = [X[j][ar, at(j)] for j in range(1, n)]                # exact inputs of the older tokens
        self.mem.copy_(torch.stack([X[0][ar, at(1)]] + ex + [X[n][ar, at(1)]]).float())   # newest states known when token t starts
        if self.teach is not None:
            q = [h.float()]
            for d in a.path:
                q.append(E.lanes_call((d,), q[-1].to(E.dtype), p32).float())
            self.teach(q)
        known = {0: h.float()}
        xd = self.predict(0, known, 0, 0, 1)[0]
        ys = E.lanes_call(tuple(a.path) + (a.path[-1],), torch.cat([h.to(E.dtype)] + ex + [xd.to(E.dtype)]), torch.cat([p32] + [at(j).to(torch.int32) for j in range(1, n)] + [p32]), put=(n - 1, n)).view(n + 1, B, E.H)
        if self.log is not None:
            self.log.append((0, 0, 2, 1, known, [known[0], xd], None, None))
        X[0][ar, pos] = h.to(E.dtype)
        for j in range(n - 1):
            X[j + 1][ar, at(j)] = torch.where((pos - j >= self.plen)[:, None], ys[j], X[j + 1][ar, at(j)])   # prompt positions keep the Full prefill's inputs
        X[n][ar, pos] = ys[n]
        self.lg = lg = E.m.lm_head(ys[n])
        if self.tap is not None:
            self.tap(dict(xl=ys[n - 1], lg=lg))
        self.steps += self.act
        if self.force is not None:
            self.pos += self.act
            self.tok.copy_(self.force)
            return
        cand, right, q = lg.argmax(-1), E.m.lm_head(ys[n - 1]).argmax(-1), at(n - 2)
        new = self.act & (q > self.vf)                             # after a repair the lanes first pass tokens that are final already
        old = self.out[ar, q]
        ok = ~new | (right == old)
        self.out[ar, q] = torch.where(new, right, old)
        self.vf.copy_(torch.where(new, q, self.vf))
        self.fin.copy_(torch.where(new & self.stop[right], 1, torch.where(new & (q - self.plen + 1 >= self.lim), 2, self.fin)))
        go, back = self.act & ok & (self.fin == 0), self.act & ~(ok & (self.fin == 0))
        nx = (pos + 1).clamp(max=E.T - 1)
        self.out[ar, nx] = torch.where(go, cand, self.out[ar, nx])
        self.miss += self.act & ~ok
        self.tok.copy_(torch.where(go, cand, torch.where(back, right, self.tok)))
        self.pos.copy_(torch.where(go, nx, torch.where(back, q, pos)))
        if self.ref is not None:
            self.tok.copy_(self.ref[ar, self.pos])
        self.act.copy_(self.fin == 0)

    def step(self):
        if self.a.pipe:
            return self.step_pipe()
        E, a, B, pos, tok = self.E, self.a, self.E.B, self.pos, self.tok
        p32 = pos.to(torch.int32)
        prev = (p32 - 1).clamp_min(0)
        h, e = E.head_call(tok, p32)
        self.e = e
        if E.fam == "huginn":
            h = E.s0[self.ar, pos]
            if a.mix is not None:
                h = a.mix * h.float() + (1 - a.mix) * self.mem[-1]
        if self.teach is not None:                                 # reads positions < pos, its own K/V at pos are overwritten by the arm below
            q = [h.float()]
            for d in a.path:
                q.append(E.lanes_call((d,), q[-1].to(E.dtype), p32, e).float())
            self.teach(q)
        st, carry, zl = {0: h.float()}, {}, None                    # committed states by path index; carried ones
        last_in = None
        for w, (j0, W, S) in enumerate(a.wins):
            known = {**st, **carry}
            xs = [known[j] for j in range(j0, j0 + W) if j in known]
            K = W - len(xs)
            if K:
                xs += self.predict(w, known, j0, j0 + len(xs) - 1, K)
            dl, pair = a.delay in (1, 3) and w == 0, a.delay == 2 and j0 + W == a.n
            dep, XX, P, ee = list(a.path[j0:j0 + W]), [x.to(E.dtype) for x in xs], [p32] * W, [e] * W
            if dl or pair:                                         # pair: right before the current token's last lane
                i = W if dl else W - 1
                dep.insert(i, a.path[-1]), XX.insert(i, self.hp), P.insert(i, prev), ee.insert(i, None if e is None else self.ep)
            assert a.delay != 1 or not dl or a.path[-1] not in a.path[j0:j0 + W], "use delay 2 or 3"
            put = (W, W + 1) if dl and a.delay == 3 else None
            ys = E.lanes_call(tuple(dep), torch.cat(XX), torch.cat(P), None if e is None else torch.cat(ee), put=put, pair=pair).float().view(-1, B, E.H)
            if dl or pair:
                zl, ys = ys[i], [ys[k] for k in range(len(dep)) if k != i]
            z = [xs[0], ys[0]]
            for k in range(1, W):
                z.append(self.correct(w, k, ys[k], xs[k], z[k]))
            if self.log is not None:
                self.log.append((w, j0, W, W - K, known, xs, ys, z))
            if a.K and W > 1:
                self.kv_delta(dep[1:W], xs[1:], z[1:W], p32, e)
            if j0 + W == a.n:
                last_in = z[W - 1]                                  # adopted input of the last depth
                self.raw = (xs[-1], ys[W - 1], z[W - 1])
            for k in range(1, S + 1):
                st[j0 + k] = z[k]
            carry = {j0 + k: z[k] for k in range(S + 1, W + 1)}
        fin = st[a.n]
        two = a.delay and E.fam != "ouro"
        if two:
            t = E.tail_call(torch.cat([zl, fin]), torch.cat([prev, p32]), 2)
            xl, x = t[:B], t[B:]
        else:
            x, xl = E.tail_call(fin.to(E.dtype), p32), (zl.to(E.dtype) if a.delay else None)
        lg = E.m.lm_head(x)
        self.lg = lg
        cand = lg.argmax(-1) if self.force is None else self.force
        if self.tap is not None:
            self.tap(dict(st=st, zl=zl, raw=self.raw, lg=lg, xl=xl))
        self.steps += self.act
        new = torch.stack([st[j] for j in range(a.n + 1)])
        if a.ver and self.ref is not None:
            right = E.m.lm_head(xl).argmax(-1)
            ok = right == self.dc
            go = ok & self.act
            self.miss += self.act & ~ok
            self.dc.copy_(torch.where(ok, cand, right))
            self.pos += go
            self.tok.copy_(self.ref[self.ar, self.pos])
            self.fin.copy_(torch.where(self.pos - self.plen >= self.lim, 2, self.fin))
            g = go[:, None]
            self.hp.copy_(torch.where(g, last_in.to(E.dtype), self.hp))
            self.mem.copy_(torch.where(g[None], new, self.mem))
            if e is not None:
                self.ep.copy_(torch.where(g, e, self.ep))
        elif a.ver and self.force is None:
            right = E.m.lm_head(xl).argmax(-1)
            ok = right == tok
            go = ok & self.act
            self.miss += self.act & ~ok
            self.out[self.ar, pos] = torch.where(self.act, right, self.out[self.ar, pos])
            full = pos - self.plen + 1 >= self.lim
            self.fin.copy_(torch.where(go & self.stop[tok], 1, torch.where(go & full, 2, self.fin)))
            self.tok.copy_(torch.where(go, cand, torch.where(self.act, right, tok)))
            self.pos += go & (self.fin == 0)                       # a finished request stays at its last token: the draft after it was never emitted
            g = go[:, None]
            self.hp.copy_(torch.where(g, last_in.to(E.dtype), self.hp))
            self.mem.copy_(torch.where(g[None], new, self.mem))
            if e is not None:
                self.ep.copy_(torch.where(g, e, self.ep))
        else:
            self.pos += self.act
            self.out[self.ar, self.pos.clamp(max=E.T - 1)] = torch.where(self.act, cand, self.out[self.ar, self.pos.clamp(max=E.T - 1)])
            full = self.pos - self.plen + 1 >= self.lim
            if self.ref is not None:
                self.fin.copy_(torch.where(self.pos - self.plen >= self.lim, 2, self.fin))
                self.tok.copy_(self.ref[self.ar, self.pos])
            else:
                self.fin.copy_(torch.where(self.act & self.stop[cand], 1, torch.where(self.act & full, 2, self.fin)))
                self.tok.copy_(torch.where(self.act, cand, tok))
            self.hp.copy_(last_in.to(E.dtype) if last_in is not None else self.hp)
            self.mem.copy_(new)
            if e is not None and a.delay:
                self.ep.copy_(e)
        self.act.copy_(self.fin == 0)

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

    def state(self):
        return [self.tok, self.pos, self.act, self.fin, self.out, self.hp, self.mem, self.miss, self.steps, self.dc] + ([self.ep] if hasattr(self, "ep") else []) + ([self.vf] if self.a.pipe else [])

    def kv_delta(self, deps, xs, zs, pos, e):
        """K, V of the stale lanes += projection of the input change at every layer (all layers see the change that enters the loop)"""
        E, B, g = self.E, self.E.B, self.a.K
        d = torch.cat([z - x for x, z in zip(xs, zs)]) * g
        if E.fam == "huginn":
            d = d @ E.adapt_w()[:E.H].float()
        n, hd, nh, nkv, ar = len(deps), E.hd, E.nh, E.nkv, self.ar
        c, s = next(iter(E.cs.values()))
        c, s = c[pos.long()].float()[None, :, None], s[pos.long()].float()[None, :, None]
        for l, w in enumerate(E.W[E.n_pre:E.n_pre + E.L]):
            q = (d.to(E.dtype) @ w["qkv"][:, nh * hd:(nh + 2 * nkv) * hd]).view(n, B, 2, nkv, hd).float()
            k, v = q[:, :, 0], q[:, :, 1]
            r = torch.stack([-k[..., 1::2], k[..., ::2]], -1).flatten(-2) if E.mode == 1 else torch.cat([-k[..., hd // 2:], k[..., :hd // 2]], -1)
            k = k * c + r * s
            for i, dep in enumerate(deps):
                b = E.bidx[dep]
                E.Kb[l, b, ar, :, pos.long()] += k[i].to(E.dtype)
                E.Vb[l, b, ar, :, pos.long()] += v[i].to(E.dtype)
