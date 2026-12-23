"""lf_v7 executor: full per-depth KV, real sliding windows with carried tails, oracle interventions
(docs/LF_V7_FULL_KV_SLIDING_ORACLES_RER.md).

Every arm runs on a PhysEngine4 with the identity depth -> bank map. One round = ONE grouped backbone call over the
contiguous depths a..a+W-1. A round is (a, W, S): all W outputs are computed, Z[a+1..a+S] are committed and the tail
Z[a+S+1..a+W] is CARRIED: it is the input of the next window at those depths (V4's Rig4.run re-initialised it).

Arm grammar   name=<sched>|<corr>|<pred>[|<mods>][@<hist>]
  sched  O13 O23 O33 O122 O121 | path:i,j,.. | w<W>s<S> ([0] first, then windows until D) | seg:a.W.S,a.W.S,..
  corr   any lf_v2 CorrSpec string (jac, ret, ret.d3, lin, ..), or a diagnostic operator (extra F calls, never deployable):
         T  exact response A_i(d) := F_i(x+d) - F_i(x);  Tu  direction of T, size of A;  Tm  direction of A, size of T
  pred   c (h_a) | cl (last available state) | lin (h_a + k v_a) | geo (h_a + sum g^m v_a, g = .5), v_a = h_a - h_{a-1};
         constant when a = 0 (no previous update)
  mods   comma list: cold (drop the carried tail at every shift) | kf<i> (commit the FIRST evaluation's K/V of depth i) |
         mix<w> (Huginn start w s0 + (1-w) previous token's final state) |
         od<js> om<js> ob<js>  oracle direction / magnitude / both of the PREDICTED states at depths js (e.g. od23; odA = every predicted depth)
  hist   own (default) | nat (native K/V of all past tokens) | fork:<arm> (history of that arm; nothing is written)
The oracle target h* is the sequential run from the same h0 under the SAME history as the arm.
"""
from __future__ import annotations

import hashlib
import json
import re

import torch

from . import corrop_v3 as V
from . import lf_v2_kv as LK
from .lf_v4_rig import Rig4

EPS = 1e-30
NAMED = {"O13": [(0, 1, 1), (1, 3, 3)], "O23": [(0, 2, 1), (1, 3, 3)], "O33": [(0, 3, 1), (1, 3, 3)],
         "O122": [(0, 1, 1), (1, 2, 1), (2, 2, 2)], "O121": [(0, 1, 1), (1, 2, 2), (3, 1, 1)]}


def expand7(s, D):
    """-> list of rounds (a, W, S); every S = 1..W, the last round commits up to its end"""
    if s in NAMED:
        assert D == 4, s
        return list(NAMED[s])
    if s.startswith("path:"):
        dep = [int(t) for t in s[5:].split(",")]
        assert dep == sorted(set(dep)) and dep[-1] < D, s
        return [(d, 1, 1) for d in dep]
    if s.startswith("seg:"):
        return [tuple(int(v) for v in t.split(".")) for t in s[4:].split(",")]
    m = re.fullmatch(r"w(\d+)s(\d+)", s)
    assert m, s
    W, S = int(m[1]), int(m[2])
    assert 1 <= S <= W
    out, a = [(0, 1, 1)], 1
    while a < D:
        w = min(W, D - a)
        out.append((a, w, w if a + w == D else S))
        a += out[-1][2]
    return out


class Arm7:
    def __init__(self, s, D):
        self.raw = s
        self.name, _, body = s.partition("=")
        body, _, h = body.partition("@")
        p = (body.split("|") + [""] * 4)[:4]
        self.sched, self.corr, self.pred = p[0], p[1] or "jac", p[2] or "c"
        self.segs = expand7(self.sched, D)
        self.path = self.sched.startswith("path:")
        for (a, W, S), nx in zip(self.segs, self.segs[1:] + [None]):
            assert 1 <= S <= W and a + W <= D, s
            assert self.path or nx is None or nx[0] == a + S, f"{s}: gap or overlap in the committed prefix"
        assert self.path or self.segs[-1][0] + self.segs[-1][2] == D, s
        self.diag = self.corr in ("T", "Tu", "Tm")
        self.cs = LK.CorrSpec("ret" if self.diag else self.corr)
        assert self.pred in ("c", "cl", "lin", "geo"), s
        self.cold, self.kf, self.mix, self.orc = False, set(), None, {}
        for m in [t for t in p[3].split(",") if t]:
            if m == "cold":
                self.cold = True
            elif m.startswith("kf"):
                self.kf.add(int(m[2:]))
            elif m.startswith("mix"):
                self.mix = float(m[3:])
            else:
                assert m[:2] in ("od", "om", "ob"), s
                self.orc.update({c: m[1] for c in (range(1, D) if m[2:] == "A" else map(int, m[2:]))})
        assert not self.orc or self.pred != "c", "direction/magnitude need a nonzero predicted update"
        self.hist, self.base = "own", None
        if h == "nat":
            self.hist = "nat"
        elif h.startswith("fork:"):
            self.hist, self.base = "fork", h[5:]
        else:
            assert h in ("", "own"), s
        self.online = not (self.diag or self.orc or self.hist != "own")
        self.rounds, self.lanes = len(self.segs), sum(w for _, w, _ in self.segs)


def arm_id(arm, impl, dtype):
    """identity of one executed method; quality and latency rows may only be joined on equal ids"""
    src = open(__file__, "rb").read()
    return hashlib.sha256(json.dumps([arm.sched, arm.corr, arm.pred, arm.raw.partition("=")[2].partition("@")[0], impl, dtype]).encode()
                          + src).hexdigest()[:12]


def swap(b, p, h, kind):
    """replace the direction (d), the magnitude (m) or both (b) of p - b by those of h - b. -> state, zero-update mask"""
    if kind == "b":
        return h.clone(), torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
    dp, dh = p - b, h - b
    mp, mh = dp.norm(dim=-1, keepdim=True), dh.norm(dim=-1, keepdim=True)
    ref = 1e-6 * b.norm(dim=-1, keepdim=True)
    bad = (mp <= ref) | (mh <= ref)
    out = b + (mp / mh.clamp_min(EPS)) * dh if kind == "d" else b + (mh / mp.clamp_min(EPS)) * dp
    return torch.where(bad, p, out), bad[:, 0]


class Rig7(Rig4):
    """run7 is the only entry point; begin / group / readout are inherited (lf_v3_rig.Rig3)"""

    def __init__(self, E, arm, ret=None):
        self.E, self.arm, self.ret = E, arm, ret
        self.D, self.L, self.fam, self.H = E.D, E.L, E.fam, E.H
        self.arms, self.A, self.Bd = [arm], 1, E.B
        self.prof, self._lx, self.tr = {}, None, None
        self.nF = self.nF_oracle = self.lane_evals = 0
        self.prevf = None   # this arm's final state of the previous token
        self.trace = None   # list sink: provenance of every lane input
        self._cache = {}

    # ---------------------------------------------------------------- diagnostics that must not leave K/V behind
    def _keep(self):
        return self.E.Ks.clone(), self.E.Vs.clone()

    def _put(self, s):
        self.E.Ks.copy_(s[0])
        self.E.Vs.copy_(s[1])

    def teacher(self, h0, e, pos, kmax):
        """h*[0..D]: exact sequential run under this arm's history (scratch restored)"""
        s = self._keep()
        hs = self.seq_from(h0, 0, self.D, e, pos, kmax)
        self.teacher_kv = self._keep()
        self._put(s)
        return hs

    def F_diag(self, i, x, e, pos, kmax):
        s = self._keep()
        y = self.group(i, x[None], e, pos, kmax, oracle=True)[0]
        self._put(s)
        return y

    # ---------------------------------------------------------------- correction
    def coef(self, a):
        if not self.arm.cs.prior:
            return None, None
        return self.ret["anchors"].get(a, self.ret["fallback"])

    def correct(self, X, Y, a, W, ps, si, e, pos, kmax):
        """-> Xn [W+1,B,H] with Xn[1:] = Y + A(d). ps [W,B,H] previous-round steps by ABSOLUTE depth or None"""
        arm, cs = self.arm, self.arm.cs
        if not arm.diag:
            if W == 1 or not cs.on(si, 0):
                return torch.cat([X[:1], Y])
            al, M = self.coef(a)
            return LK.aform_update(X, Y, a, ps, al, M, cs)
        al, M = self.coef(a)
        Eb = LK._basis(Y - X[:W], Y - X[1:], X[:W], ps)
        Xn = [X[0], Y[0]]
        for j in range(1, W):
            d = Xn[j] - X[j]
            c = torch.einsum("nm,mb->nb", M[a + j].to(d), (Eb[:, j] * d[None]).sum(-1))
            Ad = V.retract(Y[j] + al[a + j].to(d) * d + torch.einsum("mbh,mb->bh", Eb[:, j], c), Y[j]) - Y[j]
            T = self.F_diag(a + j, Xn[j], e, pos, kmax) - Y[j]
            if arm.corr == "T":
                U = T
            else:
                u, m = (T, Ad) if arm.corr == "Tu" else (Ad, T)
                U = u * (m.norm(dim=-1, keepdim=True) / u.norm(dim=-1, keepdim=True).clamp_min(EPS))
            Xn.append(Y[j] + U)
            self.cerr.append((a + j, (Ad - T).norm(dim=-1) / T.norm(dim=-1).clamp_min(EPS),
                              (Ad * T).sum(-1) / (Ad.norm(dim=-1) * T.norm(dim=-1)).clamp_min(EPS)))
        return torch.stack(Xn)

    # ---------------------------------------------------------------- one token
    def run7(self, h0, e, pos, kmax, teacher=None):
        """-> final, xc [D+1,B,H] committed states, pin {depth: predicted input}. teacher: h* or None (computed if needed)"""
        arm, D = self.arm, self.D
        if arm.mix is not None and self.prevf is not None:
            h0 = arm.mix * h0 + (1 - arm.mix) * self.prevf
        self.cerr, self.bad = [], {}
        if arm.orc and teacher is None:
            teacher = self.teacher(h0, e, pos, kmax)
        com = {0: h0}          # committed states by depth
        tail, src = {}, {}     # carried states and their source round
        step, first, seen = {}, {}, set()
        pin, cur = {}, 0
        for si, (a, W, S) in enumerate(self.arm.segs):
            for i in range(cur + 1, a + 1):   # skipped depths (selected-depth paths) carry the state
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
                if arm.pred == "cl" and tail:
                    p = tail[max(t for t in tail if t < i)] if any(t < i for t in tail) else b
                elif arm.pred in ("lin", "geo") and v is not None:
                    p = b + (float(k) if arm.pred == "lin" else sum(0.5 ** m for m in range(1, k + 1))) * v
                else:
                    p = b
                if i in arm.orc and i < a + W:
                    p, self.bad[i] = swap(b, p, teacher[i], arm.orc[i])
                X.append(p)
                prov.append((f"pred {arm.pred}{'*' + arm.orc[i] if i in arm.orc else ''}", i))
                if i < a + W:
                    pin[i] = p
            X = torch.stack(X)
            Y = self.group(a, X[:W], e, pos, kmax)
            for i in range(a, a + W):
                if i in arm.kf and i not in first:
                    first[i] = (self.E.Ks[:, i].clone(), self.E.Vs[:, i].clone())
            ps = None
            if any(a + j in step for j in range(W)):
                ps = torch.stack([step.get(a + j, torch.zeros_like(b)) for j in range(W)])
            Z = self.correct(X, Y, a, W, ps, si, e, pos, kmax)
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
        for i, (k_, v_) in first.items():
            self.E.Ks[:, i] = k_
            self.E.Vs[:, i] = v_
        self.prevf = com[D]
        return {"final": com[D], "xc": torch.stack([com[i] for i in range(D + 1)]), "pin": pin}
