"""lf_v3 rollout rig on the PHYSICAL shared-KV engine (lf_v3_engine.PhysEngine): one static schedule, one KV map, rows =
arms x documents (arm-major). Every arm owns its own cache (own-cache teacher forcing), the native full engine and the
native same-map engine (exact sequential F under the same map) are references only.

Arm grammar  'name=<corr>[|<hid>][|<kv>]'
  corr  jac                    cold constant lanes, Jacobi (under a shared map this is EXACTLY a sequential path, see below)
        ret | lin              strongest old in-loop operators (corrop-v3 prior, retraction / linear), A-form
        T[.w<i,..>][.k<i,..>]  ORACLE exact continuation from the actual anchor (extra sequential F calls), optionally
                               only in some windows / rounds (closed-loop headroom, C1)
        and[.m<m>][.s<d>][.b<beta>][.c<cap>]   C4 Anderson mixing of the token's own measured responses (no extra F):
              after every window, with the last m committed (input x_i, output f_i = F(x_i)) pairs of this token (from
              depth d on), the next anchor is sum a_i (beta f_i + (1 - beta) x_i), a = argmin ||sum a_i (f_i - x_i)||
              s.t. sum a = 1; ||x_new - f_last|| <= cap ||f_last - x_last||  [m3 s1 b1 c2]
        ps.<pred>.<corr>[.g<gamma>][.b<beta>][.r<ridge>][.cl<cap>]   C4 informative lanes:
              pred  c     constant (cold) lane inputs
                    ext   lane j <- anchor + sum_{m=1..j} beta^m u, u = F(x) - x measured at the previous window's last
                          committed lane input in its last round (a real one-step response; none in the first window) [beta 1]
                    pt    lane j <- anchor + (x^{t-1}_{a+j} - x^{t-1}_a): the previous token's committed increments at
                          the same depths (bounded retained state, D x H per row)
                    pw    lane j <- x^{t-1}_{a+j}: warm start from the previous token's committed state at the same depth
                    pf    lane j <- x^{t-1}_D: warm start from the previous token's final state (H per row)
              mods  .first   predictor only in the first window (later windows cold)
              corr  jac   Jacobi
                    sec   measured-response A-form: A_j(d) = B c + gamma (d - V c), V / B = input / output differences of
                          the lanes evaluated in this and the previous round that read the SAME bank (same F, same
                          history, same token), centred at lane j, c = ridge LS of d in span(V), ||A d|| <= cap ||d|| [gamma 0, cap 1]
  hid   none | hm:<key>[.ret]  lf_v2 commit-time hidden corrector (profile 'hid'), the old Ouro baseline
  kv    map | lx:<key>         map commit (scratch of the source depth) | Huginn last bank + final-state projection

Under a map where the lanes of a window read one bank, F is ONE function inside the window: with constant lanes and Jacobi,
round k makes the first k lanes exact and every later lane equal to F^k(anchor) -> a K-round window commits F^K(anchor)
(the serial path of K loops). Lane diversity (a predictor) is what makes extra lanes informative.
"""
from __future__ import annotations

import re

import torch

from . import corrop_v3 as V
from . import lf_v2_kv as LK
from .engine import Ctx

EPS = 1e-30


class Arm3:
    def __init__(self, s):
        self.name, _, body = s.partition("=")
        p = (body.split("|") + ["", ""])[:3]
        self.corr, self.hid, self.kv = p[0] or "jac", p[1] or "none", p[2] or "map"
        c = re.split(r"\.(?=[A-Za-z])", self.corr)
        self.base = c[0]
        self.oracle = self.base == "T"
        self.wins = self.rounds = None
        self.pred, self.cm, self.gamma, self.beta, self.ridge, self.cap = "c", "jac", 0.0, 1.0, 1e-4, 1.0
        self.first_only = False
        self.cs = None
        if self.base in ("ret", "lin"):
            self.cs = LK.CorrSpec(self.corr)
        elif self.base == "T":
            for m in c[1:]:
                if m[0] == "w":
                    self.wins = {int(x) for x in m[1:].split(",")}
                elif m[0] == "k":
                    self.rounds = {int(x) for x in m[1:].split(",")}
        elif self.base == "ps":
            self.pred, self.cm = c[1], c[2]
            for m in c[3:]:
                if m == "first":
                    self.first_only = True
                    continue
                if m.startswith("cl"):
                    self.cap = float(m[2:])
                    continue
                v = float(m[1:].replace("m", "-"))
                if m[0] == "g":
                    self.gamma = v
                elif m[0] == "b":
                    self.beta = v
                elif m[0] == "r":
                    self.ridge = v
            assert self.pred in ("c", "ext", "pt", "pw", "pf") and self.cm in ("jac", "sec"), s
        elif self.base == "and":
            self.am, self.astart, self.abeta, self.aridge, self.acap = 3, 1, 1.0, 1e-6, 2.0
            for m in c[1:]:
                v = float(m[1:])
                if m[0] == "m":
                    self.am = int(v)
                elif m[0] == "s":
                    self.astart = int(v)
                elif m[0] == "b":
                    self.abeta = v
                elif m[0] == "c":
                    self.acap = v
        else:
            assert self.base == "jac", s
        self.hkey, self.hret = None, False
        if self.hid != "none":
            hh = self.hid.split(".")
            assert hh[0].startswith("hm:"), s
            self.hkey, self.hret = hh[0][3:], "ret" in hh[1:]
        self.lx = self.kv[3:] if self.kv.startswith("lx:") else None
        assert self.kv == "map" or self.lx, s


def expand(body, D):
    return LK.expand(body, D)


def sec_aform(X, Y, Xp, Yp, bank, gamma, ridge, act=None, cap=1.0):
    """measured-response A-form for one window. X [W+1,R,H] inputs (X[0] = anchor), Y [W,R,H] outputs of this round,
    Xp/Yp the previous round's (or None). bank [W] (python list) bank index of every lane: only lanes that read the same
    bank are secant partners (same F, same history, same token). Index sets are static python, so the op is CUDA-graph
    safe (no host sync). -> new inputs Xn [W+1,R,H], AD [W,R,H]"""
    W = Y.shape[0]
    PX = [X[m] for m in range(W)] + ([Xp[m] for m in range(W)] if Xp is not None else [])
    PY = [Y[m] for m in range(W)] + ([Yp[m] for m in range(W)] if Yp is not None else [])
    pb = list(bank) * (2 if Xp is not None else 1)
    Xn = X.clone()
    AD = torch.zeros_like(Y)
    Xn[1] = Y[0]
    d = (Y[0] - X[1]).float()
    for j in range(1, W):
        same = [m for m in range(len(pb)) if pb[m] == bank[j] and m != j]
        if not same:
            Ad = gamma * d
        else:
            Vm = (torch.stack([PX[m] for m in same]) - X[j][None]).float()  # [m,R,H]
            Bm = (torch.stack([PY[m] for m in same]) - Y[j][None]).float()
            sc = Vm.norm(dim=-1)
            ok = sc > 1e-6 * X[j].float().norm(dim=-1)[None].clamp_min(EPS)
            Vn = torch.where(ok[..., None], Vm / sc[..., None].clamp_min(EPS), torch.zeros_like(Vm))
            G = torch.einsum("mrh,nrh->rmn", Vn, Vn) + ridge * torch.eye(len(same), device=X.device)[None]
            rhs = torch.einsum("mrh,rh->rm", Vn, d)
            c = torch.linalg.solve_ex(G, rhs[..., None])[0][..., 0] * ok.T.float()  # [R,m]
            Vc = torch.einsum("rm,mrh->rh", c, Vn)
            Bc = torch.einsum("rm,mrh->rh", c / sc.T.clamp_min(EPS), Bm)
            Ad = Bc + gamma * (d - Vc)
            Ad = torch.where(torch.isfinite(Ad).all(-1, keepdim=True), Ad, gamma * d)
            if cap is not None and cap > 0:  # trust region: ||A d|| <= cap ||d|| (the loop maps are contractive)
                Ad = Ad * (cap * d.norm(dim=-1, keepdim=True) / Ad.norm(dim=-1, keepdim=True).clamp_min(EPS)).clamp(max=1.0)
        if act is not None:
            Ad = torch.where(act, Ad, torch.zeros_like(Ad))
        AD[j] = Ad.to(Y.dtype)
        Xn[j + 1] = Y[j] + AD[j]
        d = (Xn[j + 1] - X[j + 1]).float()
    return Xn, AD


def anderson(xs, fs, beta, ridge, cap):
    """type-II Anderson step from pairs (x_i, f_i = F(x_i)) [R,H] each -> x_new [R,H] (graph safe, FP32)"""
    X = torch.stack(xs).float()
    Fv = torch.stack(fs).float()
    G = Fv - X  # residuals [m,R,H]
    M = torch.einsum("irh,jrh->rij", G, G)
    sc = torch.diagonal(M, dim1=1, dim2=2).mean(-1).clamp_min(1e-30)[:, None, None]
    M = M / sc + ridge * torch.eye(M.shape[-1], device=M.device)[None]
    one = torch.ones(M.shape[0], M.shape[-1], 1, device=M.device)
    z = torch.linalg.solve_ex(M, one)[0][..., 0]
    al = z / z.sum(-1, keepdim=True)  # [R,m]
    xn = torch.einsum("ri,irh->rh", al, beta * Fv + (1 - beta) * X)
    g_last = G[-1].norm(dim=-1, keepdim=True)
    dx = xn - Fv[-1]
    dx = dx * (cap * g_last / dx.norm(dim=-1, keepdim=True).clamp_min(1e-30)).clamp(max=1.0)
    xn = Fv[-1] + dx
    ok = torch.isfinite(xn).all(-1, keepdim=True)
    return torch.where(ok, xn, Fv[-1]).to(fs[-1].dtype)


class Rig3:
    def __init__(self, E, segs, arms, profile=None, ret=None):
        self.E, self.segs, self.arms = E, segs, arms
        self.D, self.L, self.fam, self.H = E.D, E.L, E.fam, E.H
        self.A, self.Bd = len(arms), E.B // len(arms)
        assert E.B == self.A * self.Bd
        self.prof = profile or {}
        self.ret = ret
        self.nF = 0
        self.nF_oracle = 0
        self.lane_evals = 0
        self.prev = None  # previous token's committed states [D+1,R,H] (predictor 'pt')
        self.tr = None
        self._lx = None
        for x in arms:
            if x.lx:
                C = self.prof["kv"][x.lx]
                assert C["feats"] == ["xf"], "lx profiles: one scalar per (K/V, layer) on the final-state projection"
                self._lx = (C["coef"][:, self.D - 1, :, 0, 0]).float().cuda()  # [2,L]

    def sl(self, n):
        return slice(n * self.Bd, (n + 1) * self.Bd)

    # ---------------------------------------------------------------- backbone
    def begin(self, tok, pos, kmax):
        E = self.E
        ctx, posids, pe = E.step_ctx(pos, kmax)
        h, e = E.pre(tok.view(-1, 1), posids, ctx, pe)
        if E.fam == "huginn":
            h = E.s0[torch.arange(E.B, device=E.dev), pos][:, None]
        return h[:, 0].float(), e, (ctx, posids, pe)

    def group(self, i0, X, e, pos, kmax, oracle=False):
        E, W = self.E, X.shape[0]
        ctx, posids, pe = E.group_ctx(i0, W, pos, kmax)
        ee = None if e is None else e.repeat(W, 1, 1)
        y = E.core(i0, X.reshape(W * E.B, 1, -1).to(E.dtype), ee, posids, ctx, pe)[:, 0].float().view(W, E.B, -1)
        if oracle:
            self.nF_oracle += 1
        else:
            self.nF += 1
            self.lane_evals += W
        return y

    def readout(self, h, c):
        E = self.E
        return E.head(E.post_hidden(h[:, None].to(E.dtype), c[1], c[0], c[2])[:, 0])

    def seq_from(self, x, a, n, e, pos, kmax):
        out = [x]
        for i in range(a, a + n):
            out.append(self.group(i, out[-1][None], e, pos, kmax, oracle=True)[0])
        return torch.stack(out)

    # ---------------------------------------------------------------- predictor
    def predict(self, arm, r, a, W, anchor, xc):
        """initial lane inputs [W+1,b,H] of arm rows r (causal: committed states of this token, previous token)"""
        X = anchor[r][None].repeat(W + 1, 1, 1)
        if arm.pred == "ext" and self.ustep is not None:
            u = self.ustep[r]
            acc = torch.zeros_like(u)
            for j in range(1, W + 1):
                acc = acc + (arm.beta ** j) * u
                X[j] = anchor[r] + acc
        elif arm.pred in ("pw", "pf") and self.prev is not None:
            for j in range(1, W + 1):
                X[j] = self.prev[min(a + j, self.D) if arm.pred == "pw" else self.D][r]
        elif arm.pred == "pt" and self.prev is not None:
            p = self.prev[:, r]
            for j in range(1, W + 1):
                if a + j <= self.D:
                    X[j] = anchor[r] + (p[a + j] - p[a])
        return X

    # ---------------------------------------------------------------- one token
    def run(self, h0, e, pos, kmax, hcol=None):
        E, D = self.E, self.D
        anchor = h0
        xc = [None] * (D + 1)
        xc[0] = h0
        a0 = self.segs[0][0]
        for i in range(a0):
            xc[i + 1] = h0
        need_T = any(x.oracle for x in self.arms)
        hx, hf, hd = [], [], []  # this token's committed (input, output, depth) pairs (Anderson arms)
        self.ustep = None  # measured F-step F(x) - x at the last committed lane's input (previous window, last round)
        for si, (a, W, K, S) in enumerate(self.segs):
            X = anchor[None].repeat(W + 1, 1, 1)
            for n, x in enumerate(self.arms):
                if x.base == "ps" and x.pred != "c" and not (x.first_only and si > 0):
                    X[:, self.sl(n)] = self.predict(x, self.sl(n), a, W, anchor, xc)
            X[0] = anchor
            Z = self.seq_from(anchor, a, W, e, pos, kmax) if need_T else None
            bank = [getattr(E, "bidx", list(range(D)))[a + j] for j in range(W)]
            Yp = Xp = Ypp = Xpp = prev_steps = None
            for k in range(K):
                Y = self.group(a, X[:W], e, pos, kmax)
                Xn = torch.cat([X[:1], Y])
                AD = torch.zeros_like(Y)
                for n, x in enumerate(self.arms):
                    r = self.sl(n)
                    if x.oracle:
                        if (x.wins is None or si in x.wins) and (x.rounds is None or k in x.rounds):
                            Xn[1:, r] = Z[1:, r]
                    elif x.cs is not None:
                        al, M = (None, None) if not x.cs.prior else self.ret["anchors"].get(a, self.ret["fallback"])
                        if x.cs.on(si, k):
                            Xn[:, r], AD[:, r] = LK.aform_update(X[:, r], Y[:, r], a, None if prev_steps is None else prev_steps[:, r], al, M, x.cs, trace=True)
                    elif x.base == "ps" and x.cm == "sec":
                        Xn[:, r], AD[:, r] = sec_aform(X[:, r], Y[:, r], None if Xp is None else Xp[:, r], None if Yp is None else Yp[:, r],
                                                       bank, x.gamma, x.ridge, cap=x.cap)
                if self.tr is not None:
                    self.tr.append({"si": si, "k": k, "a": a, "X": X, "Y": Y, "Xn": Xn, "Z": Z})
                prev_steps = Y - X[:-1]
                Ypp, Xpp, Yp, Xp = Yp, Xp, Y, X
                X = Xn
            if any(x.hkey for x in self.arms):
                hf = LK.Rig.hfeats(Yp, Ypp, Xp, Xpp, X, W)
                Xc = X.clone()
                for n, x in enumerate(self.arms):
                    if not x.hkey:
                        continue
                    r = self.sl(n)
                    C = self.prof["hid"][x.hkey]
                    for j in range(1, S + 1):
                        c = C[a + j]
                        if not bool(c.any()):
                            continue
                        dl = torch.einsum("mbh,hm->bh", hf[:, j - 1, r], c[:, :-1]) + c[:, -1]
                        z = X[j, r] + dl
                        if x.hret:
                            z = V.retract(z, X[j, r])
                        Xc[j, r] = torch.where(torch.isfinite(z).all(-1, keepdim=True), z, X[j, r])
                X = Xc
            for j in range(1, S + 1):
                xc[a + j] = X[j]
            anchor = X[S]
            if any(x.base == "and" for x in self.arms):
                hx.append(Xp[S - 1])
                hf.append(Yp[S - 1])
                hd.append(a + S)
                anchor = anchor.clone()
                for n, x in enumerate(self.arms):
                    if x.base != "and":
                        continue
                    r = self.sl(n)
                    idx = [i for i in range(len(hd)) if hd[i] >= x.astart][-x.am:]
                    if len(idx) < 2:
                        continue
                    xn = anderson([hx[i][r] for i in idx], [hf[i][r] for i in idx], x.abeta, x.aridge, x.acap)
                    anchor[r] = xn
                    xc[a + S] = xc[a + S].clone()
                    xc[a + S][r] = xn
            self.ustep = (Yp[S - 1] - Xp[S - 1]) if Yp is not None else None
        xcs = torch.stack(xc)
        self.prev = xcs
        return {"final": anchor, "xc": xcs}

    # ---------------------------------------------------------------- S3 dependency-aware lane pruning
    def run_pruned(self, h0, e, pos, kmax):
        """S3 executor for a single cold-Jacobi arm: the window x round DAG is built symbolically (static per schedule, so
        it is CUDA-graph safe); a lane is evaluated only if its (bank, input) key is new in this token, duplicates alias
        the evaluated output and, at commit, the evaluated slot's K/V (exact: same bank + same input = same F call).
        Under a shared map a cold W-lane K-round window has K live lanes, i.e. the serial path's cost."""
        E, D = self.E, self.D
        arm = self.arms[0]
        hyb = arm.base == "ps" and arm.first_only  # informative first window (full W lanes), cold pruned windows after it
        assert len(self.arms) == 1 and (arm.base == "jac" or hyb) and arm.kv == "map"
        bidx = getattr(E, "bidx", list(range(D)))
        val = {"a0": h0}
        out, slot = {}, {}
        alias = list(range(D))
        anchor_id = "a0"
        xc = [h0] * (D + 1)
        live = 0
        for si, (a, W, K, S) in enumerate(self.segs):
            if hyb and si == 0:
                anc = val[anchor_id]
                X = anc[None].repeat(W + 1, 1, 1)
                if arm.pred != "c":
                    X = self.predict(arm, self.sl(0), a, W, anc, xc)
                X[0] = anc
                bank = [bidx[a + j] for j in range(W)]
                Xp = Yp = None
                for k in range(K):
                    Y = self.group(a, X[:W], e, pos, kmax)
                    live += W
                    Xn = torch.cat([X[:1], Y])
                    if arm.cm == "sec":
                        Xn, _ = sec_aform(X, Y, Xp, Yp, bank, arm.gamma, arm.ridge, cap=arm.cap)
                    Yp, Xp, X = Y, X, Xn
                for j in range(1, S + 1):
                    xc[a + j] = X[j]
                    val[f"w0_{j}"] = X[j]
                anchor_id = f"w0_{S}"
                continue
            ids = [anchor_id] * (W + 1)
            for k in range(K):
                for j in range(W):
                    key = (bidx[a + j], ids[j])
                    if key not in out:
                        out[key] = self.group(a + j, val[ids[j]][None], e, pos, kmax)[0]
                        slot[key] = a + j
                        live += 1
                nids = [ids[0]]
                for j in range(W):
                    key = (bidx[a + j], ids[j])
                    oid = f"F{key[0]}({ids[j]})"
                    val[oid] = out[key]
                    alias[a + j] = slot[key]
                    nids.append(oid)
                ids = nids
            for j in range(1, S + 1):
                xc[a + j] = val[ids[j]]
            anchor_id = ids[S]
        for s_ in getattr(E, "src", []):
            if alias[s_] != s_:
                E.Ks[:, s_] = E.Ks[:, alias[s_]]
                E.Vs[:, s_] = E.Vs[:, alias[s_]]
        xcs = torch.stack(xc)
        self.prev = xcs
        return {"final": val[anchor_id], "xc": xcs, "live": live}

    # ---------------------------------------------------------------- KV commit
    def commit(self, res, e, posids, active=None):
        """write the retained banks. 'lx' arms: last bank + coef * (P(final state) - P(input of the last loop)), pre-RoPE"""
        E = self.E
        if self._lx is None or not any(x.lx for x in self.arms):
            return E.commit(active=active)
        src = E._srct
        K = E.Ks[:, src].clone()
        Vv = E.Vs[:, src].clone()
        xf, xl = res["xc"][self.D], res["xc"][self.D - 1]
        rows = torch.zeros(E.B, dtype=torch.bool, device=E.dev)
        for n, x in enumerate(self.arms):
            if x.lx:
                rows[self.sl(n)] = True
        P = self.project(torch.stack([xf, xl]), e)  # [2(K/V),2,L,B,C]
        dP = (P[:, 0] - P[:, 1]) * self._lx[:, :, None, None]  # [2,L,B,C]
        dK = self.rot_k(dP[0].unflatten(-1, (E.nkv, E.hd)), posids)  # [L,B,nkv,hd]
        dV = dP[1].unflatten(-1, (E.nkv, E.hd))
        p = E.P - 1  # the last depth's bank (Huginn: the only bank)
        m = rows[None, :, None, None]
        K[:, p] = torch.where(m, (K[:, p].float() + dK).to(K.dtype), K[:, p])
        Vv[:, p] = torch.where(m, (Vv[:, p].float() + dV).to(Vv.dtype), Vv[:, p])
        return E.commit(K=K, V=Vv, active=active)

    def project(self, x, e):
        h = LK.Rig.__new__(LK.Rig)
        h.E, h.fam = self.E, self.fam
        return h.project(x, e)

    def rot_k(self, k, posids):
        """apply the family's RoPE to pre-RoPE keys k [L,B,nkv,hd] at positions posids [B,1]"""
        h = LK.Rig.__new__(LK.Rig)
        h.E, h.fam = self.E, self.fam
        h.set_rope(posids)
        return h.rot(k.float()[None])[0]
