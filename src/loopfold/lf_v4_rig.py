"""lf_v4 rollout rig: the lf_v3 physical-KV rig (lf_v3_rig.Rig3) with the Phase-0 audit repairs made explicit.

Repairs / new semantics (docs/LF_V4_SELF_RECOVERY_DRIVEN_INFERENCE.md section 0):
  1. first-window scope is explicit. V3 'ps.<pred>.<corr>.first' guarded only the PREDICTOR (Rig3.run kept the secant
     corrector in every window, the pruned hybrid executor ran it in window 0 only, so V3 quality and V3 timing of 'pfs'
     were two different methods). Here:
        .first   predictor in window 0 only, corrector in EVERY window   (= V3 Rig3.run semantics, kept for the audit)
        .fc      predictor AND corrector in window 0 only               (= V3 run_pruned hybrid semantics)
     Rig4 records the size of every later-window secant (stats 'sec_late') so the difference is measured, not assumed.
  2. lx KV projection reference. V3 'lx:<key>' corrected the last bank with coef * (P(final) - P(xc[D-1])), where xc[D-1]
     is the COMMITTED depth-(D-1) state. The bank's K/V was produced by the last loop's ACTUALLY EVALUATED input, which
     differs from xc[D-1] whenever the window did not converge (Jacobi K < W). 'lxe:<key>' uses the evaluated input
     (recorded per depth in self.evin); 'lx:' is kept for the audit.
  3. selected-depth paths. 'path:<i>,<j>,...' evaluates the listed depths sequentially (one lane, one round each); skipped
     depths carry the state forward. Their scratch K/V is never produced, so the KV map may only read evaluated depths
     (check_map). This is how the prefix / first+last two-loop serial baselines are run without a silent native bank.
  4. one executor for quality and latency: run() (all lanes) and run_pruned() (dependency-aware) are both available for
     the same arm; lf_v4_roll --exec pruned and lf_v4_bench use run_pruned, so the reported quality is the quality of the
     timed method.
"""
from __future__ import annotations

import torch

from . import corrop_v3 as V
from . import lf_v2_kv as LK
from .lf_v3_rig import Arm3, Rig3, anderson, sec_aform


def expand4(body, D):
    """lf_v3 grammar plus 'path:i,j,...' (selected-depth sequential path, zero-based depths)"""
    if body.startswith("path:"):
        dep = [int(t) for t in body[5:].split(",") if t != ""]
        assert dep == sorted(set(dep)) and dep[-1] < D, body
        return [(d, 1, 1, 1) for d in dep]
    return LK.expand(body, D)


def evaluated_depths(segs):
    return sorted({a + j for a, W, K, S in segs for j in range(W)})


def check_map(segs, bank_map):
    """every retained source depth must be evaluated by the schedule (else its scratch would be stale)"""
    ev = set(evaluated_depths(segs))
    miss = sorted(set(bank_map) - ev)
    assert not miss, f"KV map reads depths {miss} that the schedule never evaluates; use a map over {sorted(ev)}"


class Arm4(Arm3):
    def __init__(self, s):
        name, _, body = s.partition("=")
        p = (body.split("|") + ["", ""])[:3]
        self.r2 = None
        if p[0].startswith("r2"):  # two-round D4 executor (Rig4.run_r2), profile key after ':' ('r2' = all-zero = s13_11)
            self.r2 = p[0][3:] if p[0].startswith("r2:") else ""
            p[0] = "jac"
        toks = p[0].split(".")
        self.fc = "fc" in toks
        if self.fc:
            toks = [t for t in toks if t != "fc"] + ["first"]
        kv = p[2]
        self.lxe = kv.startswith("lxe:")
        if self.lxe:
            kv = "lx:" + kv[4:]
        super().__init__(f"{name}={'.'.join(toks) if self.r2 is None else 'jac'}|{p[1]}|{kv}")
        self.raw = s


def r2_to(prof, dev="cuda"):
    """move a loaded 'r2' profile group to the device (scalars stay python floats: no host sync)"""
    for v in prof.get("r2", {}).values():
        for grp in ("a3", "a2", "c"):
            v[grp] = {f: (c if isinstance(c, float) else c.float().to(dev)) for f, c in v.get(grp, {}).items()}
    return prof


class Rig4(Rig3):
    def __init__(self, E, segs, arms, profile=None, ret=None):
        super().__init__(E, segs, arms, profile=profile, ret=ret)
        self.evin = [None] * self.D
        self.stats = {}
        # host-side 'is this depth's hidden corrector non-zero' table (no device sync inside a captured CUDA graph)
        self._hon = {k: [bool(C[i].any()) for i in range(C.shape[0])] for k, C in self.prof.get("hid", {}).items()}

    def _stat(self, k, v):
        self.stats[k] = self.stats.get(k, 0) + v

    def group_rec(self, i0, X, e, pos, kmax):
        """grouped backbone call that also records the evaluated input of every depth (last evaluation wins)"""
        y = self.group(i0, X, e, pos, kmax)
        for j in range(X.shape[0]):
            self.evin[i0 + j] = X[j]
        return y

    def group_lanes(self, lanes, X, e, pos, kmax):
        """one grouped backbone call over an arbitrary list of lane depths (PhysEngine4); X [len(lanes),B,H]"""
        E = self.E
        if len(lanes) == 1 or not hasattr(E, "lanes"):
            if len(lanes) == 1:
                return self.group(lanes[0], X, e, pos, kmax)
            raise AssertionError("lane lists need lf_v4_engine.PhysEngine4")
        if list(lanes) == list(range(lanes[0], lanes[0] + len(lanes))):
            return self.group(lanes[0], X, e, pos, kmax)
        E.lanes = tuple(lanes)
        try:
            return self.group(lanes[0], X, e, pos, kmax)
        finally:
            E.lanes = None

    # ---------------------------------------------------------------- one token, all lanes
    def run(self, h0, e, pos, kmax, hcol=None):
        D = self.D
        anchor = h0
        xc = [None] * (D + 1)
        xc[0] = h0
        done = 0  # depths committed so far (xc[0..done] set)
        need_T = any(x.oracle for x in self.arms)
        hx, hfl, hd = [], [], []
        self.ustep = None
        for si, (a, W, K, S) in enumerate(self.segs):
            for i in range(done, a):  # skipped depths carry the state (no evaluation, no K/V)
                xc[i + 1] = anchor
            X = anchor[None].repeat(W + 1, 1, 1)
            for n, x in enumerate(self.arms):
                if x.base == "ps" and x.pred != "c" and not (x.first_only and si > 0):
                    X[:, self.sl(n)] = self.predict(x, self.sl(n), a, W, anchor, xc)
            X[0] = anchor
            Z = self.seq_from(anchor, a, W, e, pos, kmax) if need_T else None
            bank = [getattr(self.E, "bidx", list(range(D)))[a + j] for j in range(W)]
            Yp = Xp = Ypp = Xpp = prev_steps = None
            for k in range(K):
                Y = self.group_rec(a, X[:W], e, pos, kmax)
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
                            Xn[:, r], AD[:, r] = LK.aform_update(X[:, r], Y[:, r], a, None if prev_steps is None else prev_steps[:, r],
                                                                 al, M, x.cs, trace=True)
                    elif x.base == "ps" and x.cm == "sec" and not (x.fc and si > 0):
                        Xn[:, r], AD[:, r] = sec_aform(X[:, r], Y[:, r], None if Xp is None else Xp[:, r], None if Yp is None else Yp[:, r],
                                                       bank, x.gamma, x.ridge, cap=x.cap)
                        if si > 0:  # later-window secant size, relative to the lane outputs (audit of the V3 semantics)
                            self._stat(f"sec_late_{x.name}", (AD[:, r].float().norm(dim=-1).sum() / Y[:, r].float().norm(dim=-1).sum()).detach())
                            self._stat(f"sec_late_n_{x.name}", 1)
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
                        if not self._hon[x.hkey][a + j]:
                            continue
                        dl = torch.einsum("mbh,hm->bh", hf[:, j - 1, r], c[:, :-1]) + c[:, -1]
                        z = X[j, r] + dl
                        if x.hret:
                            z = V.retract(z, X[j, r])
                        Xc[j, r] = torch.where(torch.isfinite(z).all(-1, keepdim=True), z, X[j, r])
                X = Xc
            for j in range(1, S + 1):
                xc[a + j] = X[j]
            done = a + S
            anchor = X[S]
            if any(x.base == "and" for x in self.arms):
                hx.append(Xp[S - 1])
                hfl.append(Yp[S - 1])
                hd.append(a + S)
                anchor = anchor.clone()
                for n, x in enumerate(self.arms):
                    if x.base != "and":
                        continue
                    r = self.sl(n)
                    idx = [i for i in range(len(hd)) if hd[i] >= x.astart][-x.am:]
                    if len(idx) < 2:
                        continue
                    xn = anderson([hx[i][r] for i in idx], [hfl[i][r] for i in idx], x.abeta, x.aridge, x.acap)
                    anchor[r] = xn
                    xc[a + S] = xc[a + S].clone()
                    xc[a + S][r] = xn
            self.ustep = (Yp[S - 1] - Xp[S - 1]) if Yp is not None else None
        for i in range(done, D):
            xc[i + 1] = anchor
        xcs = torch.stack(xc)
        self.prev = xcs
        return {"final": anchor, "xc": xcs}

    # ---------------------------------------------------------------- one token, dependency-aware
    def run_pruned(self, h0, e, pos, kmax, grouped=False):
        """lf_v3 run_pruned (cold Jacobi DAG, duplicate (bank, input) lanes aliased) + selected-depth paths + the hybrid
        informative first window ('.fc' arms only: predictor and corrector in window 0, cold pruned windows after it).
        A '.first' arm (corrector in every window) is NOT prunable and is rejected."""
        E, D = self.E, self.D
        arm = self.arms[0]
        hyb = arm.base == "ps" and arm.first_only
        assert len(self.arms) == 1 and (arm.kv == "map" or arm.lx), "pruned executor: one arm"
        assert arm.base == "jac" or (hyb and (arm.fc or arm.cm == "jac")), f"arm {arm.raw} is not prunable"
        bidx = getattr(E, "bidx", list(range(D)))
        val = {"a0": h0}
        out, slot = {}, {}
        alias = list(range(D))
        anchor_id = "a0"
        xc = [h0] * (D + 1)
        live, done = 0, 0
        for si, (a, W, K, S) in enumerate(self.segs):
            for i in range(done, a):
                xc[i + 1] = val[anchor_id]
            if hyb and si == 0:
                anc = val[anchor_id]
                X = anc[None].repeat(W + 1, 1, 1)
                if arm.pred != "c":
                    X = self.predict(arm, self.sl(0), a, W, anc, xc)
                X[0] = anc
                bank = [bidx[a + j] for j in range(W)]
                Xp = Yp = None
                for k in range(K):
                    Y = self.group_rec(a, X[:W], e, pos, kmax)
                    live += W
                    Xn = torch.cat([X[:1], Y])
                    if arm.cm == "sec":
                        Xn, _ = sec_aform(X, Y, Xp, Yp, bank, arm.gamma, arm.ridge, cap=arm.cap)
                    Yp, Xp, X = Y, X, Xn
                for j in range(1, S + 1):
                    xc[a + j] = X[j]
                    val[f"w0_{j}"] = X[j]
                anchor_id = f"w0_{S}"
                done = a + S
                continue
            ids = [anchor_id] * (W + 1)
            for k in range(K):
                new = {}
                for j in range(W):
                    key = (bidx[a + j], ids[j])
                    if key not in out and key not in new:
                        new[key] = j
                if grouped and len(new) > 1:  # all new unique lanes of this round in ONE grouped call
                    lanes = [a + j for j in new.values()]
                    Y = self.group_lanes(lanes, torch.stack([val[ids[j]] for j in new.values()]), e, pos, kmax)
                    for n_, (key, j) in enumerate(new.items()):
                        out[key] = Y[n_]
                        slot[key] = a + j
                        self.evin[a + j] = val[ids[j]]
                    live += len(new)
                else:
                    for key, j in new.items():
                        out[key] = self.group(a + j, val[ids[j]][None], e, pos, kmax)[0]
                        slot[key] = a + j
                        self.evin[a + j] = val[ids[j]]
                        live += 1
                nids = [ids[0]]
                for j in range(W):
                    key = (bidx[a + j], ids[j])
                    oid = f"F{key[0]}({ids[j]})"
                    val[oid] = out[key]
                    alias[a + j] = slot[key]
                    if alias[a + j] != a + j:
                        self.evin[a + j] = self.evin[slot[key]]
                    nids.append(oid)
                ids = nids
            for j in range(1, S + 1):
                xc[a + j] = val[ids[j]]
            anchor_id = ids[S]
            done = a + S
        for i in range(done, D):
            xc[i + 1] = val[anchor_id]
        for s_ in getattr(E, "src", []):
            if alias[s_] != s_:
                E.Ks[:, s_] = E.Ks[:, alias[s_]]
                E.Vs[:, s_] = E.Vs[:, alias[s_]]
        xcs = torch.stack(xc)
        self.prev = xcs
        return {"final": val[anchor_id], "xc": xcs, "live": live}

    # ---------------------------------------------------------------- D4: two sequential rounds
    R1F = ("d10", "H0", "G0", "P2", "P3", "P4")  # features known after round 1 (predictors p2, p3)
    R2F = ("e2", "g3", "g4")                      # features known after round 2 (terminal combiner)

    def run_r2(self, h0, e, pos, kmax, collect=False):
        """two sequential backbone rounds for D=4 (one arm per rig; all rows use it):
          R1  lanes F_0(h0) [-> h1, exact]  (+ probes F_1(h0), F_2(h0) when the profile uses H0 / G0)
          R2  lanes F_1(h1) [-> h2, exact], F_2(p2) (when the profile uses p2), F_3(p3)
              p_k = h1 + sum_f a_kf * f     f in R1F: d10 = h1-h0, H0 = F_1(h0)-h0, G0 = F_2(h0)-h0,
                                                       P<j> = x^{t-1}_j - h1 (previous token's committed depth-j state)
          out final = F_3(p3) + sum_g c_g * g   g in R2F: e2 = h2-p2, g3 = F_2(p2)-p3, g4 = F_3(p3)-p3
        coefficients: scalars or per-channel [H] vectors (profile 'r2' -> key -> {'a3','a2','c'}). The all-zero profile is
        exactly '1:1/3:1' (p2 = p3 = h1). Committed states: [h0, h1, h2, F_2(p2) or p3, final]. KV: depths 0 and 1 are
        exact conditional evaluations, depth 3's K/V comes from the F_3(p3) lane (the stale-input bank, measured)."""
        assert self.D == 4 and len(self.arms) == 1
        arm = self.arms[0]
        P = self.prof.get("r2", {}).get(arm.r2, {}) if arm.r2 else {}
        a3, a2, cc = P.get("a3", {}), P.get("a2", {}), P.get("c", {})
        use = set(a3) | set(a2)
        probes = [d for d, f in ((1, "H0"), (2, "G0")) if f in use]
        lane2 = bool(a2) or "e2" in cc or "g3" in cc
        bidx = self.E.bidx
        # round 1 (dedup lanes that read the same bank with the same input: under 'last' all three are one call)
        r1 = [0] + [d for d in probes if bidx[d] != bidx[0] and all(bidx[d] != bidx[q] for q in probes if q < d)]
        Y1 = self.group_lanes(r1, h0[None].repeat(len(r1), 1, 1), e, pos, kmax)
        out1 = {d: Y1[n] for n, d in enumerate(r1)}
        for d in probes:
            if d not in out1:
                out1[d] = out1[next(q for q in r1 if bidx[q] == bidx[d])]
        h1 = out1[0]
        self.evin[0] = h0
        feats = {"d10": h1 - h0}
        if 1 in out1:
            feats["H0"] = out1[1] - h0
        if 2 in out1:
            feats["G0"] = out1[2] - h0
        for j in (2, 3, 4):  # no previous token yet: P_j = h1 (zero feature)
            feats[f"P{j}"] = self.prev[j] - h1 if self.prev is not None else torch.zeros_like(h1)

        def lin(base, co, F):
            x = base
            for f, c in co.items():
                x = x + (c if isinstance(c, float) else c.to(base.dtype)) * F[f]
            return x
        p3 = lin(h1, a3, feats)
        p2 = lin(h1, a2, feats) if lane2 else None
        lanes, X = [1], [h1]
        if lane2:
            lanes.append(2)
            X.append(p2)
        lanes.append(3)
        X.append(p3)
        Y2 = self.group_lanes(lanes, torch.stack(X), e, pos, kmax)
        h2, y4 = Y2[0], Y2[-1]
        y3 = Y2[1] if lane2 else None
        self.evin[1] = h1
        self.evin[3] = p3
        if lane2:
            self.evin[2] = p2
        g = {"g4": y4 - p3}
        if lane2:
            g["e2"] = h2 - p2
            g["g3"] = y3 - p3
        final = lin(y4, cc, g)
        x3 = y3 if lane2 else p3
        xcs = torch.stack([h0, h1, h2, x3, final])
        self.prev = xcs
        res = {"final": final, "xc": xcs, "live": len(r1) + len(lanes)}
        if collect:
            res["vec"] = {"h0": h0, "h1": h1, "h2": h2, "y4": y4, "p3": p3, **{k: v for k, v in feats.items()},
                          **({"y3": y3, "p2": p2} if lane2 else {})}
        return res

    # ---------------------------------------------------------------- KV commit
    def commit(self, res, e, posids, active=None):
        """'lx' arms: V3 reference (committed xc[D-1]); 'lxe' arms: the last loop's evaluated input (repaired)"""
        E = self.E
        if self._lx is None or not any(x.lx for x in self.arms):
            return E.commit(active=active)
        src = E._srct
        K = E.Ks[:, src].clone()
        Vv = E.Vs[:, src].clone()
        xf = res["xc"][self.D]
        xl_c = res["xc"][self.D - 1]
        xl_e = self.evin[self.D - 1] if self.evin[self.D - 1] is not None else xl_c
        p = E.P - 1
        sel = torch.zeros(E.B, dtype=torch.bool, device=E.dev)  # rows whose arm uses the evaluated input
        on = torch.zeros(E.B, dtype=torch.bool, device=E.dev)
        for n, x in enumerate(self.arms):
            if x.lx:
                on[self.sl(n)] = True
                sel[self.sl(n)] = bool(x.lxe)
        xl = torch.where(sel[:, None], xl_e, xl_c)
        P = self.project(torch.stack([xf, xl]), e)  # [2(K/V),2,L,B,C]
        dP = (P[:, 0] - P[:, 1]) * self._lx[:, :, None, None]
        dK = self.rot_k(dP[0].unflatten(-1, (E.nkv, E.hd)), posids)  # [L,B,nkv,hd]
        dV = dP[1].unflatten(-1, (E.nkv, E.hd))
        m = on[None, :, None, None]
        K[:, p] = torch.where(m, (K[:, p].float() + dK).to(K.dtype), K[:, p])
        Vv[:, p] = torch.where(m, (Vv[:, p].float() + dV).to(Vv.dtype), Vv[:, p])
        return E.commit(K=K, V=Vv, active=active)
