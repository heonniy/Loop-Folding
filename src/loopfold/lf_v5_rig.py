"""lf_v5 rollout rig: lf_v4_rig.Rig4 (all V4 executors unchanged) + the V5 executors.

Executor dispatch (Rig5.run_arm):
  d4 arms                -> Rig5.run_d4  (D=4 two sequential rounds, A-form terminal chain, oracle ceilings)
  r2 arms                -> Rig4.run_r2 (V4 two-round linear-feature executor, kept as a control)
  --exec full            -> Rig4.run (all lanes)          --exec pruned|gpruned -> Rig4.run_pruned

D4 two-round A-form chain (docs/LF_V5 Q4b), arm 'name=d4:<pred>:<t2>:<t3>[:<key>]':
  R1  h1 = F_0(h0)                                                     (exact conditional, bank 0)
  R2  h2 = F_1(h1) | y3 = F_2(p2) | y4 = F_3(p3)    one grouped round  (bank 1 exact; bank 3 from the F_3 lane)
      predictor  pred = c   p2 = p3 = h1 (constant; with t2 = t3 = none this is exactly '1:1/3:1')
  terminal chain (the A-form of the plan: corrected input -> estimated output change of the lane's own function)
      d2 = h2 - p2                       z3 = y3 + A_2(d2)            (estimate of F_2(h2) = h3)
      d3 = z3 - p3                       final = y4 + A_3(d3)          (estimate of F_3(h3) = h4)
      A choices per stage (t2, t3); a trailing 'r' (fdr, scr, dar) retracts the stage output radially onto the lane output's
      sphere (V.retract: Ouro's F ends with an RMSNorm, so the true output lies on that sphere):
        none   A = 0
        fd     oracle: exact local LINEAR response J_F(p) d by a forward finite difference (extra F calls, not deployable)
        exact  oracle: exact finite response F(p + d) - F(p) (one extra F call: = the sequential loop)
        sc     deployable: A(d) = a * d with a per stage from the profile key (scalar, fitted offline)
        da     deployable direction-aware: A(d) = a_t P d + a_o (I - P) d, P = projector on the span of the token's observed
               actual responses of that function (R1/R2 lane updates), coefficients from the profile key
  Oracle calls never touch the committed KV: every scratch slot is restored after them, so the committed banks are the
  ones of the deployable two rounds (bank 3 = the F_3(p3) lane, as in '1:1/3:1'). Committed states [h0,h1,h2,z3,final].
"""
from __future__ import annotations

import os

import torch

from . import corrop_v3 as V
from .lf_v4_rig import Arm4, Rig4


class Arm5(Arm4):
    def __init__(self, s):
        name, _, body = s.partition("=")
        self.d4 = None
        self.sv = None
        if body.startswith("sv:"):  # last-map solver arm 'sv:R=10,st=pf,lanes=s0+pf,comb=avg,beta=1[|hid|kv]'
            spec, _, rest = body.partition("|")
            kv = dict(t.split("=") for t in spec[3:].split(",") if t)
            self.sv = {"R": int(kv.get("R", 8)), "st": kv.get("st", "s0"), "lanes": kv.get("lanes", ""),
                       "comb": kv.get("comb", "last"), "beta": float(kv.get("beta", 1.0))}
            body = "jac" + ("|" + rest if rest else "")
        if body.startswith("d4:"):
            t = body.split(":")
            t += [""] * (5 - len(t))
            self.d4 = {"pred": t[1], "t2": t[2], "t3": t[3], "key": t[4]}
            body = "jac"
        super().__init__(f"{name}={body}")
        self.raw = s


def _proj(V, d):
    """orthogonal projection of d [b,H] on the span of the columns V [n,b,H] (per row)"""
    Q, _ = torch.linalg.qr(V.permute(1, 2, 0))  # [b,H,n]
    return torch.einsum("bhn,bn->bh", Q, torch.einsum("bhn,bh->bn", Q, d))


class Rig5(Rig4):
    FD_T = float(os.environ.get("LF5_FDT", "0.05"))  # finite-difference step: ||t d|| = FD_T * ||p||, response rescaled by 1/t
    FD_C = os.environ.get("LF5_FDC", "0") == "1"   # central difference (two extra calls) instead of forward

    def run_arm(self, h0, e, pos, kmax, ex="full"):
        arm = self.arms[0]
        if getattr(arm, "sv", None) is not None:
            assert len(self.arms) == 1, "sv arms run one per job"
            return self.run_sv(h0, e, pos, kmax)
        if getattr(arm, "d4", None) is not None:
            assert len(self.arms) == 1, "d4 arms run one per job"
            return self.run_d4(h0, e, pos, kmax)
        if arm.r2 is not None:
            assert len(self.arms) == 1, "r2 arms run one per job"
            return self.run_r2(h0, e, pos, kmax)
        if ex != "full":
            return self.run_pruned(h0, e, pos, kmax, grouped=ex == "gpruned")
        return self.run(h0, e, pos, kmax)

    # ---------------------------------------------------------------- last-map solver arms (Huginn, Dory)
    def run_sv(self, h0, e, pos, kmax):
        """R sequential rounds of the (single) last-map function G. Lane starts: 's0' = the pinned native start h0, 'pf' = the
        previous token's committed final state (warm start; h0 for the first token), 'pfb' = the previous token's last evaluated
        input, 's0b' = an independent draw of the native start distribution (Huginn s0 table at the previous position). One lane: x <- x + beta (G(x) - x) for
        R rounds (beta = 1: exactly the serial r loop). Several lanes ('lanes=s0+pf'): the lanes run the same iteration in
        parallel for R-1 rounds (one grouped call per round), are combined ('comb=avg': equal weights; 'aaL': affine weights
        minimising the norm of the combined last residual), and the final round evaluates G at the combined state (its K/V
        is the committed bank: a real evaluation). Scratch slots: lane m uses depth slot m during the first R-1 rounds; the
        final round uses slot D-1 (the source of the last bank)."""
        cf = self.arms[0].sv
        D, R, beta = self.D, cf["R"], cf["beta"]
        assert all(b_ == self.E.bidx[D - 1] for b_ in self.E.bidx), "sv arms need a single shared bank (map last)"
        pf = self.prev[D] if self.prev is not None else h0
        starts = cf["lanes"].split("+") if cf["lanes"] else [cf["st"]]
        st = {"s0": h0, "pf": pf,
              "pfb": self.prev[D - 1] if self.prev is not None else h0,  # previous token's last evaluated input
              "s0b": self.E.s0[torch.arange(self.E.B, device=h0.device), (pos - 1).clamp_min(0)].float() if self.E.fam == "huginn" else h0}
        if "pfx" in starts:  # information-removal control: another row's previous final (in-distribution, wrong token)
            st["pfx"] = torch.roll(pf, 1, 0) if pf.shape[0] > 1 else h0
        X = torch.stack([st[s_] for s_ in starts])  # [M,B,H]
        M = X.shape[0]
        live = 0
        if M == 1:
            x = X[0]
            for k in range(R):
                y = self.group_lanes([D - 1 if k == R - 1 else 0], x[None], e, pos, kmax)[0]
                live += 1
                if k == R - 1:
                    self.evin[D - 1] = x
                    final = y
                else:
                    x = x + beta * (y - x) if beta != 1.0 else y
        else:
            Xp = Yl = None
            for k in range(R - 1):
                Y = self.group_lanes(list(range(M)), X, e, pos, kmax)
                live += M
                Xp, Yl = X, Y
                X = X + beta * (Y - X) if beta != 1.0 else Y
            if cf["comb"] == "avg" or Yl is None:
                x = X.mean(0)
            elif cf["comb"] == "aaL":
                Rm = (Yl - Xp).double()  # last residuals [M,B,H]
                Gm = torch.einsum("ibh,jbh->bij", Rm, Rm)
                Gm = Gm + 1e-8 * Gm.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(M, dtype=Gm.dtype, device=Gm.device)
                z = torch.linalg.solve(Gm, torch.ones(Gm.shape[0], M, 1, dtype=Gm.dtype, device=Gm.device))[..., 0]
                c = (z / z.sum(-1, keepdim=True)).T.float()  # [M,B]
                x = torch.einsum("mb,mbh->bh", c, X)
            else:
                raise ValueError(cf["comb"])
            final = self.group_lanes([D - 1], x[None], e, pos, kmax)[0]
            live += 1
            self.evin[D - 1] = x
        xcs = torch.stack([h0] + [self.evin[D - 1]] * (D - 1) + [final])
        self.prev = xcs
        return {"final": final, "xc": xcs, "live": live}

    # ---------------------------------------------------------------- D4 two rounds + A-form terminal chain
    def _oracle(self, d, X, e, pos, kmax):
        """extra diagnostic F_d calls on rows X [n,B,H] (one grouped call); scratch KV restored afterwards"""
        E = self.E
        Ks, Vs = E.Ks.clone(), E.Vs.clone()
        try:
            return torch.stack([self.group(d, X[i][None], e, pos, kmax, oracle=True)[0] for i in range(X.shape[0])])
        finally:
            E.Ks.copy_(Ks)
            E.Vs.copy_(Vs)

    def _A(self, mode, d, fn, p, y, dvec, obs, e, pos, kmax):
        """A-form response estimate of F_fn at input p (output y = F_fn(p)) for displacement dvec"""
        if mode == "none":
            return torch.zeros_like(dvec)
        if mode == "exact":
            return self._oracle(fn, (p + dvec)[None], e, pos, kmax)[0] - y
        if mode == "fd":
            t = (self.FD_T * p.norm(dim=-1, keepdim=True) / dvec.norm(dim=-1, keepdim=True).clamp_min(1e-30)).clamp(max=1.0)
            if self.FD_C:
                Z = self._oracle(fn, torch.stack([p + t * dvec, p - t * dvec]), e, pos, kmax)
                return (Z[0] - Z[1]) / (2 * t)
            return (self._oracle(fn, (p + t * dvec)[None], e, pos, kmax)[0] - y) / t
        co = self.prof.get("d4", {}).get(self.arms[0].d4["key"], {}).get(d, {})
        if mode == "sc":
            return co.get("a", 0.0) * dvec
        if mode == "da":
            Pd = _proj(obs, dvec)
            return co.get("at", 0.0) * Pd + co.get("ao", 0.0) * (dvec - Pd)
        raise ValueError(mode)

    @staticmethod
    def _pred(P, k, h0, h1):
        """fitted predictor of the depth-k state from (h0, h1): p = h1 + d @ A_k + h1 @ B_k + c_k, d = h1 - h0; A_k, B_k are
        [H,H] (ridge) or [H] (diagonal) tensors; missing terms are zero. Ouro: then retracted to the RMS of h1 (states are
        output-normalised)."""
        q = P[k]
        d = h1 - h0
        out = h1.clone()
        for nm, x in (("A", d), ("B", h1)):
            if nm in q:
                W = q[nm].to(h1.device)
                out = out + (x * W if W.dim() == 1 else x @ W)
        if "c" in q:
            out = out + q["c"].to(h1.device)
        if q.get("retract", False):
            out = V.retract(out, h1)
        return out

    def run_d4(self, h0, e, pos, kmax, collect=False):
        assert self.D == 4
        arm = self.arms[0]
        cf = arm.d4
        Y1 = self.group_lanes([0], h0[None], e, pos, kmax)
        h1 = Y1[0]
        self.evin[0] = h0
        if cf["pred"] == "tr":  # serial 4-loop trace (= seq under the map); returns all states for offline predictor fits
            xs = [h0, h1]
            for i in (1, 2, 3):
                self.evin[i] = xs[-1]
                xs.append(self.group_lanes([i], xs[-1][None], e, pos, kmax)[0])
            xcs = torch.stack(xs)
            self.prev = xcs
            return {"final": xs[-1], "xc": xcs, "live": 4, "dump": xcs}
        if cf["pred"] == "c":
            p2 = p3 = h1
        elif cf["pred"].startswith("fit"):  # fitted skip predictor (offline calibration on fit docs): p_k = h1 + P_k(h1 - h0, h1)
            P = self.prof["d4"][cf["key"]]["pred"]
            p2, p3 = self._pred(P, 2, h0, h1), self._pred(P, 3, h0, h1)
            if cf["pred"] == "fit2":  # lane 2 probes the predicted h2 only; lane 3 keeps the predicted h3
                pass
        else:
            raise ValueError(cf["pred"])
        Y2 = self.group_lanes([1, 2, 3], torch.stack([h1, p2, p3]), e, pos, kmax)
        h2, y3, y4 = Y2[0], Y2[1], Y2[2]
        self.evin[1], self.evin[2], self.evin[3] = h1, p2, p3
        # actual observed responses of this token (same-function pairs under a shared bank are flagged by the map)
        obs = torch.stack([h1 - h0, h2 - h1, y3 - p2, y4 - p3])
        d2 = h2 - p2
        t2, t3 = cf["t2"], cf["t3"]
        z3 = y3 + self._A(t2.rstrip("r"), 2, 2, p2, y3, d2, obs, e, pos, kmax)
        if t2.endswith("r") and t2 != "none":  # radial retraction onto the lane output's sphere (output-normalised F)
            z3 = V.retract(z3, y3)
        d3 = z3 - p3
        final = y4 + self._A(t3.rstrip("r"), 3, 3, p3, y4, d3, obs, e, pos, kmax)
        if t3.endswith("r") and t3 != "none":
            final = V.retract(final, y4)
        xcs = torch.stack([h0, h1, h2, z3, final])
        self.prev = xcs
        res = {"final": final, "xc": xcs, "live": 4}
        if collect:
            res["vec"] = {"h0": h0, "h1": h1, "h2": h2, "y3": y3, "y4": y4, "p2": p2, "p3": p3, "z3": z3}
        return res
