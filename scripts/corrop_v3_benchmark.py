"""corrop-v3 V5: actual H200 latency (bf16, decode 1 token, recurrent core only) of v3 schedules / operators.

Same engine, context construction, CUDA-graph capture and timing as scripts/corrop_benchmark.py (v2 C6), extended to
  * W:K:S schedules with overlap (S < W) and warm start of retained lanes (corrop_v3.parse_sched/expand_sched grammar);
  * selected-depth sequential paths '@i,j,...' (pruned control: |path| sequential core calls);
  * native reduced depth 'nat<r>' (= first r depths sequential; reduced-depth baseline);
  * v3 correction kernels: jac, geom (v2 proxy), ret (geom + radial g-metric retraction to the sphere of y_j),
    linb (alpha d + E^T M E d over an orthonormalised 4-vector state basis u, r, x, y), sret (scalar + retraction).
Kernel parameters are random of the right shape (latency does not depend on values).

python scripts/corrop_v3_benchmark.py --model huginn --out r.json --schedules "E1=16:1/8:2/4:2/4:3;p8=@15,22,23,26,27,29,30,31"
"""
import argparse
import json
import math
import os
import statistics as st
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.engine import Engine, load_native  # noqa: E402
from loopfold.data import load  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--Bs", default="1,4,16")
ap.add_argument("--ctxs", default="512,2048")
ap.add_argument("--schedules", required=True, help="name=W:K:S/...[+] | name=@i,j,.. | name=nat<r>; ';'-separated")
ap.add_argument("--kernels", default="jac,geom,ret,linb,sret")
ap.add_argument("--sched_kernels", default="jac,ret,linb")
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--warm", type=int, default=16)
ap.add_argument("--reps", type=int, default=3)
args = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
spec = MODELS[args.model]
model, tok = load_native(spec)
for p_ in model.parameters():
    p_.requires_grad_(False)
D = spec.d_ref
txt = "\n\n".join(x["question"] for x in load("mmlupro")[:200])
CTX_IDS = tok(txt, add_special_tokens=False).input_ids
res = {"model": args.model, "revision": spec.revision, "device": torch.cuda.get_device_name(), "torch": torch.__version__,
       "dtype": "bf16", "D": D, "schedules": args.schedules, "rows": [], "kernels": []}

SCHED = []
for part in args.schedules.split(";"):
    if part.strip():
        nm, body = part.split("=", 1)
        if body.startswith("nat"):
            SCHED.append((nm, {"path": list(range(int(body[3:])))}))
        else:
            sp = V.parse_sched(body, D)
            SCHED.append((nm, sp if "path" in sp else {"exp": V.expand_sched(sp, D)}))


class Kern:
    """X [W+1,B,H] (lane 0 = anchor), Y [W,B,H] -> X_new; A-form scan d_{j+1} = r_{j+1} + A(x_j, d_j)"""

    def __init__(self, kind, W, B, H, dev, seed=0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        mk = lambda *s: (torch.randn(*s, generator=g) / math.sqrt(s[-1])).to(dev, torch.bfloat16)  # noqa: E731
        self.kind, self.W = kind, W
        self.alpha = mk(W) + 0.5
        self.gamma = mk(W, 3)
        self.M = mk(W, 4, 4)
        self.gain = torch.ones(H, device=dev, dtype=torch.bfloat16)

    @staticmethod
    def _dot(a, b):
        return (a * b).sum(-1, keepdim=True)

    def _orth(self, vs, d=None):
        Q = []
        dh = None if d is None else d / d.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        for v in vs:
            w = v if dh is None else v - self._dot(v, dh) * dh
            for q in Q:
                w = w - self._dot(w, q) * q
            Q.append(w / w.norm(dim=-1, keepdim=True).clamp_min(1e-30))
        return Q

    def _rms(self, v):
        return (v / self.gain).pow(2).mean(-1, keepdim=True).sqrt()

    def __call__(self, X, Y):
        R = Y - X[1:]
        if self.kind == "jac":
            return torch.cat([X[:1], Y])
        d = torch.zeros_like(X[0])
        outs = []
        for j in range(self.W):
            x, y, r = X[j], Y[j], R[j]
            if j == 0:
                Ad = torch.zeros_like(d)
            elif self.kind in ("geom", "ret"):
                nd = d.norm(dim=-1, keepdim=True)
                Ad = self.alpha[j] * d
                for b_, q in enumerate(self._orth((y - x, r, x), d)):
                    Ad = Ad + nd * self.gamma[j, b_] * q
            elif self.kind == "sret":
                Ad = self.alpha[j] * d
            elif self.kind == "linb":
                E = torch.stack(self._orth((y - x, r, x, y)), 1)  # [B,4,H]
                c = (E @ d[..., None])[..., 0]  # [B,4]
                Ad = self.alpha[j] * d + (E.transpose(1, 2) @ (c @ self.M[j].T)[..., None])[..., 0]
            else:
                raise ValueError(self.kind)
            if self.kind in ("ret", "sret") and j > 0:  # retract y_j + A onto the g-sphere of y_j
                z = y + Ad
                Ad = z * (self._rms(y) / self._rms(z).clamp_min(1e-30)) - y
            d = r + Ad
            outs.append(d)
        return torch.cat([X[:1], X[1:] + torch.stack(outs)])


def make_engine(B, ctx):
    eng = Engine(spec, model, B=B, T=ctx + 64, D=D)
    eng.set_s0(0, 1)
    eng.prefill(0, torch.tensor(CTX_IDS[:ctx]), depth=D)
    for b in range(1, B):
        for t in ([eng.Kpre, eng.Vpre, eng.Kpost, eng.Vpost] if eng.n_pre or eng.n_post else []):
            t[:, b].copy_(t[:, 0])
        eng.Kcore[:, :, b].copy_(eng.Kcore[:, :, 0])
        eng.Vcore[:, :, b].copy_(eng.Vcore[:, :, 0])
        if eng.s0 is not None:
            eng.s0[b].copy_(eng.s0[0])
    eng.pos[:] = ctx
    return eng


def timed(fn):
    for _ in range(args.warm):
        fn()
    ts = []
    for _ in range(args.reps):
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(args.n)]
        for a, b in ev:
            a.record()
            fn()
            b.record()
        torch.cuda.synchronize()
        ts += [a.elapsed_time(b) for a, b in ev]
    s = sorted(ts)
    return {"med": st.median(ts), "p95": s[int(0.95 * (len(s) - 1))], "p05": s[int(0.05 * (len(s) - 1))]}


@torch.no_grad()
def graphed(fn):
    s_ = torch.cuda.Stream()
    s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s_)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    r = timed(g.replay)
    del g
    return r


for ctx in map(int, args.ctxs.split(",")):
    for B in map(int, args.Bs.split(",")):
        try:
            eng = make_engine(B, ctx)
        except torch.OutOfMemoryError:
            res["rows"].append({"B": B, "ctx": ctx, "skipped": "OOM"})
            torch.cuda.empty_cache()
            continue
        tok_in = torch.full((B,), 13, dtype=torch.long, device="cuda")
        pos0 = eng.pos.clone()
        with torch.no_grad():
            _, traj = eng.decode(tok_in, D, capture=True)
        eng.pos[:] = pos0
        kmax = int(pos0.max()) + 1
        sctx, sposids, spe = eng.step_ctx(pos0, kmax)
        e_full = None if eng.fam == "ouro" else eng.pre(tok_in.view(B, 1), sposids, sctx, spe)[1]
        H = traj.shape[-1]
        x0 = traj[0].clone()
        gctx = {}
        for _, sp in SCHED:
            for (a, W, K, S) in sp.get("exp", []):
                if (a, W) not in gctx:
                    gctx[(a, W)] = eng.group_ctx(a, W, pos0, kmax)

        def core1(i, h):
            return eng.core(i, h, e_full, sposids, sctx, spe)

        @torch.no_grad()
        def seq():
            h = x0[:, None]
            for i in range(D):
                h = core1(i, h)
            return h

        def grouped(a, W, X):
            c, p, pe = gctx[(a, W)]
            eg = None if e_full is None else e_full.repeat(W, 1, 1)
            return eng.core(a, X.reshape(W * B, 1, H), eg, p, c, pe).view(W, B, H)

        chk = {}
        for (a, W) in gctx:
            with torch.no_grad():
                go = grouped(a, W, traj[a:a + W]).float()
            ref = traj[a + 1:a + W + 1].float()
            chk[f"a{a}w{W}"] = float(((go - ref).norm(dim=-1) / ref.norm(dim=-1)).max())
        row = {"B": B, "ctx": ctx, "group_check_max_rel": chk, "seq_eager": timed(seq), "seq_graph": graphed(seq)}
        Ws = {W for _, sp in SCHED for (_, W, _, _) in sp.get("exp", [])}
        kers = {kn: {W: Kern(kn, W, B, H, "cuda") for W in Ws}
                for kn in set(args.kernels.split(",")) | set(args.sched_kernels.split(","))}
        for kn in args.kernels.split(","):
            for W in sorted(kers[kn]):
                X = traj[:W + 1].clone()
                Y = traj[1:W + 1].clone()
                k_ = kers[kn][W]
                res["kernels"].append({"B": B, "ctx": ctx, "kernel": kn, "W": W,
                                       "eager": timed(lambda: k_(X, Y)), "graph": graphed(lambda: k_(X, Y))})
        row["sched"] = {}
        for nm, sp in SCHED:
            if "path" in sp:
                path = sp["path"]

                @torch.no_grad()
                def runp():
                    h = x0[:, None]
                    for i in path:
                        h = core1(i, h)
                    return h
                row["sched"][f"{nm}|path"] = {"rounds": len(path), "evals": len(path), "path": path,
                                              "eager": timed(runp), "graph": graphed(runp)}
                continue
            exp = sp["exp"]
            for kn in args.sched_kernels.split(","):
                @torch.no_grad()
                def run():
                    anchor, carry, carry_a = x0, None, None
                    for (a, W, K, S) in exp:
                        X = anchor[None].repeat(W + 1, 1, 1)
                        if carry is not None:  # warm start: retained lanes of the previous segment
                            n = min(carry.shape[0], W)
                            X[1:1 + n] = carry[:n]
                        k_ = kers[kn][W]
                        for _ in range(K):
                            Y = grouped(a, W, X[:W])
                            X = k_(X, Y)
                        anchor = X[S]
                        carry = X[S + 1:] if S < W else None
                        a += S
                    return anchor
                try:
                    row["sched"][f"{nm}|{kn}"] = {"rounds": sum(K for _, _, K, _ in exp),
                                                  "evals": sum(W * K for _, W, K, _ in exp),
                                                  "segs": [list(e) for e in exp],
                                                  "eager": timed(run), "graph": graphed(run)}
                except Exception as ex:  # noqa: BLE001
                    row["sched"][f"{nm}|{kn}"] = {"failed": f"{type(ex).__name__}: {str(ex)[:160]}"}
        res["rows"].append(row)
        print(json.dumps({"B": B, "ctx": ctx, "seq_graph": round(row["seq_graph"]["med"], 3),
                          **{k: round(v["graph"]["med"], 3) for k, v in row["sched"].items() if "graph" in v}}),
              flush=True)
        json.dump(res, open(args.out, "w"), indent=1)
        del eng, traj
        torch.cuda.empty_cache()
json.dump(res, open(args.out, "w"), indent=1)
print("ALLDONE")
