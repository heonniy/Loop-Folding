"""lf_v2 timing: real H200 BF16 whole-token decode latency (CUDA graph, synchronized) of static schedules with the ACTUAL
commit-time hidden and KV corrections. Step = embedding/prelude + grouped rounds + (in-loop prior) + hidden commit op +
coda/head + KV commit op (read banks, mix, write back). No additional backbone call exists on any non-oracle path.
items: 'name=<sched>|<hid>|<kv>|<corr>[|warm]' ; sched 'nat' = sequential native decode. Example:
python scripts/lf_v2_bench.py --model ouro14t --items 'native=nat;s=1:1/3:2|none|stale;k=1:1/3:2|none|mix:cross_layer' --profile P.pt --out r.json
Scalar (layer) mixes commute with RoPE, so they run directly on stored post-RoPE banks; offsets (mu) are rotated once.
The fast KV path is checked against Rig.commit on random banks ('kv_parity').
"""
import argparse
import json
import os
import statistics as st
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.engine import Engine, load_native  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402
from loopfold import lf_v2_kv as LK  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--items", required=True)
ap.add_argument("--profile", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--Bs", default="1,4,16")
ap.add_argument("--ctxs", default="512,2048,4096")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[a.model]
D, FAM = spec.d_ref, spec.family
model, tok = load_native(spec, depth=D, dtype=torch.bfloat16)
model.requires_grad_(False)
V.set_norm(model.model.norm.weight.float() if FAM == "ouro" else
           (model.transformer.core_block[-1].norm_4.weight.float() if FAM == "huginn" else None))
PROF = {"kv": {}, "hid": {}}
for pf in [p for p in a.profile.split(",") if p]:
    q = torch.load(pf, map_location="cpu", weights_only=False)
    for k in PROF:
        PROF[k].update(q.get(k, {}))
RET = None
if "|ret" in a.items or "|lin" in a.items:
    RET = (LK.load_ret if FAM == "ouro" else LK.load_lin)(f"{RAW}/corrop/v3/profiles/{a.model}_a.pt")
    cv = lambda t: (torch.as_tensor(t[0]).cuda().float(), t[1].cuda().float())  # noqa: E731
    RET = {"anchors": {k: cv(v) for k, v in RET["anchors"].items()}, "fallback": cv(RET["fallback"])}


class Step:
    def __init__(self, eng, item):
        self.E = eng
        p = (item.split("|") + ["", "", "", ""])[:5]
        self.nat = p[0].startswith("nat")  # nat = full depth, nat<r> = r sequential loops (cost of any r-loop path)
        self.depth = int(p[0][3:] or D) if self.nat else D
        self.calls = 0
        if self.nat:
            return
        self.segs = LK.expand(p[0], D)
        arm = LK.Arm("x=" + "|".join([p[1] or "none", p[2] or "stale", p[3] or "jac"]))
        self.arm, self.warm = arm, p[4] == "warm"
        win = [0] * D
        for s in self.segs:
            for i in range(s[0], s[0] + s[3]):
                win[i] = s[0]
        self.C = self.mu = self.H = self.lx = None
        self.share = False
        self.prevbank = False
        self.cx = None  # scalar coefficients of the projected unseen-input feature [2,D,L]
        self.l0 = arm.kv.base == "l0"
        self.xdep = []
        if self.l0:
            ex = {i for (a0, W, K, S) in self.segs for i in range(a0, a0 + min(K, W))}  # exact-input banks need no update
            self.xdep = [i for i in range(D) if i not in ex]
        if arm.kv.base == "mix":
            P = PROF["kv"][arm.kv.key]
            co = P["coef"]
            assert bool((co == co[..., :1, :]).all()), "fast path covers scalar-per-layer mixes"
            co = co[:, :, :, 0].double() * arm.kv.gain  # [2,D,L,f]
            M = torch.zeros(2, eng.L, D, D, dtype=torch.double)  # new_i = sum_j M[i,j] B_j
            P1 = torch.zeros(2, eng.L, D, D, dtype=torch.double)  # on round secants s1_j
            for i in range(D):
                M[:, :, i, i] = 1
                for q, nm in enumerate(P["feats"]):
                    c = co[:, i, :, q]
                    if nm == "xp":
                        self.cx = torch.zeros(2, D, eng.L, dtype=torch.double) if self.cx is None else self.cx
                        self.cx[:, i] = c
                        continue
                    j = {"cp": i - 1, "cn": i + 1, "c0": 0, "ca": win[i]}.get(nm)
                    if nm == "s1":
                        P1[:, :, i, i] += c
                    elif nm == "sp" and i:
                        P1[:, :, i, i - 1] += c
                    elif nm == "s2":
                        continue  # two-round-old secant: zero for K<=2, not retained in the fast path
                    elif j is not None and 0 <= j < D:
                        M[:, :, i, j] += c
                        M[:, :, i, i] -= c
            self.C = M.float().cuda()
            if self.cx is not None:
                self.xdep = [i for i in range(D) if bool(self.cx[:, i].any()) and i >= self.segs[0][0]]
                self.cx = self.cx[:, self.xdep].float().cuda()
            self.P1 = P1.float().cuda() if bool(P1.abs().sum() > 0) else None
            self.prevbank = self.P1 is not None
            if P.get("mu") is not None:
                self.mu = (P["mu"].float() * arm.kv.gain).cuda().unflatten(-1, (eng.nkv, eng.hd))  # [2,D,L,nkv,hd]
        elif arm.kv.base in ("last", "lastx"):  # one bank for all executed loops: the last loop's K/V (moved by the final-state projection)
            self.share = True
            if arm.kv.base == "lastx":
                P = PROF["kv"][arm.kv.key]
                assert P["feats"] == ["xf"] and bool((P["coef"] == P["coef"][..., :1, :]).all())
                self.lx = (P["coef"][:, D - 1, :, 0, 0] * arm.kv.gain).float().cuda()  # [2,L]
        elif arm.kv.base not in ("stale", "l0"):
            raise ValueError("bench covers stale and mix KV arms")
        self.xix = torch.tensor(self.xdep, device="cuda", dtype=torch.long)
        if arm.hkey:
            self.H = PROF["hid"][arm.hkey].float().cuda() * arm.hgain
        self.live = [bool(self.H is not None and self.H[i].any()) for i in range(D + 1)]
        self.scal = None
        if self.H is not None and bool((self.H[:, :, :-1] == self.H[:, :1, :-1]).all()):
            self.scal = self.H[:, 0, :-1]  # scalar coefficients: no per-channel table needed
        self.hmu = self.H is not None and bool(self.H[..., -1].any())
        self.rig = LK.Rig(eng, None, self.segs, [arm], warm=self.warm, profile={"hid": {}, "kv": {}})

    @torch.no_grad()
    def __call__(self, tok, kmax):
        E = self.E
        if self.nat:
            self.calls += self.depth
            return E.decode(tok, self.depth, static_kmax=kmax)
        pos = E.pos.clone()
        ar = torch.arange(E.B, device=E.dev)
        ctx, posids, pe = E.step_ctx(pos, kmax)
        h, e = E.pre(tok.view(-1, 1), posids, ctx, pe)
        x = (E.s0[ar, pos] if FAM == "huginn" else h[:, 0]).float()
        tail, prevK = {}, {}
        xc, xin = [x] + [None] * D, [None] * D
        xc[:self.segs[0][0] + 1] = [x] * (self.segs[0][0] + 1)
        for si, (a0, W, K, S) in enumerate(self.segs):
            X = x[None].repeat(W + 1, 1, 1)
            if self.warm:
                for j in range(1, W):
                    if a0 + j in tail:
                        X[j] = tail[a0 + j]
            gc = E.group_ctx(a0, W, pos, kmax)
            ee = None if e is None else e.repeat(W, 1, 1)
            Yp = Xp = ps = None
            for k in range(K):
                Y = E.core(a0, X[:W].reshape(W * E.B, 1, -1).to(E.dtype), ee, gc[1], gc[0], gc[2])[:, 0].float().view(W, E.B, -1)
                self.calls += 1
                if self.prevbank and K > 1 and k == K - 2:
                    prevK[a0] = (E.Kcore[:, a0:a0 + W][:, :, ar, :, pos].clone(), E.Vcore[:, a0:a0 + W][:, :, ar, :, pos].clone())
                for j in range(W):
                    xin[a0 + j] = X[j]
                if self.arm.cs.on(si, k):
                    al, M = RET["anchors"].get(a0, RET["fallback"])
                    Xn = LK.aform_update(X, Y, a0, ps, al, M, self.arm.cs)
                else:
                    Xn = torch.cat([X[:1], Y])
                ps = Y - X[:-1] if not self.arm.cs.jac else None
                Yl, Ypp, Xl, Xpp = Y, Yp, X, Xp
                Yp, Xp, X = Y, X, Xn
            if self.H is not None and (self.arm.hwin is None or si in self.arm.hwin) and any(self.live[a0 + 1:a0 + S + 1]):
                hf = LK.Rig.hfeats(Yl, Ypp, Xl, Xpp, X, W)
                X = X.clone()
                for j in range(1, S + 1):
                    i = a0 + j
                    if not self.live[i]:
                        continue
                    if self.scal is not None:
                        dl = torch.tensordot(self.scal[i], hf[:, j - 1], 1)
                    else:
                        dl = torch.einsum("mbh,hm->bh", hf[:, j - 1], self.H[i, :, :-1])
                    z = X[j] + dl + (self.H[i, :, -1] if self.hmu else 0)
                    X[j] = V.retract(z, X[j]) if self.arm.hret else z
            x = X[S]
            for j in range(1, S + 1):
                xc[a0 + j] = X[j]
            tail = {a0 + j: X[j] for j in range(S + 1, W + 1)}
        lg = E.head(E.post_hidden(x[:, None].to(E.dtype), posids, ctx, pe)[:, 0])
        if self.share:
            self.shared(pos, ar, posids, xc[D], xin[D - 1], e)
        elif self.C is not None or self.l0:
            self.kv(pos, ar, posids, prevK, xc, xin, e)
        E.pos += 1
        return lg

    def shared(self, pos, ar, posids, xf, xl, e):
        E, a0 = self.E, self.segs[0][0]
        dP = None
        if self.lx is not None:
            self.rig.set_rope(posids)
            P = self.rig.project(torch.stack([xf, xl]), e)  # [2,2,L,B,C]
            dP = ((P[:, 0] - P[:, 1]) * self.lx[:, :, None, None])[:, None].unflatten(-1, (E.nkv, E.hd))  # [2,1,L,B,nkv,hd]
            dP = torch.stack([self.rig.rot(dP[0]), dP[1]])[:, 0].transpose(1, 2)  # [2,B,L,nkv,hd]
        for w, buf in enumerate((E.Kcore, E.Vcore)):
            b = buf[:, D - 1, ar, :, pos]  # [B,L,nkv,hd]
            if dP is not None:
                b = (b.float() + dP[w]).to(E.dtype)
            buf[:, a0:, ar, :, pos] = b[:, :, None].expand(-1, -1, D - a0, -1, -1)

    def kv(self, pos, ar, posids, prevK, xc=None, xin=None, e=None):
        E = self.E
        dP = None
        if self.xdep:
            self.rig.set_rope(posids)
            xc_ = torch.stack([xc[i] for i in self.xdep])
            if self.l0:
                P = self.rig.project(xc_, e, layers=[0])[:, :, 0].unflatten(-1, (E.nkv, E.hd))  # [2,n,B,nkv,hd]
                for w, buf in enumerate((E.Kcore, E.Vcore)):
                    q = self.rig.rot(P[0][:, None])[:, 0] if w == 0 else P[1]
                    for n, i in enumerate(self.xdep):
                        buf[0, i, ar, :, pos] = q[n].to(E.dtype)
                return
            dP = (self.rig.project(xc_, e) - self.rig.project(torch.stack([xin[i] for i in self.xdep]), e)) * self.cx[..., None, None]
            dP = dP.unflatten(-1, (E.nkv, E.hd))  # [2,n,L,B,nkv,hd]
            dP = torch.stack([self.rig.rot(dP[0]), dP[1]]).permute(0, 3, 2, 1, 4, 5)  # [2,B,L,n,nkv,hd]
        for w, buf in enumerate((E.Kcore, E.Vcore)):
            b = buf[:, :, ar, :, pos].float()  # [B,L,D,nkv,hd]
            new = torch.einsum("bljhd,lij->blihd", b, self.C[w])
            if self.P1 is not None:
                s = torch.zeros_like(b)
                for a0, (pk, pv) in prevK.items():
                    q = (pk, pv)[w].float()
                    s[:, :, a0:a0 + q.shape[2]] = b[:, :, a0:a0 + q.shape[2]] - q
                new = new + torch.einsum("bljhd,lij->blihd", s, self.P1[w])
            if dP is not None:
                new = new.index_add(2, self.xix, dP[w])
            if self.mu is not None:
                m = self.mu[w][:, :, None].expand(-1, -1, E.B, -1, -1)
                if w == 0:
                    self.rig.set_rope(posids)
                    m = self.rig.rot(m)
                new = new + m.permute(2, 1, 0, 3, 4)
            buf[:, :, ar, :, pos] = new.to(E.dtype)


def parity(eng, s):
    """fast KV commit == reference Rig.commit math on random banks (single-round features only)"""
    if s.nat or (s.C is None and not s.share):
        return None
    sh = (eng.L, eng.B, eng.nkv, eng.hd)
    pos = torch.full((eng.B,), 5, device="cuda")
    ar = torch.arange(eng.B, device="cuda")
    ver, prevK = [], {}
    g = [[(torch.randn(*sh, device="cuda").to(eng.dtype), torch.randn(*sh, device="cuda").to(eng.dtype)) for _ in range(2)] for _ in range(D)]
    two = {i for (a0, W, K, S) in s.segs if K > 1 for i in range(a0, a0 + W)}
    for i in range(D):
        ver.append([(None, *q) for q in (g[i] if i in two else g[i][1:])])
        eng.Kcore[:, i, ar, :, pos] = g[i][1][0].transpose(0, 1) if False else g[i][1][0].permute(1, 0, 2, 3)
        eng.Vcore[:, i, ar, :, pos] = g[i][1][1].permute(1, 0, 2, 3)
    for a0, W, K, S in s.segs:
        if K > 1:
            prevK[a0] = tuple(torch.stack([g[a0 + j][0][w] for j in range(W)]).permute(2, 1, 0, 3, 4) for w in (0, 1))
    ctx, posids, pe = eng.step_ctx(pos, 8)
    s.rig.set_rope(posids)
    P = PROF["kv"].get(s.arm.kv.key) or {"feats": [], "coef": torch.zeros(1)}
    s.rig.prof = {"kv": {s.arm.kv.key: {"feats": P["feats"], "coef": P["coef"].cuda().float(), "mu": None if P.get("mu") is None else P["mu"].cuda().float()}}, "hid": {}}
    rx = lambda: torch.randn(D + 1, eng.B, eng.H, device="cuda")  # noqa: E731
    xc, xin, e = rx(), rx(), (torch.randn(eng.B, 1, eng.H, device="cuda").to(eng.dtype) if FAM != "ouro" else None)
    xin[:s.segs[0][0]] = xc[:s.segs[0][0]]  # skipped loops have no unseen input
    if s.share:
        s.shared(pos, ar, posids, xc[D], xin[D - 1], e)
    else:
        s.kv(pos, ar, posids, prevK, xc, xin, e)
    fast = torch.stack([eng.Kcore[:, :, ar, :, pos].float(), eng.Vcore[:, :, ar, :, pos].float()])
    s.rig.need_xp = 2 if "xf" in P["feats"] else int("xp" in P["feats"])
    ver = [[(xin[i], *q[1:]) for q in v] for i, v in enumerate(ver)]
    ref = s.rig.commit(0, pos, {"ver": ver, "xc": xc}, e)
    rk = torch.stack([eng.Kcore[:, :, ar, :, pos].float(), eng.Vcore[:, :, ar, :, pos].float()])
    a0 = s.segs[0][0]  # banks of skipped loops are never read
    return float((fast - rk)[:, :, :, a0:].norm() / rk[:, :, :, a0:].norm())


res = []
items = [x.split("=", 1) for x in a.items.split(";") if x]
for B in map(int, a.Bs.split(",")):
    for ctx in map(int, a.ctxs.split(",")):
        kmax = ctx + 8
        need = 2.2 * (spec.family == "huginn") + 0
        try:
            eng = Engine(spec, model, B=B, T=kmax, D=D)
        except (torch.OutOfMemoryError, AssertionError) as ex:
            res.append({"B": B, "ctx": ctx, "skipped": type(ex).__name__})
            print("skip", B, ctx, type(ex).__name__, flush=True)
            torch.cuda.empty_cache()
            continue
        for q in (eng.Kpre, eng.Vpre, eng.Kcore, eng.Vcore, eng.Kpost, eng.Vpost):
            q.normal_(std=0.02)
        for b in range(B):
            eng.set_s0(b, b)
        tokv = torch.randint(100, 20000, (B,), device="cuda")
        G = []
        for nm, it in items:
            try:
                s = Step(eng, it)
                par = parity(eng, s)
                eng.pos[:] = ctx
                torch.cuda.synchronize()  # the new stream must not read positions / tokens before they are written
                strm = torch.cuda.Stream()
                with torch.cuda.stream(strm):
                    for _ in range(2):
                        s(tokv, kmax)
                        eng.pos[:] = ctx
                torch.cuda.synchronize()
                c0 = s.calls
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    lg = s(tokv, kmax)
                G.append((nm, it, g, s.calls - c0, par, lg, s))
            except torch.OutOfMemoryError:
                print("OOM", nm, B, ctx, flush=True)
                torch.cuda.empty_cache()
        T = {nm: [] for nm, *_ in G}
        for rep in range(a.reps):  # interleaved repetitions: drift affects every item equally
            for nm, it, g, *_ in G:
                for n in range(10 + a.n):
                    eng.pos[:] = ctx
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    g.replay()
                    torch.cuda.synchronize()
                    if n >= 10:
                        T[nm].append((time.perf_counter() - t) * 1e3)
        for nm, it, g, calls, par, lg, s in G:
            q = sorted(T[nm])
            r = {"model": a.model, "B": B, "ctx": ctx, "item": nm, "spec": it, "ms_med": st.median(q), "ms_p95": q[int(.95 * len(q))], "n": len(q), "grouped_F_calls": calls, "kv_parity": par,
                 "lane_evals": s.depth if s.nat else sum(x[1] * x[2] for x in s.segs), "tok_s": 1e3 * B / st.median(q)}
            nb = next((st.median(T[k]) for k, i_, *_ in G if i_ == "nat"), None)
            r["speedup_vs_native"] = nb / r["ms_med"] if nb else None
            res.append(r)
            print(f"B{B} ctx{ctx} {nm:14s} {r['ms_med']:.2f} ms p95 {r['ms_p95']:.2f} x{r['speedup_vs_native'] or 0:.3f} F={calls} par={par}", flush=True)
        del G, eng, lg, g, s
        torch.cuda.empty_cache()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "args": vars(a), "rows": res}, open(a.out, "w"), indent=1)
print("DONE", flush=True)
