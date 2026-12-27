"""lf_v14 calibration moments from a REAL rollout of --arm (own history, BF16); only second moments are kept (no states, no text). Labels are offline only.
--p 1    first predicted window: features v, b, r<l>, pm<i>, rf (lf_v12_gram.py); Huginn's later windows: v, v2, b, e, pm32 (lf_v12_gramL.py); targets h*[av + k] - b
--kv 1   K/V corrector (S3). stale depth i: features = observables of lf_v14_rig.kfeat (--kf); targets = exact re-evaluation at the adopted input minus what the call wrote, pre-RoPE, every layer: K then V
         MqK [L,nkv,hd,hd] second moment of the LATER queries of that bank seen from an earlier key position (query un-rotated by 1..64 positions)
--kg n   gradients every n-th token: d (later NLL) / d K, V and d (later KL to Full) / d K, V of every stored position, summed over the later tokens of the document; XGn, XGk = features' x gradient, MgK, MgV = second moments per head (of the NLL gradient)
out: $LF_RAW/lf_v14/gram/<model>/<tag>/<panel>_<role>_<skip>.pt"""
import argparse, json, os, time
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch
from lf_v7_roll import setup, get_docs, load_prior, copy_prefix, Engine, stable_int, RAW
from loopfold import lf_v14_docs, lf_v14_grad as GR
from loopfold.lf_v12_rig import RF, rf
from loopfold.lf_v14_rig import ALLOW, Arm14, Rig14, arm_id14, coef
from loopfold.lf_v13_rig import scal_last
from loopfold.lf_v10_rig import Eng10
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW)
for k in ("panel", "role", "tag", "arm"): ap.add_argument("--" + k, required=True)
for k, d in (("n_docs", 256), ("skip_docs", 0), ("P", 256), ("N", 256), ("every", 1), ("bd", 32), ("buf", 4096), ("p", 0), ("kv", 0), ("kg", 0), ("tr", 0)): ap.add_argument("--" + k, type=int, default=d)
ap.add_argument("--kf", default=""); ap.add_argument("--kmap", default=""); ap.add_argument("--split", default="lf_v14"); a = ap.parse_args(); lf_v14_docs.install(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
arm = Arm14("x=" + a.arm, D, a.model); arm.need_mem = arm.need_rec = True; ret = load_prior(a.model, fam)[0] if arm.cs.prior else None; DEP = list(arm.stale); KF = (a.kf or ("d+u+dy+x+la+lm" if O else "d+u")).split("+")
docs, sha = get_docs(tok, a.panel, a.role, a.n_docs, a.skip_docs, fam, a.P, a.N, a.split); docs.sort(key=lambda r: len(r[2])); OUT = f"{RAW}/lf_v14/gram/{a.model}/{a.tag}"; os.makedirs(OUT, exist_ok=True); fn = f"{OUT}/{a.panel}_{a.role}_{a.skip_docs:04d}.pt"; t0 = time.time()
if os.path.exists(fn): print("ALLDONE already"); raise SystemExit
nl_ = len(model.model.layers if O else model.transformer.core_block); LY = [nl_ // 4, nl_ // 2, 3 * nl_ // 4]; w1 = min(arm.win); av1, K1 = arm.win[w1]; WS = [w for w in sorted(arm.win) if w != w1]
FE = ["v", "b"] + [f"r{l}" for l in LY] + ([f"pm{i}" for i in range(1, 5)] if O else ["e", f"pm{D}"]); FL = ["v", "v2", "b", "e", f"pm{D}"]; T_, NT = {}, {}      # moments, counts
f64 = lambda *s: torch.zeros(*s, dtype=torch.float64, device="cuda"); f32 = lambda *s: torch.zeros(*s, device="cuda")  # noqa


class Mom:
    """buffered XX, XT, TT"""
    def __init__(s, dt=f64): s.b, s.n, s.N, s.dt, s.XX = [], 0, 0, dt, None
    def add(s, x, t):  # noqa
        s.b.append((x, t)); s.n += len(x)
        if s.n >= a.buf: s.flush()
    def flush(s):  # noqa
        if not s.b: return
        x, t = (torch.cat(q) for q in zip(*s.b)); assert torch.isfinite(x).all() and torch.isfinite(t).all(); x = torch.cat([x, torch.ones_like(x[:, :1])], 1)
        if s.XX is None: s.XX, s.XT, s.TT = f64(x.shape[1], x.shape[1]), s.dt(x.shape[1], t.shape[1]), f64(t.shape[1])
        s.XX += x.T @ x; s.XT += x.T @ t; s.TT += t.double().pow(2).sum(0); s.N += len(x); s.b, s.n = [], 0
    def out(s): s.flush(); return dict(XX=s.XX.float().cpu(), XT=s.XT.float().cpu(), TT=s.TT.cpu(), n=s.N)  # noqa


class Tap:
    """P moments of one token"""
    on, ok, M, tr, i0 = False, None, {}, [], 0

    def __call__(s, c):
        if not (s.on and a.p): return
        r, si = s.r, c["si"]
        if si == 0: q = r._keep(); s.hs = r.teacher(c["h0"], c["e"], c["pos"], c["kmax"]).clone(); r._put(q)
        if si == 0:
            h1, x0 = c["Y"][0].float(), c["h0"].float(); rec = r.E.rec if r.E.rec is not None else r.lrec[0][0]; n = len(x0); g = {"v": h1 - x0, "b": h1, **{f"r{l}": rec.r[l][:n, 0].float() for l in LY}, **({} if O else {"e": c["e"][:, 0].float()}), **{f: r.mem[int(f[2:])].float() for f in FE if f[:2] == "pm"}}
            x = torch.cat([g[f] for f in FE] + [rf(g["v"], g["b"], g[f"pm{D}"])], -1); av, K, w = av1, K1, "1"; b = h1
        elif si in WS:
            av, K = arm.win[si]; st = {**c["com"], **c["tail"]}; b = st[av].float(); w = str(si); x = torch.cat([b - st[av - 1].float(), st[av - 1].float() - st[av - 2].float(), b, c["e"][:, 0].float(), r.mem[D].float()], -1)
        else: return
        if a.tr and w == "1": s.tr.append((torch.cat([x[:, :len(FE) * r.H], b, x0, r.mem[D].float()], -1)[s.ok].half().cpu(), torch.cat([s.hs[av + k].float() - b for k in range(1, K + 1)], -1)[s.ok].half().cpu(), s.ok.nonzero()[:, 0].cpu() + s.i0))      # rows, only for the token-wise step gate (role cal)
        s.M.setdefault(w, Mom(f64 if O else f32)).add(x[s.ok], torch.cat([s.hs[av + k].float() - b for k in range(1, K + 1)], -1)[s.ok])


class Rig(Rig14):
    """after every token: K/V features and exact re-evaluation at the adopted inputs"""
    row = None

    def remember(self, allY, pin, com, e, pos, kmax):
        if (a.kv or a.kg) and self.row is not None:
            x = torch.stack([torch.cat([self.lf(f, i) for f in KF], -1) for i in DEP]); t = None      # [dep,B,F]
            if a.kv and self.row["on"]:
                k0, v0 = self.E.Ks[:, DEP].float(), self.E.Vs[:, DEP].float(); s = self._keep(); o = [], []
                for q in range(0, len(DEP), 8):
                    dq = DEP[q:q + 8]; self.E.lanes = tuple(dq); self.group(dq[0], torch.stack([self.tgt(com, i) for i in dq]), e, pos, kmax, oracle=True); self.E.lanes = None; o[0].append(self.E.Ks[:, dq].float()), o[1].append(self.E.Vs[:, dq].float())
                self._put(s); self.rope10(pos); t = torch.stack([self._rh.rot((torch.cat(o[0], 1) - k0).transpose(0, 1).flatten(0, 1)[:, None], inv=True)[:, 0].view(len(DEP), self.L, self.Bd, self.E.nkv, self.E.hd), (torch.cat(o[1], 1) - v0).transpose(0, 1)])      # [2,dep,L,B,nkv,hd]
            self.row.update(x=x, t=t)
            if a.kmap:      # what the online rule may see (the same 21 scalars as Rig14.corr10) and the exact current-token gain of H
                X, Y = self.xy_[1]; self.row.update(s=scal_last(X, Y, Y[1], self.x0, self.ft13("a3", X, Y, None, 2, 1, e), .25), y4=Y[2].clone())
        super().remember(allY, pin, com, e, pos, kmax)

    def tgt(self, com, i): return com[i]      # noqa   s_K: y3 by default, z3 when the arm says sk=z
    def lf(self, f, i): return self.kfeat(f, i)      # noqa   one definition for the fit and the executor


KM = {i: Mom(f32) for i in DEP}; MqK = {i: 0. for i in DEP}; nq = 0; GX, GM, gn = {}, {}, 0; DEL = (1, 2, 4, 8, 16, 32, 64); GX2 = {}


LAB = {k: [] for k in ("s", "hb", "kb", "u", "k")}; KW = coef(a.model, a.kmap)[0]["K"] if a.kmap else None


def labels(E, r, rows, gK, pl):
    """per token: s, hb = NLL(H on) - NLL(H off) now, kb [dep, K|V, nll|kl] = first-order change of the later loss when the K/V map is applied at this position"""
    for (k, ok, x), (s, hb) in zip(rows, r.lab):
        p = pl + k; w = ok.nonzero()[:, 0]; r.rope10(p); kb = torch.zeros(len(w), len(DEP), 2, 2, device="cuda")
        for m_, i in enumerate(DEP):
            m = KW[str(i)]; ix = torch.cat([torch.arange(KF.index(f) * E.H, (KF.index(f) + 1) * E.H) for f in m["feats"]]).cuda(); c = (x[m_][w].float()[:, ix] - m["m"].flatten()) @ m["V"]
            for z, (U, b) in enumerate((("UK", "bK"), ("UV", "bV"))):
                D_ = torch.einsum("br,lrc->blc", c, m[U]) + m[b][None]
                for q, lo in enumerate("nk"): g_ = torch.stack([gK[lo][(l, i)][z][torch.arange(len(p), device="cuda"), :, p] for l in range(E.L)]).float(); g_ = r.unrot(g_) if z == 0 else g_; kb[:, m_, z, q] = (g_[:, w].transpose(0, 1).flatten(2) * D_).sum((1, 2))
        for n_, v in (("s", s[w]), ("hb", hb[w]), ("kb", kb), ("u", w + bi_[0]), ("k", torch.full_like(w, k))): LAB[n_].append(v.cpu())


bi_ = [0]


def grads(E, r, g, rows, gK, pl):
    """rows: per token (k, ok, x [dep,B,F]); gK[loss][(l,i)] = [gradK, gradV] accumulated over later tokens, [B,nkv,T,hd]"""
    global gn
    for m_, i in enumerate(DEP):
        for lo in ("n", "k"):
            Gs = [[], []]; X = []
            for k, ok, x in rows:
                p = pl + k; w = ok.nonzero()[:, 0]; r.rope10(p); q = [torch.stack([gK[lo][(l, i)][z][torch.arange(len(p), device="cuda"), :, p] for l in range(E.L)]).float() for z in (0, 1)]; q[0] = r.unrot(q[0]); X.append(x[m_][w].float()); [Gs[z].append(q[z][:, w].transpose(0, 1).flatten(1)) for z in (0, 1)]
            X = torch.cat(X); X = torch.cat([X, torch.ones_like(X[:, :1])], 1); G = [torch.cat(q) for q in Gs]
            for z in (0, 1):
                key = (i, lo, "KV"[z]); v = X.T @ G[z]; GX[key] = GX.get(key, 0.) + v; h = G[z].view(len(X), E.L, E.nkv, E.hd)
                if lo == "n": GM[i, "KV"[z]] = GM.get((i, "KV"[z]), 0.) + torch.einsum("nlhi,nlhj->lhij", h, h).double()
            if lo == "n": GX2[i] = GX2.get(i, 0.) + (X.T @ X).double()
            if lo == "n" and m_ == 0: gn += len(X)


with torch.no_grad():
    for bi, i0 in enumerate(range(0, len(docs), a.bd)):
        ba = docs[i0:i0 + a.bd]; B = len(ba); n = max(len(t) for _, _, t in ba) - 1; T = max(len(p) for _, p, _ in ba) + n + 3; N = Engine(spec, model, B=B, T=T, D=D); st = []
        for z in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost): z.zero_()
        for d, (u, p, t) in enumerate(ba): N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); st.append(N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
        E = Eng10(spec, model, B=B, T=T, D=D, bank_map=list(range(D)), impl="triton"); pl = torch.tensor([len(p) for _, p, _ in ba], device="cuda"); copy_prefix(E, N, slice(0, B), int(pl.max()))
        if not O: E.s0.copy_(N.s0)
        del N; r = Rig(E, arm, ret, mem=torch.stack(st, 1)); tp = r.tap = Tap(); tp.r = r; tp.i0 = i0; rows = []; r.lab = []; g = GR.RigG(E, arm, r, ret) if a.kg or a.kv else None; gK = {lo: {(l, i): [torch.zeros(B, E.nkv, T, E.hd, device="cuda") for _ in "KV"] for l in range(E.L) for i in DEP} for lo in ("n", "k")} if a.kg else None
        for k in range(n):
            pos = pl + k; km = int(pos.max()) + 1; ids, nx = (torch.tensor([t[min(k + q, len(t) - 1)] for _, _, t in ba], device="cuda") for q in (0, 1)); ok = torch.tensor([k + 1 < len(t) for _, _, t in ba], device="cuda"); tp.on, tp.ok = k % a.every == (a.every // 2 if a.every > 1 else 0), ok
            h0, e, c = r.begin(ids, pos, km); Q = {}
            if g is not None and ((a.kg and k % a.kg == 0 and k) or (a.kv and k % 16 == 5)):      # functional copy of the same token: queries of every bank, and gradients with respect to the stored K, V
                GR.QTAP = lambda l, d_, q: Q.__setitem__((l, d_), q.detach().float()) if d_ in DEP else None
                if a.kg: GR.HIST.update({(l, i): tuple(t[l, E.bidx[i]].detach().clone().requires_grad_() for t in (E.Kb, E.Vb)) for l in range(E.L) for i in DEP})
                with torch.set_grad_enabled(bool(a.kg)):
                    gr = g.grad_run(h0, e, pos, km) if a.kg else None
                    if not a.kg:
                        with torch.no_grad(): g.eps, g.z_, g.mems, g.pr, g.rings, g.kvf, g.mem, g.dst, g.trace = {}, {}, r.mems, r.pr, r.rings, r.kvf, r.mem, r.dst, None; kp = (E.rec, E.lanes, E.probe); g.run10(h0, e, pos, km); E.rec, E.lanes, E.probe = kp
                    if a.kg:
                        q_ = r._keep(); keep = E.Kpost.clone(), E.Vpost.clone(); hs = r.teacher(h0 if arm.mix is None else arm.mix * h0 + (1 - arm.mix) * r.mem[D], e, pos, km).clone(); r._put(q_); lps = torch.log_softmax(r.readout(hs[D], c), -1); E.Kpost.copy_(keep[0]), E.Vpost.copy_(keep[1])
                        with torch.enable_grad(): lp = torch.log_softmax(GR.readout_f(E, gr["final"], pos, km), -1); LS = {"n": -(lp.gather(-1, nx[:, None])[:, 0] * ok).sum(), "k": ((lps.exp() * (lps - lp)).sum(-1) * ok).sum()}
                        leaf = [t for l in range(E.L) for i in DEP for t in GR.HIST[l, i]]
                        for lo in ("n", "k"):
                            G = torch.autograd.grad(LS[lo], leaf, retain_graph=lo == "n"); it = iter(G)
                            for l in range(E.L):
                                for i in DEP: [gK[lo][l, i][z].add_(next(it).float(), alpha=float(a.kg)) for z in (0, 1)]
                        gr = lp = LS = G = it = leaf = None; g.eps, g.z_ = {}, {}
                GR.HIST.clear(); GR.QTAP = None
                if a.kv and Q:
                    for de in DEL:
                        r.rope10((pos - de).clamp_min(0))
                        for i in DEP: z = torch.stack([Q[l, i] for l in range(E.L)]); z = r._rh.rot(z[:, None], inv=True)[:, 0][:, ok].unflatten(2, (E.nkv, -1)); MqK[i] = MqK[i] + torch.einsum("lbhgi,lbhgj->lhij", z, z).double()
                    nq += int(ok.sum()) * len(DEL)
            r.row = dict(on=tp.on); r.fin_ = r.run10(h0, e, pos, km)["final"]; E.commit(pos=pos)
            if a.kv and tp.on:
                for m_, i in enumerate(DEP): KM[i].add(r.row["x"][m_][ok], r.row["t"][:, m_][:, :, ok].permute(2, 0, 1, 3, 4).flatten(1))
            if a.kg: rows.append((k, ok, r.row["x"].half()))
            if a.kmap: LM_ = model.lm_head.weight.float(); nl_t = lambda h: -torch.log_softmax(h.float() @ LM_.T, -1).gather(-1, nx[:, None])[:, 0]; r.lab.append((r.row["s"], nl_t(r.fin_) - nl_t(r.row["y4"])))  # noqa
        if a.kmap: bi_[0] = i0; labels(E, r, rows, gK, pl)
        elif a.kg: grads(E, r, g, rows, gK, pl)
        r.tap = None; r.close(); E.close(); L_, NK, HD, H_ = E.L, E.nkv, E.hd, E.H; del E, r, tp, g, gK, rows; torch.cuda.empty_cache(); print(bi, B, n, round(time.time() - t0), f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.0f}G", flush=True)
    out = dict(docs=len(docs), H=H_, L=L_, nkv=NK, hd=HD, rf=RF, feats=FE, featsL=FL, kf=KF, dep=DEP, win={str(w): v for w, v in arm.win.items()}, w1=w1, cfg=dict(vars(a), split_sha=sha, arm_id=arm_id14(arm, "triton", "bf16"), coef=arm.csha, revision=spec.revision))
    if a.p: out["P"] = {w: m.out() for w, m in Tap.M.items()}
    if a.tr: out["tr"] = tuple(torch.cat(q) for q in zip(*Tap.tr))
    if a.kv: out["KV"] = {i: dict(m.out(), Mq=(MqK[i] / nq).float().cpu()) for i, m in KM.items()}
    if a.kmap: out["lab"] = {k: torch.cat(v) for k, v in LAB.items()}
    elif a.kg: out["G"] = {i: dict(n=gn, XX=GX2[i].float().cpu(), **{f"X{lo}{z}": (GX[i, lo, z]).cpu() for lo in "nk" for z in "KV"}, MK=(GM[i, "K"] / gn).float().cpu(), MV=(GM[i, "V"] / gn).float().cpu()) for i in DEP}
torch.save(out, fn + ".tmp"); os.replace(fn + ".tmp", fn); print("ALLDONE", round(time.time() - t0), f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.0f}G")
