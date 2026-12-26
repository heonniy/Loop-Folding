"""lf_v12 large-sample calibration of P: a REAL rollout of --arm (own history, BF16); per token only second moments of (features, targets) are accumulated (FP64), no states are stored.
features = observable before the first parallel call: v, b, r<l>, pm<i> (Ouro) / v, b, r<l>, e, pm32 (Huginn), rf (fixed random ReLU map, see lf_v12_rig.rf), 1.   targets = h*[av + k] - b of the first window.
Labels (sequential states under the same history) are used offline only.   out: $LF_RAW/lf_v12/gram/<model>/<tag>/<panel>_<role>_<skip>.pt"""
import argparse, json, os, time
import torch
from lf_v7_roll import setup, get_docs, load_prior, copy_prefix, Engine, stable_int, RAW
from loopfold import lf_v12_docs
from loopfold.lf_v12_rig import ALLOW, RF, Arm12, Eng10, Rig12, arm_id12, rf
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW)
for k in ("panel", "role", "tag", "arm"): ap.add_argument("--" + k, required=True)
for k, d in (("n_docs", 256), ("skip_docs", 0), ("P", 256), ("N", 256), ("every", 1), ("bd", 32), ("buf", 4096)): ap.add_argument("--" + k, type=int, default=d)
ap.add_argument("--split", default="lf_v12"); a = ap.parse_args(); lf_v12_docs.install(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
arm = Arm12("x=" + a.arm, D, a.model); arm.need_mem = True; ret = load_prior(a.model, fam)[0] if arm.cs.prior else None
docs, sha = get_docs(tok, a.panel, a.role, a.n_docs, a.skip_docs, fam, a.P, a.N, a.split); docs.sort(key=lambda r: len(r[2])); OUT = f"{RAW}/lf_v12/gram/{a.model}/{a.tag}"; os.makedirs(OUT, exist_ok=True); fn = f"{OUT}/{a.panel}_{a.role}_{a.skip_docs:04d}.pt"; t0 = time.time()
if os.path.exists(fn): print("ALLDONE already"); raise SystemExit
n_layers = len(model.model.layers if O else model.transformer.core_block); LY = [n_layers // 4, n_layers // 2, 3 * n_layers // 4]; w1 = min(arm.win); av, K = arm.win[w1]; assert av == 1
FE = ["v", "b"] + [f"r{l}" for l in LY] + ([f"pm{i}" for i in range(1, 5)] if O else ["e", f"pm{D}"])


class Tap:
    """one row per live token; everything of a batch step at once"""
    on = False; x = None

    def __call__(s, c):
        if not s.on or c["si"] != 0: return
        r = s.r; q = r._keep(); hs = r.teacher(c["h0"], c["e"], c["pos"], c["kmax"]).clone(); r._put(q); h1 = c["Y"][0].float(); x0 = c["h0"].float(); rec = r.E.rec if r.E.rec is not None else r.lrec[0][0]; n = x0.shape[0]
        g = {"v": h1 - x0, "b": h1, **{f"r{l}": rec.r[l][:n, 0].float() for l in LY}, **({} if O else {"e": c["e"][:, 0].float()}), **{f: r.mem[int(f[2:])].float() for f in FE if f[:2] == "pm"}}
        assert float((hs[1].float() - h1).abs().max()) < .5 * float(h1.abs().max()); s.x = torch.cat([g[f] for f in FE] + [rf(g["v"], g["b"], g[f"pm{D}"]), torch.ones(n, 1, device=x0.device)] + [hs[av + k].float() - h1 for k in range(1, K + 1)], -1)


H = None; buf, nb, N_, XX, XT, TT = [], 0, 0, None, None, None


def flush():
    global buf, nb, N_, XX, XT, TT
    if not buf: return
    z = torch.cat(buf); nx = len(FE) * H + RF + 1; x, t = z[:, :nx], z[:, nx:]; assert torch.isfinite(z).all()
    if XX is None: XX, XT, TT = torch.zeros(nx, nx, dtype=torch.float64, device="cuda"), torch.zeros(nx, t.shape[1], dtype=torch.float64, device="cuda"), torch.zeros(K, 2, dtype=torch.float64, device="cuda")
    XX += x.T @ x; XT += x.T @ t; TT[:, 0] += (t.double() ** 2).sum(0).view(K, H).sum(-1); N_ += len(z); buf, nb = [], 0


with torch.no_grad():
    for bi, i0 in enumerate(range(0, len(docs), a.bd)):
        ba = docs[i0:i0 + a.bd]; B = len(ba); n = max(len(t) for _, _, t in ba) - 1; T_ = max(len(p) for _, p, _ in ba) + n + 3; N = Engine(spec, model, B=B, T=T_, D=D); st = []
        for z in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost): z.zero_()
        for d, (u, p, t) in enumerate(ba): N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); st.append(N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
        E = Eng10(spec, model, B=B, T=T_, D=D, bank_map=list(range(D)), impl="triton"); pl = torch.tensor([len(p) for _, p, _ in ba], device="cuda"); copy_prefix(E, N, slice(0, B), int(pl.max())); H = E.H
        if not O: E.s0.copy_(N.s0)
        del N; r = Rig12(E, arm, ret, mem=torch.stack(st, 1)); tp = r.tap = Tap(); tp.r = r
        for k in range(n):
            pos = pl + k; km = int(pos.max()) + 1; ids = torch.tensor([t[min(k, len(t) - 1)] for _, _, t in ba], device="cuda"); ok = torch.tensor([k + 1 < len(t) for _, _, t in ba], device="cuda"); tp.on = k % a.every == (a.every // 2 if a.every > 1 else 0)
            h0, e, c = r.begin(ids, pos, km); r.run10(h0, e, pos, km); E.commit(pos=pos)
            if tp.on: buf.append(tp.x[ok]); nb += len(buf[-1]); nb >= a.buf and flush()
        r.tap = None; r.close(); E.close(); del E, r, tp; torch.cuda.empty_cache(); print(bi, B, n, N_ + nb, round(time.time() - t0), flush=True)
    flush()
torch.save(dict(XX=XX.float().cpu(), XT=XT.float().cpu(), TT=TT[:, 0].cpu(), n=N_, docs=len(docs), feats=FE, H=H, K=K, rf=RF, cfg=dict(vars(a), split_sha=sha, arm_id=arm_id12(arm, "triton", "bf16"), coef=arm.csha, revision=spec.revision)), fn + ".tmp"); os.replace(fn + ".tmp", fn); print("ALLDONE", N_, round(time.time() - t0), f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.0f}G")
