"""Huginn, LATER windows (lf_v12_gram.py is the first window): one moment matrix per window, features known before that window's call: v, v2, b, e, pm32, 1; targets h*[av + k] - b.
lf_v12 large-sample calibration of P: a REAL rollout of --arm (own history, BF16); per token only second moments of (features, targets) are accumulated (FP64), no states are stored.
features = observable before the first parallel call: v, b, r<l>, pm<i> (Ouro) / v, b, r<l>, e, pm32 (Huginn), rf (fixed random ReLU map, see lf_v12_rig.rf), 1.   targets = h*[av + k] - b of the first window.
Labels (sequential states under the same history) are used offline only.   out: $LF_RAW/lf_v12/gram/<model>/<tag>/<panel>_<role>_<skip>.pt"""
import argparse, json, os, time
import torch
from lf_v7_roll import setup, get_docs, load_prior, copy_prefix, Engine, stable_int, RAW
from loopfold import lf_v12_docs
from loopfold.lf_v12_rig import ALLOW, Arm12, Eng10, Rig12, arm_id12
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW)
for k in ("panel", "role", "tag", "arm"): ap.add_argument("--" + k, required=True)
for k, d in (("n_docs", 256), ("skip_docs", 0), ("P", 256), ("N", 256), ("every", 1), ("bd", 32), ("buf", 4096)): ap.add_argument("--" + k, type=int, default=d)
ap.add_argument("--split", default="lf_v12"); a = ap.parse_args(); lf_v12_docs.install(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
arm = Arm12("x=" + a.arm, D, a.model); arm.need_mem = True; ret = load_prior(a.model, fam)[0] if arm.cs.prior else None
docs, sha = get_docs(tok, a.panel, a.role, a.n_docs, a.skip_docs, fam, a.P, a.N, a.split); docs.sort(key=lambda r: len(r[2])); OUT = f"{RAW}/lf_v12/gram/{a.model}/{a.tag}"; os.makedirs(OUT, exist_ok=True); fn = f"{OUT}/{a.panel}_{a.role}_{a.skip_docs:04d}.pt"; t0 = time.time()
if os.path.exists(fn): print("ALLDONE already"); raise SystemExit
assert not O; w1 = min(arm.win); WS = [w for w in sorted(arm.win) if w != w1]; FE = ["v", "v2", "b", "e", f"pm{D}"]


class Tap:
    on = False; x = None

    def __call__(s, c):
        if not s.on: return
        r, si = s.r, c["si"]
        if si == 0: q = r._keep(); s.hs = r.teacher(c["h0"], c["e"], c["pos"], c["kmax"]).clone(); r._put(q); s.x = {}
        if si not in WS: return
        av, K = arm.win[si]; assert c["avail"] == av; st = {**c["com"], **c["tail"]}; b = st[av].float(); e = c["e"][:, 0].float()
        s.x[si] = torch.cat([b - st[av - 1].float(), st[av - 1].float() - st[av - 2].float(), b, e, r.mem[D].float(), torch.ones(len(b), 1, device=b.device)] + [s.hs[av + k].float() - b for k in range(1, K + 1)], -1)


H = None; buf, nb, N_, S = [], 0, 0, {}


def flush():
    global buf, nb, N_
    if not buf: return
    nx = len(FE) * H + 1
    for w in WS:
        z = torch.cat([q[w] for q in buf]); x, t = z[:, :nx], z[:, nx:]; assert torch.isfinite(z).all(); K = arm.win[w][1]
        if w not in S: S[w] = dict(XX=torch.zeros(nx, nx, dtype=torch.float64, device="cuda"), XT=torch.zeros(nx, t.shape[1], dtype=torch.float64, device="cuda"), TT=torch.zeros(K, dtype=torch.float64, device="cuda"))
        S[w]["XX"] += x.T @ x; S[w]["XT"] += x.T @ t; S[w]["TT"] += (t.double() ** 2).sum(0).view(K, H).sum(-1)
    N_ += len(z); buf, nb = [], 0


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
            if tp.on: buf.append({w: x[ok] for w, x in tp.x.items()}); nb += int(ok.sum()); nb >= a.buf and flush()
        r.tap = None; r.close(); E.close(); del E, r, tp; torch.cuda.empty_cache(); print(bi, B, n, N_ + nb, round(time.time() - t0), flush=True)
    flush()
torch.save(dict(S={w: {k: (v.float() if k != "TT" else v).cpu() for k, v in q.items()} for w, q in S.items()}, win={w: arm.win[w] for w in WS}, n=N_, docs=len(docs), feats=FE, H=H, cfg=dict(vars(a), split_sha=sha, arm_id=arm_id12(arm, "triton", "bf16"), coef=arm.csha, revision=spec.revision)), fn + ".tmp"); os.replace(fn + ".tmp", fn); print("ALLDONE", N_, round(time.time() - t0), f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.0f}G")
