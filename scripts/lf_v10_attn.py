"""lf_v10 KV-A, fixed future query. One token's K, V are written in several ways from the same state (latest evaluation, the approximate corrections, exact at the
adopted input z, exact at the sequential state h*; K only, V only). With the REAL queries of the next tokens under the baseline history held fixed, per written
variant: |change of the key score|, change of the softmax mass on that token, relative change of the attention output (closed form, one key replaced).
Separately every variant is rolled out for the same tokens with the baseline policy: summed dNLL. Diagnostic only, no online arm reads any of this."""
import argparse, math, os, time
import numpy as np, torch
from lf_v7_roll import setup, get_docs, copy_prefix, Engine, stable_int, RAW
from lf_v10_jobs import B as BASE, body
from loopfold.lf_v10_rig import Eng10 as Eng9
from loopfold.lf_v10_rig import ALLOW, Arm10, Rig10
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW); ap.add_argument("--panel", required=True)
for k, d in (("n_docs", 16), ("skip_docs", 0), ("P", 256), ("N", 128), ("fut", 16), ("bd", 4)): ap.add_argument("--" + k, type=int, default=d)
a = ap.parse_args(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
VAR = {"latest": "", "dl.25": "dl:.25", "dl.5": "dl:.5", "z": "kx:ex=z", "zK": "kx:ex=z/K", "zV": "kx:ex=z/V", "hs": "kx:ex=hs", "hsK": "kx:ex=hs/K", "hsV": "kx:ex=hs/V"}; OFF = (8, 24, 48, 76)
docs, _ = get_docs(tok, a.panel, "dev", a.n_docs, a.skip_docs, fam, a.P, a.N); docs.sort(key=lambda r: len(r[2])); OUT = f"{RAW}/lf_v10/attn/{a.model}/{a.panel}"; os.makedirs(OUT, exist_ok=True); t0 = time.time(); REC = []
BK = ("Kb", "Vb", "Kpre", "Vpre", "Kpost", "Vpost")


def watch(E, st):
    """after each attention call of the baseline engine: effect of replacing the K, V of position st['pos'] for every variant"""
    f0 = E.lanes_attention

    def f(l, i0, W, q, k, v, ctx, scale, win):
        out = f0(l, i0, W, q, k, v, ctx, scale, win)
        if st.get("on"):
            dep = E.lanes or tuple(range(i0, i0 + W)); B = E.B; ar = torch.arange(B, device="cuda"); pos = ctx.posids.view(W, B)[0]; T = int(pos.max()) + 1
            for j, d in enumerate(dep):
                if d not in st["stale"]: continue
                p = E.bidx[d]; r = E.nh // E.nkv; ex = lambda t: t.repeat_interleave(r, 1).float()  # noqa
                Kh, Vh = ex(E.Kb[l, p][:, :, :T]).clone(), ex(E.Vb[l, p][:, :, :T]).clone(); Kh[ar, :, pos], Vh[ar, :, pos] = ex(k[j]), ex(v[j]); s = torch.einsum("bhd,bhtd->bht", q[j].float(), Kh) * scale
                s = s.masked_fill(torch.arange(T, device="cuda")[None, None] > pos[:, None, None], -1e30); m = s.max(-1, keepdim=True).values; e = (s - m).exp(); Z = e.sum(-1); N = torch.einsum("bht,bhtd->bhd", e, Vh); o0 = N / Z[..., None]; w = st["pos"]; e0 = e[ar, :, w]; v0 = Vh[ar, :, w]
                for n, (Kn, Vn) in st["var"].items():
                    kn, vn = ex(Kn[l, d]), ex(Vn[l, d]); s1 = (q[j].float() * kn).sum(-1) * scale; e1 = (s1 - m[..., 0]).exp(); Z1 = Z - e0 + e1; o1 = (N - e0[..., None] * v0 + e1[..., None] * vn) / Z1[..., None]
                    a_ = st["acc"].setdefault(n, torch.zeros(4, B, device="cuda")); a_[0] += (s1 - s[ar, :, w]).abs().mean(-1); a_[1] += (e1 / Z1 - e0 / Z).mean(-1); a_[2] += (o1 - o0).flatten(1).norm(dim=-1) / o0.flatten(1).norm(dim=-1).clamp_min(1e-20); a_[3] += 1
        return out
    E.lanes_attention = f


with torch.no_grad():
    for i0 in range(0, len(docs), a.bd):
        ba = docs[i0:i0 + a.bd]; b = len(ba); T = max(len(p) for _, p, _ in ba) + max(OFF) + a.fut + 4; N = Engine(spec, model, B=b, T=T, D=D); pf = []
        for z in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost): z.zero_()
        for d, (u, p, t) in enumerate(ba): N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); pf.append(N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
        pl = torch.tensor([len(p) for _, p, _ in ba], device="cuda"); mk = lambda: Eng9(spec, model, B=b, T=T, D=D, bank_map=list(range(D)), impl="triton")  # noqa
        W, F, X = mk(), mk(), mk(); copy_prefix(W, N, slice(0, b), int(pl.max())); mem = torch.stack(pf, 1).clone()
        if not O:
            for E in (W, F, X): E.s0.copy_(N.s0)
        del N; rb = Rig10(W, Arm10("x=" + body(a.model), D), mem=mem); st = {"stale": rb.arm.stale}; watch(F, st); fr = {}
        at = lambda k: (torch.tensor([t[min(k, len(t) - 1)] for _, _, t in ba], device="cuda"), torch.tensor([t[min(k + 1, len(t) - 1)] for _, _, t in ba], device="cuda"), [k + 1 < len(t) for _, _, t in ba])  # noqa
        def roll(E, k0, rs, m0, n):  # noqa
            r = Rig10(E, Arm10("x=" + body(a.model), D), mem=m0.clone()); [x.copy_(y) for x, y in zip(r.states()[1:], rs)]; L = np.zeros(b)
            for k in range(k0, k0 + n):
                ids, nx, ok = at(k); pos = pl + k; km = int(pos.max()) + 1; h0, e, c = r.begin(ids, pos, km); q = r.run10(h0, e, pos, km); lg = r.readout(q["final"], c); r.mem.copy_(q["xc"]); E.commit(pos=pos); L += np.where(ok, -torch.log_softmax(lg.float(), -1).gather(-1, nx[:, None])[:, 0].cpu().numpy(), np.nan)
            r.close(); return L
        for k in range(max(OFF) + 1):
            ids, nx, ok = at(k); pos = pl + k; km = int(pos.max()) + 1
            if k in OFF:
                m0, r0 = mem.clone(), [t.clone() for t in rb.states()[1:]]; var = {}; [getattr(X, n).copy_(getattr(W, n)) for n in BK]
                for n, op in VAR.items():
                    r = Rig10(X, Arm10("v=" + body(a.model, K=op), D), mem=m0.clone()); [x.copy_(y) for x, y in zip(r.states()[1:], r0)]; h0, e, c = r.begin(ids, pos, km); q = r.run10(h0, e, pos, km); r.readout(q["final"], c); var[n] = (X.Ks.clone(), X.Vs.clone()); r.close()
            h0, e, c = rb.begin(ids, pos, km); q = rb.run10(h0, e, pos, km); rb.readout(q["final"], c); mem.copy_(q["xc"]); W.commit(pos=pos)
            if k in OFF:
                base = (W.Ks.clone(), W.Vs.clone()); m1, r1 = mem.clone(), [t.clone() for t in rb.states()[1:]]; [getattr(F, n).copy_(getattr(W, n)) for n in BK]; st.update(on=True, pos=pos, var=var, acc={}); L0 = roll(F, k + 1, r1, m1, a.fut); st["on"] = False; ar = torch.arange(b, device="cuda"); sd = rb.arm.stale
                nr = lambda x, y: ((x - y).float()[:, sd].pow(2).sum((0, 1, 3, 4)).sqrt() / y.float()[:, sd].pow(2).sum((0, 1, 3, 4)).sqrt()).cpu().numpy()  # noqa
                for n, (Kn, Vn) in var.items():
                    [getattr(X, w).copy_(getattr(W, w)) for w in BK]; X.Ks.copy_(Kn); X.Vs.copy_(Vn); X.commit(pos=pos); L1 = roll(X, k + 1, r1, m1, a.fut); q_ = (st["acc"][n][:3] / st["acc"][n][3]).cpu().numpy()
                    for d in range(b): REC.append((ba[d][0], k, n, L1[d] - L0[d], *q_[:, d], nr(Kn, var["hs"][0])[d], nr(Vn, var["hs"][1])[d], nr(Kn, var["z"][0])[d], nr(Vn, var["z"][1])[d]))
        rb.close(); W.close(); F.close(); X.close(); del W, F, X, rb, st; torch.cuda.empty_cache(); print(i0, round(time.time() - t0), flush=True)
np.savez_compressed(f"{OUT}/a{a.skip_docs:03d}.npz", uid=np.array([r[0] for r in REC]), off=np.array([r[1] for r in REC]), var=np.array([r[2] for r in REC]), val=np.array([r[3:] for r in REC], float), cols=np.array("dnll dscore dmass dout K_err_hs V_err_hs K_err_z V_err_z".split())); print("ALLDONE", round(time.time() - t0))
