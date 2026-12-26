"""lf_v12 traces (lf_v11_collect.py on the lf_v12 executor, lf_v12 split): states of a REAL rollout (own history of --arm, BF16) plus offline labels under the same history.
h*   sequential run from the same start state and history;  F3z  (Ouro) F_3 at the adopted input;  prev tokens' committed states pm1..pmD (Ouro), final (Huginn).
Ouro: every token. Huginn: every --every-th token, all windows. Output: one .pt per batch, half precision, never committed.
Labels are read by the offline fits and diagnostics only; the online arms load coefficient files."""
import argparse, json, os, time
import torch
from lf_v7_roll import setup, get_docs, load_prior, copy_prefix, Engine, stable_int, RAW
from loopfold import lf_v12_docs
from loopfold.lf_v12_rig import ALLOW, Arm12, Eng10, Rig12, arm_id12
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=ALLOW)
for k in ("panel", "role", "tag", "arm"): ap.add_argument("--" + k, required=True)
for k, d in (("n_docs", 64), ("skip_docs", 0), ("P", 256), ("N", 256), ("every", 1), ("bd", 16)): ap.add_argument("--" + k, type=int, default=d)
ap.add_argument("--dtype", default="bf16"); a = ap.parse_args(); lf_v12_docs.install(); spec, model, tok = setup(a.model, a.dtype); D, fam = spec.d_ref, spec.family; O = fam == "ouro"
arm = Arm12("x=" + a.arm, D, a.model); arm.need_mem = True; ret = load_prior(a.model, fam)[0] if arm.cs.prior else None; impl = "triton" if a.dtype == "bf16" else "fused"
docs, sha = get_docs(tok, a.panel, a.role, a.n_docs, a.skip_docs, fam, a.P, a.N, "lf_v12"); docs.sort(key=lambda r: len(r[2])); OUT = f"{RAW}/lf_v12/prof/{a.model}/{a.tag}"; os.makedirs(OUT, exist_ok=True); t0 = time.time()
n_layers = len(model.model.layers if O else model.transformer.core_block); LY = [n_layers // 4, n_layers // 2, 3 * n_layers // 4]
json.dump(dict(vars(a), arm_id=arm_id12(arm, impl, a.dtype), coef=arm.csha, split=sha, layers=LY, segs=arm.segs, win={str(k): v for k, v in arm.win.items()}, revision=spec.revision), open(f"{OUT}/config_{a.panel}_{a.role}_{a.skip_docs:03d}.json", "w"), indent=1)


class Tap:
    on = False

    def __call__(s, c):
        if not s.on: return
        r, si = s.r, c["si"]
        if si == 0:
            q = r._keep(); s.hs = r.teacher(c["h0"], c["e"], c["pos"], c["kmax"]).clone(); r._put(q); s.o = {"x0": c["h0"], **{f"r{l}": r.E.rec.r[l][:, 0] if r.E.rec is not None else r.lrec[0][0].r[l][:c["h0"].shape[0], 0] for l in LY}}
            if not O: s.o["e"] = c["e"][:, 0]; s.o["pmD"] = r.mem[D].clone()
            else: s.o.update({f"pm{i}": r.mem[i].clone() for i in range(1, D + 1)})
        if O and si == 1:
            s.o.update(h1=c["X"][0], p2=c["X"][1], p3=c["X"][2], h2=c["Y"][0], y3=c["Y"][1], y4=c["Y"][2], z3=c["Z"][2], z4=c["Z"][3], hs3=s.hs[3], hs4=s.hs[4], F3z=r.F_diag(3, c["Z"][2], c["e"], c["pos"], c["kmax"]))
        if not O:
            s.o[f"Y{si}"] = c["Y"]
            if si: s.o[f"X{si}"], s.o[f"Z{si}"] = c["X"][:c["W"]], c["Z"]
            if si == len(r.arm.segs) - 1: s.o["hs"] = s.hs


with torch.no_grad():
    for bi, i0 in enumerate(range(0, len(docs), a.bd)):
        fn = f"{OUT}/{a.panel}_{a.role}_{a.skip_docs:03d}_{bi:02d}.pt"
        if os.path.exists(fn): continue
        ba = docs[i0:i0 + a.bd]; B = len(ba); n = max(len(t) for _, _, t in ba) - 1; T_ = max(len(p) for _, p, _ in ba) + n + 3; N = Engine(spec, model, B=B, T=T_, D=D); st = []
        for z in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost): z.zero_()
        for d, (u, p, t) in enumerate(ba): N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); st.append(N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][:, 0].float())
        E = Eng10(spec, model, B=B, T=T_, D=D, bank_map=list(range(D)), impl=impl); pl = torch.tensor([len(p) for _, p, _ in ba], device="cuda"); copy_prefix(E, N, slice(0, B), int(pl.max()))
        if not O: E.s0.copy_(N.s0)
        del N; r = Rig12(E, arm, ret, mem=torch.stack(st, 1)); tp = r.tap = Tap(); tp.r = r; rows, ix = {}, []
        for k in range(n):
            pos = pl + k; km = int(pos.max()) + 1; ids = torch.tensor([t[min(k, len(t) - 1)] for _, _, t in ba], device="cuda"); ok = torch.tensor([k + 1 < len(t) for _, _, t in ba], device="cuda"); tp.on = k % a.every == (a.every // 2 if a.every > 1 else 0)
            h0, e, c = r.begin(ids, pos, km); r.run10(h0, e, pos, km); E.commit(pos=pos)
            if tp.on:
                w = ok.nonzero()[:, 0]; ix += [(i0 + int(q), k) for q in w]
                for f, x in tp.o.items(): rows.setdefault(f, []).append((x[w] if x.dim() == 2 else x[:, w].transpose(0, 1)).half().cpu())
        out = {f: torch.cat(v) for f, v in rows.items()}; assert all(torch.isfinite(v).all() for v in out.values()); out["ix"] = torch.tensor(ix); out["uid"] = [u for u, _, _ in docs]
        torch.save(out, fn + ".tmp"); os.replace(fn + ".tmp", fn); r.tap = None; r.close(); E.close(); del E, r, tp, out, rows; torch.cuda.empty_cache(); print(bi, B, n, round(time.time() - t0), flush=True)
print("ALLDONE", round(time.time() - t0))
