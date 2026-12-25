"""lf_v11 S3-S5: calibrated lane correctors on the traces of a real rollout of one P. For every lane j >= 1 of every window, in execution order.
target   E = h*_{i+1} - y_{i+1}  (base y)   |  h*_{i+1} - x_{i+1}  (base p, 'intermediate')   |  T = F_i(z) - y (Ouro lane 2 only, valid for the z of the trace)
features e1 = y[0]-x[1], dr = y[j-1]-x[j], d = z[j]-x[j], u = y[j]-x[j], en, and any observable state of P (v, b, r<l>, pm<i>)
The chained input d of a later lane is built from the ACTUAL output of the fitted earlier lane on documents that lane has not seen (2-fold cross-fit); the saved earlier lane uses all fit documents.
python scripts/lf_v11_fitH.py --model M --tag T --spec 'e1>d'  (lane 1 features > features of the later lanes, '-' = no correction, 'p:' prefix = base p) [--save key --rank r --lam l1,l2]"""
import argparse, glob, json, os
import torch
from lf_v11_fit import RAW, gram, load, reduce_rank, ridge, score
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--specs", required=True); ap.add_argument("--save", default=""); ap.add_argument("--rank", type=int, default=2048); ap.add_argument("--n", type=int, default=512); ap.add_argument("--wins", default=""); ap.add_argument("--out", default=""); ap.add_argument("--lam", default="1e-3,1e-2,1e-1,1"); ap.add_argument("--target", default="E"); a = ap.parse_args()
O = a.model[0] == "o"; LAM = [float(x) for x in a.lam.split(",")]; cfg = json.load(open(sorted(glob.glob(f"{RAW}/prof/{a.model}/{a.tag}/config_*fit*.json"))[0])); segs = cfg["segs"]; win = {int(k): v for k, v in cfg["win"].items()}; w1 = min(win); LY = [f"r{l}" for l in cfg["layers"]]; DIFF = {"e1", "dr", "d", "u", "en", "u1", "v", "v2"}
rep = {}; coefH = {}


class W:
    def __init__(s, d, si):
        s.d, s.si = d, si; s.a, s.w, s.S = segs[si]
        if O: s.X = [d["h1"], d["p2"], d["p3"]]; s.Y = [d["h2"], d["y3"], d["y4"]]; s.hs = [d["h2"], d["hs3"], d["hs4"]]
        else: s.X = [d[f"X{si}"][:, j] for j in range(s.w)]; s.Y = [d[f"Y{si}"][:, j] for j in range(s.w)]; s.hs = [d["hs"][:, s.a + 1 + j] for j in range(s.w)]
        s.Z = {1: s.Y[0]}; s.av = win[si][0] if si in win else None

    def st(s, i):
        if O: return {0: s.d["x0"], 1: s.d["h1"]}[i]
        if s.si == w1: return s.d["Y0"][:, 0] if i == 1 else s.d["x0"]
        return s.d[f"Z{s.si - 1}"][:, i - segs[s.si - 1][0]]

    def f(s, k, j, sl):
        g = lambda t: t[sl].float()  # noqa
        if k == "e1": return g(s.Y[0]) - g(s.X[1])
        if k == "dr": return g(s.Y[j - 1]) - g(s.X[j])
        if k == "d": return g(s.Z[j]) - g(s.X[j])
        if k == "u": return g(s.Y[j]) - g(s.X[j])
        if k == "u1": return g(s.Y[1]) - g(s.X[1])
        if k == "en": return g(s.Y[s.av - s.a]) - g(s.X[s.av + 1 - s.a])
        if k == "v": return g(s.st(s.av)) - g(s.st(s.av - 1))
        if k == "b": return g(s.st(s.av))
        return g(s.d["pmD" if k == "pm32" else k])

    def base(s, j, p): return s.X[j + 1] if p else s.Y[j]


def keys(si): return ["x0", "h1", "p2", "p3", "h2", "y3", "y4", "hs3", "hs4", "F3z", "z3", "pm1", "pm2", "pm3", "pm4"] + LY if O else ["x0", "Y0", "hs", "e", "pmD", f"X{si}", f"Y{si}"] + LY + ([f"Z{si - 1}"] if si != w1 else [])


for si in ([int(x) for x in a.wins.split(",")] if a.wins else range(1, len(segs))):
    F, w, P, U = load(a.model, a.tag, "fit", keys(si), nfit=a.n); C, wc, Pc, _ = load(a.model, a.tag, "cal", keys(si)); H = F["x0"].shape[-1]; fold = [(U % 2 == 0), (U % 2 == 1)]
    for spec in a.specs.split(";"):
        first, _, later = spec.partition(">"); A, B = W(F, si), W(C, si); print(f"\n== {a.model} window {si} spec {spec} tokens {len(P)}", flush=True)
        for j in range(1, A.w):
            q = first if j == 1 else later
            if si not in win and j == 1 and "b" in q.split(":")[-1].split(","): q = "e1"
            pb = q.startswith("p:"); fs = q[2:] if pb else q
            tg = lambda t, s, jj=j: t.hs[jj][s].float() - t.base(jj, pb)[s].float()  # noqa
            if a.target == "T" and j == 2 and O: tg = lambda t, s: t.d["F3z"][s].float() - t.Y[2][s].float()  # noqa
            al = slice(None); Tc = tg(B, al); no = score(torch.zeros_like(Tc) if not pb else B.Y[j].float() - B.X[j + 1].float(), Tc, Pc)
            if fs == "-" or (pb and j == A.w - 1): A.Z[j + 1], B.Z[j + 1] = A.Y[j], B.Y[j]; continue
            fs = fs.split(","); cen = any(k not in DIFF for k in fs); fx = lambda t, s: torch.cat([t.f(k, j, s) for k in fs], -1)  # noqa
            def solve(idx, lams):
                fa = lambda s: fx(A, idx[s]); ta = lambda s: tg(A, idx[s]); XX, XT, TT, (mx, mt) = gram(fa, ta, len(idx), w[idx], centre=cen); return XX, ridge(XX, XT, H, lams), mx, mt  # noqa
            idx = torch.arange(len(P), device="cuda"); XX, Bs, mx, mt = solve(idx, LAM); xc = fx(B, al); mx_, mt_ = (mx, mt) if cen else (0., 0.); er = [float((wc[:, None] * ((xc - mx_) @ b + mt_ - Tc) ** 2).sum()) for b in Bs]; n = er.index(min(er)); b = Bs[n]
            V, Uf = reduce_rank(b, XX, min(a.rank, H)); pr = (xc - mx_) @ V @ Uf.T + mt_; sc = score(pr, Tc, Pc); print(f"lane {j} {q:18s} lam {LAM[n]:g}  none {no}  fit {sc}", flush=True); rep[f"{si}.{j}|{spec}"] = dict(none=no, fit=sc, lam=LAM[n])
            B.Z[j + 1] = (B.base(j, pb).float() + pr).half(); zz = torch.empty_like(A.Y[j])
            if j + 1 < A.w:
                for k in (0, 1):
                    _, bb, m2, t2 = solve(fold[1 - k].nonzero()[:, 0], [LAM[n]]); ho = fold[k].nonzero()[:, 0]
                    for i in range(0, len(ho), 16384): s = ho[i:i + 16384]; zz[s] = (A.base(j, pb)[s].float() + (fx(A, s) - (m2 if cen else 0.)) @ bb[0] + (t2 if cen else 0.)).half()
                A.Z[j + 1] = zz
            if a.save: coefH[f"{si}.{j}"] = dict(feats=fs, U=Uf.cpu(), V=V.cpu(), **(dict(m=mx.view(len(fs), H).cpu(), mu=mt.cpu()) if cen else {}), **(dict(base="p") if pb else {}))
            del XX, Bs, b, xc, pr; torch.cuda.empty_cache()
        if a.save: assert ";" not in a.specs
    del F, C, A, B; torch.cuda.empty_cache()
os.makedirs("analysis/lf_v11/fit", exist_ok=True); json.dump(rep, open(f"analysis/lf_v11/fit/H_{a.model}_{a.tag}{a.out}.json", "w"))
if a.save: f = f"{RAW}/coef/{a.model}/{a.save}.pt"; torch.save({"H": coefH, "meta": dict(vars(a), profile_arm=cfg["arm"], profile_id=cfg["arm_id"], split=cfg["split"])}, f + ".tmp"); os.replace(f + ".tmp", f); print("saved", f)
