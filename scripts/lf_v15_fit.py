"""closed-form coefficients of lf_v15 folds. Documents: Full's own generations on the cal role (never an evaluation item, no gold answer read) + optional natural text (lf_v14 cal role).
Every token: the sequential path is run on the ARM'S OWN history (target), then the arm. Ridge on second moments:
  P  window w: phi = [features] -> target state of each new input - deepest known state             H  lane w.k: phi = [z - x (, y - x)] -> target output - y
--it n repeats collect -> fit with the coefficients just fitted (inputs the arm really sees). python scripts/lf_v15_fit.py --model huginn --arm w3 --key w3a --it 2 --feats b,s,e,pmL --H d --rank 512"""
import argparse, copy, glob, json, os, random, time
import torch
from lf_v15_gen import arms
from lf_v7_roll import ROOT, RAW, setup, get_docs
from loopfold import lf_v14_docs, lf_v15_fold as FD, lf_v15_tasks as T
from loopfold.data import stable_int
from loopfold.lf_v15_engine import Eng15
from loopfold.lf_v15_fold import Arm15, Dec15
ap = argparse.ArgumentParser()
for k, d in (("model", None), ("arm", None), ("key", None), ("feats", "b,s,e,pmL"), ("H", ""), ("extra", ""), ("lam", "1e-3")): ap.add_argument("--" + k, default=d)
for k, d in (("it", 2), ("B", 48), ("docs", 192), ("nat", 96), ("P", 256), ("N", 256), ("rank", 512), ("rankH", 512)): ap.add_argument("--" + k, type=int, default=d)
ap.add_argument("--cp", type=float, default=0); ap.add_argument("--nr", type=int, default=0); a = ap.parse_args(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; C = arms(a.model); t0 = time.time()
if a.extra: C.update(json.load(open(a.extra)))
c0 = C[a.arm]; seqs = []
for f in sorted(glob.glob(f"{RAW}/lf_v15/gen/cal/{a.model}/*_cal/full/*.json")):
    d = json.load(open(f)); I = T.load(f.split("/")[-3][:-4])
    for r in d["rec"]:
        x = T.prompt(tok, I[r["uid"]], fam); y = r["tokens"]; k = random.Random(r["uid"]).randrange(0, max(1, len(y) - a.N)); s = x + y                                     # a window anywhere in the answer
        if len(y) > 24: seqs.append((r["uid"], s[:len(x) + k][-max(a.P, 1):] if k else x, s[len(x) + k:len(x) + k + a.N]))
random.Random(0).shuffle(seqs); seqs = seqs[:a.docs]
if a.nat: lf_v14_docs.install(); seqs += [(u, p, t[:a.N]) for u, p, t in get_docs(tok, "nat", "cal", a.nat, 0, fam, a.P, a.N, "lf_v14")[0]]
seqs.sort(key=lambda r: len(r[2])); print("documents", len(seqs), "tokens", sum(len(t) - 1 for _, _, t in seqs), flush=True); os.makedirs(f"{FD.COEF}/{a.model}", exist_ok=True); H = None


class Mom:
    def __init__(s, p, q): s.n, s.x, s.y = 0., torch.zeros(p, dtype=torch.float64, device="cuda"), torch.zeros(q, dtype=torch.float64, device="cuda"); s.G, s.C, s.yy = torch.zeros(p, p, device="cuda"), torch.zeros(p, q, device="cuda"), 0.
    def add(s, X, Y):                                           # rows wait on the GPU until a block is worth one product
        s.q = getattr(s, "q", []) + [(X, Y)]
        if sum(len(x) for x, _ in s.q) >= 1024: s.flush()
    def flush(s):
        if not getattr(s, "q", None): return
        X, Y = torch.cat([x for x, _ in s.q]), torch.cat([y for _, y in s.q]); s.q = []; s.n += len(X); s.x += X.double().sum(0); s.y += Y.double().sum(0); s.G.addmm_(X.T, X); s.C.addmm_(X.T, Y); s.yy += float(Y.double().pow(2).sum())
    def fit(s, lam, r, center=True):
        s.flush()
        mx, my = (s.x / s.n, s.y / s.n) if center else (0 * s.x, 0 * s.y); G = (s.G.double() / s.n).sub_(mx[:, None] * mx[None]); C = (s.C.double() / s.n).sub_(mx[:, None] * my[None]); tr = G.diagonal().mean(); L = torch.linalg.cholesky(G + (lam * tr + 1e-12) * torch.eye(len(G), dtype=G.dtype, device=G.device)); A = torch.cholesky_solve(C, L)
        ev = float((2 * (A * C).sum() - (A * (G @ A)).sum()) / (s.yy / s.n)); M = L.T @ A; U, S, Vh = torch.linalg.svd(M, full_matrices=False); r = min(r, len(S)); V = torch.linalg.solve_triangular(L.T, U[:, :r] * S[:r], upper=True)        # reduced rank: best in fitted output energy
        return dict(m=mx.float() if center else None, mu=my.float() if center else None, V=V.float(), U=Vh[:r].float()), ev + float((my ** 2).sum() / (s.yy / s.n))


def collect(arm, feats, hf, do_h):
    P, HM, sq = {}, {}, {}
    for i0 in range(0, len(seqs), a.B):
        bt = seqs[i0:i0 + a.B]; B = len(bt); n = max(len(t) for _, _, t in bt) - 1; E = Eng15(spec, model, B=B, T=max(len(p) for _, p, _ in bt) + n + 4, D=D, bank_map=arm.banks(D)); dc = Dec15(E, arm); tg = torch.zeros(B, n + 1, dtype=torch.long, device="cuda"); ln = torch.tensor([len(t) - 1 for _, _, t in bt], device="cuda")
        for d, (u, p, t) in enumerate(bt): tg[d, :len(t)] = torch.tensor(t); dc.begin(d, p, 10 ** 6, stable_int(u) % (2 ** 31))
        dc.act.fill_(True); dc.fin.zero_(); dc.tok.copy_(tg[:, 0]); box = {}; dc.teach = lambda q: box.update(q=q)
        for k in range(n):
            v = ln > k; dc.force = tg[:, k + 1]; dc.log = []; mem = dc.mem.clone(); dc.step(); q = box["q"]; mem = dc.mem if arm.pipe else mem
            for w, j0, W, nk, known, xs, ys, z in dc.log:
                av = j0 + nk - 1
                if nk < W:
                    phi = torch.cat([known[av] if f == "b" else known[int(f[1:])] if f[0] == "s" else mem[int(f[2:])] if f[:2] == "pm" else dc.e.float() for f in feats(w, j0, av, W, arm)], -1)[v]; Y = (q[arm.n - 1] - known[0] if arm.pipe else torch.cat([q[j0 + i] - known[av] for i in range(nk, W)], -1))[v]
                    if w not in P: P[w] = Mom(phi.shape[1], Y.shape[1])
                    P[w].add(phi, Y)
                if do_h:
                    for i in range(1, W):
                        x = torch.cat([z[i] - xs[i]] + ([ys[i] - xs[i]] if "u" in hf else []), -1)[v]; Y = (q[j0 + i + 1] - ys[i])[v]; kk = f"{w}.{i}"
                        if kk not in HM: HM[kk] = Mom(x.shape[1], Y.shape[1])
                        HM[kk].add(x, Y)
            e = (torch.stack([dc.mem[i] for i in range(1, arm.n + 1)]) - torch.stack(q[1:])).norm(dim=-1) / torch.stack(q[1:]).norm(dim=-1); sq["n"] = sq.get("n", 0) + int(v.sum()); sq["e"] = sq.get("e", 0) + e[:, v].sum(1)
        E.close(); del E, dc; torch.cuda.empty_cache()
    return P, HM, (sq["e"] / sq["n"]).tolist()


def feats(w, j0, av, W, arm):
    o = []
    for f in a.feats.split(","):
        if f == "s": o += [f"s{av - 1}"] if av else []
        elif f == "pmL": o.append(f"pm{arm.n}")
        elif f == "pmN": o += [f"pm{j}" for j in range(av, min(arm.n, j0 + W) + 1)]                 # the previous token at the depths to be predicted
        elif f == "pmA": o += [f"pm{j}" for j in range(arm.n + 1)]
        elif f == "e": o += ["e"] if fam != "ouro" else []
        elif f == "s0": o += ["s0"] if av else []
        else: o.append(f)
    return list(dict.fromkeys(o))


with torch.no_grad():
    cur = dict(c0)
    for it in range(a.it + bool(a.H)):
        FD._C.clear(); P = HM = m = None; torch.cuda.empty_cache(); arm = Arm15(a.arm, cur, a.model, D); last = it == a.it; P, HM, err = collect(arm, feats, a.H, bool(a.H) and last); AV, pre = {}, 0
        for w, (j0, W, S) in enumerate(arm.wins): AV[w] = max(j0, pre); pre = j0 + W          # deepest state known before window w
        print(f"it{it} {round(time.time() - t0)}s relative state error along the path", [round(x, 3) for x in err], flush=True)
        if not last:
            o = {}
            for w, m in P.items():
                j0, W, S = arm.wins[w]; r, ev = m.fit(float(a.lam), a.rank); av = AV[w]; r["feats"] = feats(w, j0, av, W, arm); r["cp"], r["nr"] = a.cp or None, a.nr; o[str(w)] = r; print("  P window", w, r["feats"], "explained", round(ev, 3), flush=True)
            torch.save({"P": o, "meta": dict(vars(a), n=len(seqs))}, f"{FD.COEF}/{a.model}/P_{a.key}.pt"); cur["P"] = f"P_{a.key}"
        else:
            o = {}
            for kk, m in HM.items(): r, ev = m.fit(float(a.lam), a.rankH, center=False); r["feats"] = ["d"] + (["u"] if "u" in a.H else []); o[kk] = {x: y for x, y in r.items() if y is not None}; print("  H lane", kk, "explained", round(ev, 3), flush=True)
            torch.save({"H": o, "meta": dict(vars(a), n=len(seqs))}, f"{FD.COEF}/{a.model}/H_{a.key}.pt")
print("ALLDONE", round(time.time() - t0))
