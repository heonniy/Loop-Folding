"""lf_v11 S1 / S2: calibrated predictors for Ouro and Huginn. Feature ablation, learning curve, rank; --save writes the coefficient file.
python scripts/lf_v11_fitP.py --model M --tag B [--sets 'v;v,b;..'] [--save key --feats v,b,.. --rank 256 --n 512]"""
import argparse, json, os
import torch
from lf_v11_fit import RAW, gram, load, reduce_rank, ridge, score
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", default="B"); ap.add_argument("--sets", default=""); ap.add_argument("--save", default=""); ap.add_argument("--rank", type=int, default=256); ap.add_argument("--n", type=int, default=512); ap.add_argument("--ns", default=""); ap.add_argument("--out", default=""); a = ap.parse_args(); O = a.model[0] == "o"; LAM = [1e-4, 1e-3, 1e-2, 1e-1]
import glob
cfg = json.load(open(sorted(glob.glob(f"{RAW}/prof/{a.model}/{a.tag}/config_*fit*.json"))[0])); LY = cfg["layers"]; win = {int(k): v for k, v in cfg["win"].items()}; w1 = min(win); D = 4 if O else 32
R_ = [f"r{l}" for l in LY]


def view(d, si):
    """feature name -> tensor getter for window si, plus targets h* - b for every distance"""
    av, K = win[si]
    if O: st = lambda i: {0: d["x0"], 1: d["h1"]}[i]  # noqa
    elif si == w1: st = lambda i: d["Y0"][:, 0] if i == 1 else d["x0"]  # noqa
    else: a_ = cfg["segs"][si - 1][0]; st = lambda i, a_=a_: d[f"Z{si - 1}"][:, i - a_]  # noqa
    ha = cfg["segs"][si][0]; f = {"v": lambda s: st(av)[s].float() - st(av - 1)[s].float(), "v2": lambda s: st(av - 1)[s].float() - st(av - 2)[s].float(), "b": lambda s: st(av)[s].float(), "x0": lambda s: d["x0"][s].float(), "ha": lambda s: st(ha)[s].float()}
    for k in R_ + (["pm1", "pm2", "pm3", "pm4"] if O else ["e"]): f[k] = lambda s, k=k: d[k][s].float()
    if not O: f[f"pm{D}"] = lambda s: d["pmD"][s].float()
    hs = (lambda i: {2: d["h2"], 3: d["hs3"], 4: d["hs4"]}[i]) if O else (lambda i: d["hs"][:, i])
    y = (lambda i: {2: d["h2"], 3: d["y3"]}[i]) if O else (lambda i: d[f"Y{si}"][:, i - 1 - cfg["segs"][si][0]])
    return f, (lambda s: torch.cat([hs(av + k)[s].float() - st(av)[s].float() for k in range(1, K + 1)], -1)), (lambda s: torch.cat([y(av + k)[s].float() - st(av)[s].float() for k in range(1, K + 1)], -1)), K


def keys(si):
    k = ["x0"] + R_
    if O: return k + ["h1", "h2", "hs3", "hs4", "y3", "pm1", "pm2", "pm3", "pm4"]
    return k + ["e", "pmD", "hs", "Y0", f"Y{si}"] + ([f"Z{si - 1}"] if si != w1 else [])


rep = {}; coefP = {}; SETS = [s.split(",") for s in a.sets.split(";") if s]; WINS = sorted(win) if a.save or not SETS else ([w1] if O else [w1, sorted(win)[1], sorted(win)[4]])
for si in WINS:
    F, w, P, _ = load(a.model, a.tag, "fit", keys(si), nfit=a.n); C, wc, Pc, _ = load(a.model, a.tag, "cal", keys(si)); H = F["x0"].shape[-1]; fF, tF, yF, K = view(F, si); fC, tC, yC, _ = view(C, si); al = slice(None); Tc = tC(al); N = len(P)
    print(f"\n== {a.model} window {si} depth {win[si]} fit tokens {N} cal {len(Pc)}", flush=True)
    show = lambda pr: " | ".join("k%d " % (k + 1) + " ".join("%.3f/%.3f/%.2f" % x for x in score(pr[:, k * H:(k + 1) * H], Tc[:, k * H:(k + 1) * H], Pc)) for k in range(K))  # noqa
    v = fC["v"](al); print("v x k        ", show(torch.cat([(k + 1) * v for k in range(K)], -1)), "\nex .25       ", show(torch.cat([sum(.25 ** q for q in range(1, k + 2)) * v for k in range(K)], -1)), "\nraw y (after) ", show(yC(al)), flush=True)
    for S in SETS or [["v"]]:
        for n in ([int(x) for x in a.ns.split(",")] if a.ns else [a.n]):
            if n != a.n: G, w_, _, _ = load(a.model, a.tag, "fit", keys(si), nfit=n); fg, tg, _, _ = view(G, si); N_ = len(w_)
            else: fg, tg, w_, N_ = fF, tF, w, N
            fx = lambda s: torch.cat([fg[k](s) for k in S], -1); XX, XT, TT, (mx, mt) = gram(fx, tg, N_, w_); Bs = ridge(XX, XT, H, LAM); xc = torch.cat([fC[k](al) for k in S], -1) - mx; best = None  # noqa
            for l, B in zip(LAM, Bs):
                pr = xc @ B + mt; e = float((wc[:, None] * (pr - Tc) ** 2).sum()); best = min(best, (e, l, B), key=lambda t: t[0]) if best else (e, l, B)
            _, l, B = best; pr = xc @ B + mt; print(f"{','.join(S):28s} n{n:4d} lam {l:g}", show(pr), flush=True); rep[f"{si}|{','.join(S)}|{n}"] = [score(pr[:, k * H:(k + 1) * H], Tc[:, k * H:(k + 1) * H], Pc) for k in range(K)]
            if S == ["v"] and n == a.n: print("mean only    ", show(mt[None].expand_as(Tc)), flush=True)
            for r in ((16, 64, 256) if S == SETS[-1] and n == a.n else ()):
                q = torch.cat([(lambda V, U: xc @ V @ U.T)(*reduce_rank(B[:, k * H:(k + 1) * H], XX, r)) for k in range(K)], -1) + mt; print(f"   rank {r:4d}", show(q), flush=True); rep[f"{si}|rank{r}"] = [score(q[:, k * H:(k + 1) * H], Tc[:, k * H:(k + 1) * H], Pc) for k in range(K)]
            if a.save and S == SETS[-1] and n == a.n:
                for k in range(K): V, U = reduce_rank(B[:, k * H:(k + 1) * H], XX, a.rank); coefP[f"{si}.{k + 1}"] = dict(feats=S, m=mx.view(len(S), H).cpu(), mu=mt[k * H:(k + 1) * H].cpu(), V=V.cpu(), U=U.cpu(), lam=l)
            del XX, XT, Bs, B, pr, xc; torch.cuda.empty_cache()
    del F, C, fF, tF, yF, fC, tC, yC, Tc; torch.cuda.empty_cache()
os.makedirs("analysis/lf_v11/fit", exist_ok=True); json.dump(rep, open(f"analysis/lf_v11/fit/P_{a.model}_{a.tag}{a.out}.json", "w"))
if a.save: f = f"{RAW}/coef/{a.model}/{a.save}.pt"; os.makedirs(os.path.dirname(f), exist_ok=True); torch.save({"P": coefP, "meta": dict(vars(a), profile_arm=cfg["arm"], profile_id=cfg["arm_id"], split=cfg["split"])}, f); print("saved", f)
