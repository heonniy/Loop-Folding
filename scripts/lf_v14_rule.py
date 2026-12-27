"""S4 Ouro: when to use H and when to use K.  Labels (offline): hb = exact current-token change of H, kb = first-order change of the LATER loss by the K/V map (lf_v14_gram.py --kmap).  Two linear rules on 21 scalars that are known when the call returns.
rule fires when b'[1, s~] < tau; tau = quantile of the predicted value on fit documents for a given share of tokens.  python scripts/lf_v14_rule.py --model M --tag L --shares .25,.5,.75 --save R -> coef R<pct>.pt, analysis/lf_v14/rule_<model>.json
report on cal documents: share of the total gain kept by the rule against the best fixed share (= the share itself), position only, shuffled scalars, and the oracle order."""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch
from loopfold.lf_v14_rig import COEF14
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", default="L"); ap.add_argument("--shares", default=".25,.5,.75"); ap.add_argument("--save", default="R"); ap.add_argument("--lam", type=float, default=.03); a = ap.parse_args(); R = f"{os.environ['LF_RAW']}/lf_v14/gram/{a.model}/{a.tag}"; PN = ("nat", "sol")
ld = lambda r: [(p, torch.load(f, map_location="cpu", weights_only=False)["lab"]) for p in PN for f in sorted(glob.glob(f"{R}/{p}_{r}_*.pt"))]  # noqa
F, C = ld("act"), ld("cal")      # act: documents the K/V map was not fitted on
cat = lambda S, k: torch.cat([d[k] for _, d in S]).double(); pan = lambda S: torch.cat([torch.full((len(d["k"]),), float(p == "sol")) for p, d in S]); rep = {}  # noqa
sF, sC, pF, pC = cat(F, "s"), cat(C, "s"), pan(F), pan(C); w = torch.where(pF == 1, .5 / (pF == 1).double().mean(), .5 / (pF == 0).double().mean()); sm, ss = sF.mean(0), sF.std(0).clamp_min(1e-6); one = lambda s: torch.cat([torch.ones_like(s[:, :1]), ((s - sm) / ss).clamp(-3, 3)], -1)  # noqa
val = lambda S, q: cat(S, "hb") if q == "H" else cat(S, "kb")[..., 0].sum((1, 2))  # noqa   (later NLL, both depths, K and V)
B = {}
for q in "HK":
    y, yc = val(F, q), val(C, q); y = y.clamp(*torch.quantile(y[::max(1, len(y) // 200000)], torch.tensor([.002, .998], dtype=y.dtype))); X = one(sF); fit = lambda X, y: torch.linalg.solve((X * w[:, None]).T @ X / len(X) + a.lam * torch.eye(X.shape[1], dtype=X.dtype), (X * w[:, None]).T @ y / len(X)); b = fit(X, y); B[q] = (b, X @ b); Xc = one(sC)  # noqa
    pos = lambda S: (lambda k: torch.stack([torch.ones_like(k), k / 256, (k / 256) ** 2, (-k / 32).exp()], -1))(cat(S, "k")); bp = fit(pos(F), y); g = torch.Generator().manual_seed(0); rows = {"mean": {p: round(float(yc[pC == i].mean()), 5) for i, p in enumerate(PN)}, "corr": {p: round(float(torch.corrcoef(torch.stack([Xc[pC == i] @ b, yc[pC == i]]))[0, 1]), 4) for i, p in enumerate(PN)}}
    for sh in map(float, a.shares.split(",")):
        for n, v in {"observed": Xc @ b, "position": pos(C) @ bp, "shuffled": (Xc @ b)[torch.randperm(len(Xc), generator=g)], "oracle": yc}.items():
            o = {}
            for i, p in enumerate(PN): m = pC == i; k = max(1, int(sh * int(m.sum()))); o[p] = round(float(yc[m][v[m].argsort()[:k]].sum() / yc[m].sum()), 3)
            rows[f"{sh} {n}"] = o
    rep[q] = rows; print(a.model, q, json.dumps(rows, indent=0).replace("\n", " "))
os.makedirs("analysis/lf_v14", exist_ok=True); json.dump(rep, open(f"analysis/lf_v14/rule_{a.model}.json", "w"), indent=1)
for sh in map(float, a.shares.split(",")):
    q = {k: dict(b=b.float(), sm=sm.float(), ss=ss.float(), tau=float(torch.quantile(v[::max(1, len(v) // 200000)], sh)), frac=sh) for k, (b, v) in B.items()}
    for n, r in (("HK", q), ("H", {"H": q["H"]}), ("K", {"K": q["K"]})): torch.save({"R": r}, f"{COEF14}/{a.model}/{a.save}{n}{round(100 * sh)}.pt")
print("ALLDONE")
