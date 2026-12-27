"""lf_v14 Huginn fits from traces of a real rollout: one additive map per lane of every window (executor key nx), same features and rank, objective exchanged.
l2: E = h* - z (ridge) | kl, nll: steepest descent of the exact end-of-schedule loss, M = -E[g phi'](E[phi phi'] + lam)^-1 | *n: output metric (E[g g'] + damping)^-1 per lane | sc=<lane|all>: one step length for all lanes
--spec 'name=obj:feats:rank:lam[:nw]' ;-separated. The first-order change  E<g, Delta>  is reported on cal documents (disjoint). python scripts/lf_v14_fit.py --model huginn --spec 'a=kl:d+u+e1:64:.1' [--wins 1,2]"""
import argparse, glob, json, os, time
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch
from loopfold.lf_v14_step import lane_step
RAW = os.environ["LF_RAW"]; ap = argparse.ArgumentParser(); ap.add_argument("--model", default="huginn"); ap.add_argument("--tag", default="N"); ap.add_argument("--spec", required=True); ap.add_argument("--wins", default=""); ap.add_argument("--n", type=int, default=512); ap.add_argument("--merge", action="store_true"); ap.add_argument("--ls", type=float, default=0); ap.add_argument("--last", type=int, default=0); ap.add_argument("--panels", default="nat,sol"); a = ap.parse_args(); PR = f"{RAW}/{'lf_v14' if os.path.isdir(f'{RAW}/lf_v14/prof/{a.model}/{a.tag}') else 'lf_v13'}/prof/{a.model}/{a.tag}"; CO = f"{RAW}/lf_v14/coef/{a.model}"; os.makedirs(CO + "/part", exist_ok=True); t0 = time.time()
cfg = json.load(open(sorted(glob.glob(f"{PR}/config_*.json"))[0])); segs, win = cfg["segs"], {int(k): v for k, v in cfg["win"].items()}; WI = [s for s, q in enumerate(segs) if q[1] > 1]; SP = []
for t in a.spec.split(";"): n, _, b = t.partition("="); q = b.split(":"); SP.append(dict(name=n, obj=q[0], fe=q[1].split("+"), r=int(q[2]), lam=float(q[3]), nw=float(q[4]) if len(q) > 4 else 0.))
if a.merge:
    for s in SP:
        P = [torch.load(f"{CO}/part/{s['name']}_{si}.pt", map_location="cpu") for si in WI]; L = {k: v for p in P for k, v in p["N"].items()}; st = {k: v for p in P for k, v in p["st"].items()}
        if a.ls and s["obj"] != "l2":      # every lane: minimum of the quadratic model  q E[g.D] + q^2/2 E[(g_nll.D)^2]  on documents outside the fit, relative size capped at --ls; the global gain is chosen by real runs
            for k in L: q, st[k]["pred"] = lane_step(st[k]["fk"], st[k]["qd"], st[k]["rel"], a.ls); L[k]["U"], L[k]["mu"], st[k]["fo"], st[k]["rel"], st[k]["q"] = L[k]["U"] * q, L[k]["mu"] * q, [x * q for x in st[k]["fo"]], st[k]["rel"] * q, q
            print("   lane: size, predicted change of the fitted loss", {k: (round(v["rel"], 4), round(v["pred"], 5)) for k, v in st.items() if v["q"] > 0})
        elif s["obj"] != "l2":      # one step length for all lanes; unit = mean |Delta| / |z| of 2% over the lanes
            if s["nw"]:      # output metric: sizes of lanes without any gradient are meaningless, so every lane with one gets the same relative size
                for k in L: q = .02 / st[k]["rel"] if 0 < st[k]["rel"] < 100 else 0.; L[k]["U"], L[k]["mu"], st[k]["fo"], st[k]["rel"] = L[k]["U"] * q, L[k]["mu"] * q, [x * q for x in st[k]["fo"]], st[k]["rel"] * q
            c = .02 / (sum(v["rel"] for v in st.values()) / len(st))
            for k in L: L[k]["U"], L[k]["mu"], st[k]["fo"], st[k]["rel"] = L[k]["U"] * c, L[k]["mu"] * c, [x * c for x in st[k]["fo"]], st[k]["rel"] * c
        torch.save({"N": L, "meta": dict(spec={k: v for k, v in s.items()}, tag=a.tag, n=a.n, st=st)}, f"{CO}/{s['name']}.pt"); print(s["name"], len(L), "lanes; first order dNLL on cal, all lanes", [round(sum(v["fo"][p] for v in st.values()), 4) for p in range(len(P[0]["st"][list(P[0]["st"])[0]]["fo"]))], "mean |D|/|z|", round(sum(v["rel"] for v in st.values()) / len(st), 4), "l2 explained", round(sum(v["ex"] for v in st.values()) / len(st), 3))
        for w in WI: print("  win", w, [round(sum(st[f"{w}.{j}"]["fo"]), 4) for j in range(1, segs[w][1]) if f"{w}.{j}" in st])
    raise SystemExit


def load(role, si, n):
    q, P = {}, []; av = win[si][0] - segs[si][0]; A = segs[si][0]
    for pi, p in enumerate(a.panels.split(",")):
        for f in sorted(glob.glob(f"{PR}/{p}_{role}_*.pt")):
            if int(f.split("_")[-2]) >= n: continue
            d = torch.load(f, map_location="cpu", mmap=True); P += [pi] * len(d["ix"])
            for k in ("X", "Y", "Z", "A", "gn", "gk"): q.setdefault(k, []).append(d[f"{k}{si}"].cuda())
            for k in ("gn", "gk"): q.setdefault(k + "_n", []).append(d[f"{k}{si}_n"].cuda())
            q.setdefault("on", []).append((d["sc"][:, 0] > d["sc"][:, 1]).float().cuda()); q.setdefault("hs", []).append(d["hs"][:, A + 1:A + 1 + segs[si][1]].cuda()); q.setdefault("x0", []).append(d["x0"].cuda()); q.setdefault("e", []).append(d["e"].cuda()); q.setdefault("pmD", []).append(d["pmD"].cuda())
    q = {k: torch.cat(v) for k, v in q.items()}; q["P"] = torch.tensor(P).cuda(); q["N"] = len(P); c = torch.bincount(q["P"], minlength=2).clamp_min(1).float(); q["w"] = 1 / c[q["P"]] / (c > 1).sum(); q["av"] = av; q["si"] = si; return q


def feat(o, f, j, s):
    g = lambda k, i: o[k][s, i].float(); av = o["av"]  # noqa
    if f == "d": return g("Z", j - 1) - g("X", j)
    if f == "dr": return g("Y", j - 1) - g("X", j)
    if f == "e1": return g("Y", 0) - g("X", 1)
    if f == "en": return g("Y", av) - g("X", av + 1)
    if f == "u": return g("Y", j) - g("X", j)
    if f == "x": return g("X", j)
    if f == "y": return g("Y", j)
    if f == "h": return g("Z", j) - g("Y", j)
    if f == "a": return g("A", j)
    if f == "b": return g("X", av)
    if f == "v": return g("X", av) - (g("X", av - 1) if av else o["x0"][s].float())
    if f in ("x0", "e", "pmD"): return o[f][s].float()
    raise ValueError(f)


ch = lambda N, b=4096: [slice(i, min(N, i + b)) for i in range(0, N, b)]  # noqa
with torch.no_grad():
    for si in (map(int, a.wins.split(",")) if a.wins else WI):
        F, C = load("fit", si, a.n), load("cal", si, 128); H = F["X"].shape[-1]; print("win", si, "tokens", F["N"], C["N"], f"{time.time() - t0:.0f}s", flush=True); out = {s["name"]: ({}, {}) for s in SP}
        T = {"l2": lambda o, j, s: o["hs"][s, j].float() - o["Z"][s, j].float(), "nll": lambda o, j, s: -o["gn"][s, j].float() * o["gn_n"][s, j, None], "kl": lambda o, j, s: -o["gk"][s, j].float() * o["gk_n"][s, j, None], "ex": lambda o, j, s: -o["gn"][s, j].float() * (o["gn_n"][s, j] * o["on"][s])[:, None]}
        for s_ in SP:
            if s_["obj"][:2] == "ex" and s_["obj"] != "ex": T[s_["obj"]] = lambda o, j, s, l_=float(s_["obj"][2:]): T["ex"](o, j, s) + l_ * T["kl"](o, j, s)
        for j in range(max(1, segs[si][1] - a.last) if a.last else 1, segs[si][1]):
            FI = None
            for fe in sorted({tuple(s["fe"]) for s in SP}):
                S_ = [s for s in SP if tuple(s["fe"]) == fe]; n = len(fe) * H; ph = lambda o, s: torch.cat([feat(o, f, j, s) for f in fe], -1); m = sum((F["w"][s, None] * ph(F, s)).double().sum(0) for s in ch(F["N"])).float(); XX = torch.zeros(n, n, dtype=torch.float64, device="cuda"); ob = sorted({s["obj"] for s in S_}); XT = {k: torch.zeros(n, H, dtype=torch.float64, device="cuda") for k in ob}; mu = {k: torch.zeros(H, dtype=torch.float64, device="cuda") for k in ob}  # noqa
                for s in ch(F["N"], 8192):
                    x = ph(F, s) - m; w = F["w"][s, None]; xw = x * w.sqrt(); XX += (xw.T @ xw).double()
                    for k in ob: t = T[k](F, j, s); XT[k] += ((x * w).T @ t).double(); mu[k] += (w * t).double().sum(0)
                sc = torch.stack([XX.diagonal()[i * H:(i + 1) * H].mean() for i in range(len(fe))]).clamp_min(1e-30).rsqrt().repeat_interleave(H); A0 = XX * sc[:, None] * sc[None]
                for lam in sorted({s["lam"] for s in S_}):
                    A1 = A0.clone(); A1.diagonal().add_(lam); L = torch.linalg.cholesky(A1); del A1
                    for k in ob:
                        Q = [s for s in S_ if s["obj"] == k and s["lam"] == lam]
                        if not Q: continue
                        M = sc[:, None] * torch.cholesky_solve(sc[:, None] * XT[k], L)
                        for s in Q:
                            M1, u1 = M, mu[k]
                            if s["nw"]:
                                if FI is None: FI = torch.zeros(H, H, dtype=torch.float64, device="cuda"); [FI.add_((q.T @ q).double()) for q in (T["nll"](F, j, c) * F["w"][c, None].sqrt() for c in ch(F["N"], 8192))]
                                Fi = torch.linalg.inv(FI + (s["nw"] * FI.diagonal().mean()).clamp_min(1e-20) * torch.eye(H, device="cuda", dtype=torch.float64)); M1, u1 = M @ Fi, mu[k] @ Fi
                            E_ = torch.linalg.eigh(M1.T @ XX @ M1)[1][:, -s["r"]:].flip(1); w_ = dict(feats=list(fe), m=m.view(-1, H), V=(M1 @ E_).float(), U=E_.float(), mu=u1.float()); D = lambda o, c: (ph(o, c) - m) @ w_["V"] @ w_["U"].T + w_["mu"]  # noqa
                            fo, rel, res, tot, fk, qd = torch.zeros(2, device="cuda"), 0., 0., 0., 0., 0.
                            for c in ch(C["N"]):
                                q = D(C, c); fo.index_add_(0, C["P"][c], -(q * T["nll"](C, j, c)).sum(-1) * C["w"][c] * 2); rel += float((q.norm(dim=-1) / C["Z"][c, j].float().norm(dim=-1) * C["w"][c]).sum()); fk -= float(((q * (T["kl"] if s["obj"] == "l2" else T[s["obj"]])(C, j, c)).sum(-1) * C["w"][c]).sum()); qd += float(((q * T["nll"](C, j, c)).sum(-1).pow(2) * C["w"][c]).sum()); e = T["l2"](C, j, c); res += float(((e - q).pow(2).sum(-1) * C["w"][c]).sum()); tot += float((e.pow(2).sum(-1) * C["w"][c]).sum())
                            out[s["name"]][0][f"{si}.{j}"] = {k2: (v.cpu() if torch.is_tensor(v) else v) for k2, v in w_.items()}; out[s["name"]][1][f"{si}.{j}"] = dict(fo=fo.tolist(), rel=rel, ex=1 - res / tot, fk=fk, qd=qd)
                    del L
                del XX, XT, A0
        for n, (L, st) in out.items(): torch.save({"N": L, "st": st}, f"{CO}/part/{n}_{si}.pt"); print(si, n, {k: (round(sum(v["fo"]), 5), round(v["rel"], 4), round(v["ex"], 3)) for k, v in st.items()}, flush=True)
        del F, C; torch.cuda.empty_cache()
print("ALLDONE", round(time.time() - t0))
