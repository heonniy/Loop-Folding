"""V16 coefficients, closed form (ridge) on the 192 MATH-train calibration problems only.  Every token: Full runs on the ARM'S OWN history (target), then the arm.  python scripts/lf_v16_fit.py --model M --cfg base.json --arm A --stage P,H,K --key K1
  P  per window and new depth: phi -> target state - b.  Moments of the target and of the observed history step J are taken together, so 'internal only' (beta 0) and 'internal + beta history' come from the same rows and the same ridge.
  H  per lane, in depth order (lane 2 is fitted on inputs corrected by lane 1): gain b(s) = B [1, s~] on q, then U V'(phi - m) + mu for the rest.   target = Full's next state
  K  per stale depth: phi -> stored K, V at the adopted input minus what the call wrote (before RoPE), all layers, low rank
The last 32 problems of the role are held out: ridge strength is chosen there and the explained fraction is reported there."""
import argparse, gc, glob, json, os, random, time
import torch
from lf_v7_roll import ROOT, RAW, setup
from loopfold import lf_v15_tasks as T, lf_v16_fold as F
from loopfold.data import stable_int
from loopfold.lf_v13_rig import orth
from loopfold.lf_v16_fold import Arm16, Dec16, Eng16
ap = argparse.ArgumentParser(); A = ap.add_argument
for k, d in (("model", None), ("cfg", None), ("arm", None), ("stage", "P,H,K"), ("key", "a"), ("pf", ""), ("hf", "d,u,e1"), ("kf", "d,u,x"), ("out", "")): A("--" + k, default=d)
for k, d in (("B", 32), ("N", 384), ("P", 256), ("rank", 1024), ("hrank", 1024), ("krank", 1024), ("docs", 192), ("state", 1)): A("--" + k, type=int, default=d)
a = ap.parse_args(); torch.set_grad_enabled(False); t0 = time.time(); spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; C = json.load(open(a.cfg))[a.model]; cur = json.loads(json.dumps(C[a.arm])); os.makedirs(f"{F.COEF}/{a.model}", exist_ok=True); LAM = [1e-4, 1e-3, 1e-2, 1e-1, 1., 10.]; rep = {}
S = json.load(open(f"{ROOT}/configs/lf_v15/tasks.json"))["dev"]["mathdev"]["cal"]; I = T.load("mathdev"); gen = {r["uid"]: r["tokens"] for f in glob.glob(f"{RAW}/lf_v15/gen/cal16/{a.model}/mathdev_cal/full/*.json") for r in json.load(open(f))["rec"]}; assert set(gen) == set(S) and len(S) == 192, len(gen)
seqs = []
for n, u in enumerate(S[:a.docs]):
    x, y = T.prompt(tok, I[u], fam), gen[u]
    if len(y) < 24: continue
    k = random.Random(u).randrange(0, max(1, len(y) - a.N)); s = x + y; seqs.append((u, s[:len(x) + k][-max(a.P, 1):] if k else x, s[len(x) + k:len(x) + k + a.N], n >= a.docs * 5 // 6))      # a window anywhere in the answer; True = held out
seqs.sort(key=lambda r: len(r[2])); print("problems", len(seqs), "tokens", sum(len(r[2]) - 1 for r in seqs), "held out", sum(r[3] for r in seqs), flush=True)


class Mom:
    """second moments, fit | held-out rows apart"""
    def __init__(s, p, q): s.n = [0, 0]; s.G = [torch.zeros(p + 1, p + 1, dtype=torch.float64, device="cuda") for _ in "ab"]; s.C = [torch.zeros(p + 1, q, device="cuda") for _ in "ab"]; s.yy = [torch.zeros(q, dtype=torch.float64, device="cuda") for _ in "ab"]; s.q = [[], []]; s.sh = None      # sh: a fixed shift of the inputs (first rows), so that large common means do not cost precision
    def add(s, X, Y, ho):
        if not len(X): return
        if s.sh is None: s.sh = X.mean(0)
        X = X - s.sh
        for i, m in enumerate((~ho, ho)):
            if m.any(): s.q[i].append((X[m], Y[m]))
            if sum(len(x) for x, _ in s.q[i]) >= 2048: s.flush(i)
    def flush(s, i):
        if s.q[i]: X, Y = (torch.cat(t) for t in zip(*s.q[i])); s.q[i] = []; X = torch.cat([X, torch.ones_like(X[:, :1])], 1); s.n[i] += len(X); X8 = X.double(); s.G[i] += X8.T @ X8; s.C[i].addmm_(X.T, Y); s.yy[i] += Y.double().pow(2).sum(0)
    def solve(s, H, rank, sl=None, comb=None, rel=True):
        """-> map(s) in low rank; comb(A) -> the target matrix whose held-out error picks the ridge"""
        [s.flush(i) for i in (0, 1)]; n = s.n[0]; G = s.G[0] / n; p = len(G) - 1; m = G[p, :p]; A0 = G[:p, :p] - m[:, None] * m[None]; Cc = s.C[0] / n; mu = Cc[p].double(); X = Cc[:p] - (m.float()[:, None] * mu.float()[None]); sc = torch.cat([A0.diagonal()[i:i + H].mean().clamp_min(1e-30).rsqrt().expand(min(H, p - i)) for i in range(0, p, H)]); best = None; A1 = A0 * sc[:, None] * sc[None]; dg = A1.diagonal().clone()
        for l in LAM:
            A1.diagonal().copy_(dg + l); L, bad = torch.linalg.cholesky_ex(A1)
            if int(bad): continue
            W = torch.cat([(sc[:, None] * torch.cholesky_solve(sc[:, None] * t.double(), L)).float() for t in X.split(16384, 1)], 1); b = (mu - m @ W.double() if W.shape[1] <= 16384 else torch.cat([mu[i:i + 16384] - m @ W[:, i:i + 16384].double() for i in range(0, W.shape[1], 16384)])).float(); B1 = torch.cat([W, b[None]]); g, c = (s.G[1] / s.n[1]).float(), s.C[1] / s.n[1]
            e = torch.cat([(2 * (u * v).sum(0) - (u * (g @ u)).sum(0)) for u, v in zip(B1.split(16384, 1), c.split(16384, 1))]).double(); r2 = float(e.sum() / (s.yy[1] / s.n[1]).sum())
            if best is None or r2 > best[0]: best = (r2, l, W, e)
        return best, A0, m, mu
    def r2(s, W, b): B1, g, c = torch.cat([W, b[None]]).float(), (s.G[1] / s.n[1]).float(), s.C[1] / s.n[1]; e = sum(float((2 * (u * v).sum(0) - (u * (g @ u)).sum(0)).double().sum()) for u, v in zip(B1.split(16384, 1), c.split(16384, 1))); return e / float((s.yy[1] / s.n[1]).sum())


def cut(W, A0, r):
    """best rank-r factors of W in the metric of the inputs: V [p,r], U [r,q]"""
    L = torch.linalg.cholesky(A0 + 1e-6 * A0.diagonal().mean() * torch.eye(len(A0), device="cuda", dtype=torch.float64)); Y = sum(t @ t.T for t in ((L.T @ u.double()) for u in W.split(8192, 1))); r = min(r, *W.shape); Q = torch.linalg.eigh(Y)[1][:, -r:].flip(1); return torch.linalg.solve_triangular(L.T, Q, upper=True).float(), torch.cat([(Q.T @ (L.T @ u.double())).float() for u in W.split(8192, 1)], 1)


def rows(arm, fn):
    """drive the arm over all problems; fn(dec, log entries, Full states of this token, valid rows, held-out rows)"""
    for i0 in range(0, len(seqs), a.B):
        bt = seqs[i0:i0 + a.B]; B = len(bt); n = max(len(r[2]) for r in bt) - 1; E = Eng16(spec, model, B=B, T=max(len(r[1]) for r in bt) + n + 4, D=D, bank_map=list(range(D))); dc = Dec16(E, arm); tg = torch.zeros(B, n + 1, dtype=torch.long, device="cuda"); ln = torch.tensor([len(r[2]) - 1 for r in bt], device="cuda"); ho = torch.tensor([r[3] for r in bt], device="cuda")
        for d, (u, p, t, _) in enumerate(bt): tg[d, :len(t)] = torch.tensor(t); dc.begin(d, p, 10 ** 6, stable_int(f"v15|{u}") % (2 ** 31))
        dc.act.fill_(True); dc.fin.zero_(); dc.tok.copy_(tg[:, 0]); box = {}; dc.teach = lambda q: box.update(q=q)
        for k in range(n): dc.force = tg[:, k + 1]; dc.log = []; dc.step(); fn(dc, dc.log, box["q"], ln > k, ho)
        E.close(); del E, dc; gc.collect(); torch.cuda.empty_cache()


PF = a.pf.split(",") if a.pf else {"ouro": [f"r{spec_l}" for spec_l in ()], "huginn": [], "dory": []}[fam]
def pfeats(w, av):
    L = model.config.num_hidden_layers if fam == "ouro" else 0; o = ["v", "b"] + PF; o = [x for x in o if not (x in ("v2",) and av < 2)]
    return [f"r{L * int(x[1]) // 4}" if x in ("q1", "q2", "q3") else x for x in o]


def stage_P():
    c = json.loads(json.dumps(cur)); c["P"] = dict(c.get("P", {})); old = c["P"].get("int"); c["H"], c["K"] = c.get("H") or {}, c.get("K") or {}
    if old is None or old == "": c["P"]["int"] = "copy"
    tl = sorted({int(f[1:]) for w in (0,) for f in pfeats(0, 1) if f[0] == "r"}); its = 1 if fam != "huginn" else 2
    for it in range(its):
        F._C.clear(); arm = Arm16(a.arm, c, a.model, D); arm.tapl = tl; M = {}

        def fn(dc, lg, q, v, ho):
            for r in lg:
                if not r["new"]: continue
                av, w = r["av"], r["w"]; phi = torch.cat([dc.feat(f, r["known"], av) for f in pfeats(w, av)], -1); b = r["known"][av]; Y = [q[av + k] - b for k in range(1, r["new"] + 1)]; J = r["J"]; ok = v & (dc_ok(dc) if J is not None else True)
                if J is not None: Y += list(J.unbind(1))
                Y = torch.cat(Y, -1); M.setdefault(w, Mom(phi.shape[1], Y.shape[1])).add(phi[ok], Y[ok], ho[ok])
                if J is not None:
                    k2 = f"x{w}"; H = b.shape[1]; n = r["new"]; t, j = Y[:, :n * H].view(-1, n, H), Y[:, n * H:].view(-1, n, H); z = torch.stack([(t * j).sum(-1), (j * j).sum(-1)], -1)[ok].double(); Z.setdefault(k2, 0); Z[k2] = Z[k2] + z[~ho[ok]].sum(0)
        dc_ok = lambda dc: dc.hptr > 1  # noqa  (row pushed for this token already: at least one older token)
        Z = {}; rows(arm, fn); o = {}
        for w, m in sorted(M.items()):
            H = model.config.hidden_size if fam != "huginn" else model.config.n_embd; n = m.C[0].shape[1] // H; av = next(j for j in [0]); (r2, l, W, e), A0, mx, mu = m.solve(H, a.rank); hist = f"x{w}" in Z; n = n // 2 if hist else n
            for k in range(n):
                Wt = W[:, k * H:(k + 1) * H]; V_, U_ = cut(Wt, A0, a.rank); d = dict(m=(mx + m.sh).view(-1, H).float(), V=V_, U=U_, mu=mu[k * H:(k + 1) * H].float()); s = slice(k * H, (k + 1) * H); yy = float((m.yy[1][s] / m.n[1]).sum()); msg = f"R2 internal {float(e[s].sum()) / yy:.3f}"
                if hist:      # beta by partialling phi out of both the target and the history step
                    Wj = W[:, (n + k) * H:(n + k + 1) * H]; muj = mu[(n + k) * H:(n + k + 1) * H]; mt = mu[s]; tj, jj = (float(x) / m.n[0] for x in Z[f"x{w}"][k]); X = m.C[0][:-1] / m.n[0]; Xt, Xj = X[:, s].double() - mx[:, None] * mt[None], X[:, (n + k) * H:(n + k + 1) * H].double() - mx[:, None] * muj[None]; WJ, WT = Wj.double(), Wt.double()
                    num = tj - float((muj * mt).sum()) - float((WJ * Xt).sum()) - float((WT * Xj).sum()) + float((WJ * (A0 @ WT)).sum()); den = jj - float((muj * muj).sum()) - 2 * float((WJ * Xj).sum()) + float((WJ * (A0 @ WJ)).sum()); d["beta"] = num / max(den, 1e-12); Vj, Uj = cut(Wj, A0, a.rank); d["res"] = dict(V=Vj, U=Uj, mu=muj.float()); msg += f" beta {d['beta']:.3f}"
                wins = arm.wins; o[f"{w}.{k + 1}"] = d; rep[f"P{w}.{k + 1}"] = msg; print(f"it{it} P {w}.{k + 1} lam {l:g} {msg} rows {m.n} {time.time() - t0:.0f}s", flush=True)
        for w in M:
            av = AV[w]
            for k in range(sum(1 for x in o if x.startswith(f"{w}."))): o[f"{w}.{k + 1}"]["feats"] = pfeats(w, av)
        torch.save({"P": o, "meta": dict(vars(a))}, f"{F.COEF}/{a.model}/P_{a.key}.pt"); c["P"]["int"] = f"P_{a.key}"
    cur["P"] = c["P"]


arm0 = Arm16(a.arm, {**cur, "P": {}, "H": {}, "K": {}}, a.model, D); AV, kn = {}, 0
for w, (W, S_) in enumerate(arm0.wins): j0 = arm0.starts[w]; AV[w] = max(kn, j0); kn = j0 + W


def stage_H():
    """two passes per lane position: b(s), then the map on what is left"""
    WM = max(W for W, _ in arm0.wins); o = {}; hf = a.hf.split(","); rep["H"] = {}
    for k in range(1, WM):
        for part in (("b", "m") if a.state else ("m",)):
            torch.save({"H": o, "meta": dict(vars(a))}, f"{F.COEF}/{a.model}/H_{a.key}.pt"); F._C.clear(); c = {**cur, "H": dict(cur.get("H") or {}, key=f"H_{a.key}", gain=1.), "K": {}}; arm = Arm16(a.arm, c, a.model, D); arm.need_acc = True; M = {}

            def fn(dc, lg, q, v, ho):
                for r in lg:
                    if r["W"] <= k: continue
                    kk = f"{r['w']}.{k}"; xs, ys, zp = r["xs"], r["ys"], r["z"][k]; d = zp - xs[k]; t = q[r["j0"] + k + 1] - ys[k]; dc.acc = r["acc"]
                    if a.state: s = dc.lscal(xs, ys, d, k, r["known"], r["j0"]); u = orth(d, ys[k] - xs[k])
                    if part == "b":
                        g = M.setdefault(kk, dict(n=0, s=0, s2=0, R=[])); g["R"].append((s[v & ~ho], (u * t).sum(-1)[v & ~ho], (u * u).sum(-1)[v & ~ho]))
                    else:
                        base = 0.
                        if a.state: e = o[kk]; st = ((s - e["sm"]) / e["ss"]).clamp(-3, 3); base = (e["b"][0] + st @ e["b"][1:])[:, None] * u
                        phi = torch.cat([dc.hfeat(f, xs, ys, d, k, r["known"], r["av"]) for f in hf], -1); M.setdefault(kk, Mom(phi.shape[1], t.shape[1])).add(phi[v], (t - base)[v], ho[v])
            rows(arm, fn)
            for kk, g in M.items():
                if part == "b":
                    s, ut, uu = (torch.cat(x).double() for x in zip(*g["R"])); sm, ss = s.mean(0), s.std(0).clamp_min(1e-6); X = torch.cat([torch.ones_like(s[:, :1]), ((s - sm) / ss).clamp(-3, 3)], 1); A_ = (X * uu[:, None]).T @ X; b = torch.linalg.solve(A_ + 1e-2 * A_.diagonal().mean() * torch.eye(len(A_), device="cuda", dtype=torch.float64), X.T @ ut); o[kk] = dict(sm=sm.float(), ss=ss.float(), b=b.float())
                    if kk[:2] in ("1.", "5."): print(f"H {kk} mean gain {float((X @ b).mean()):.3f} {time.time() - t0:.0f}s", flush=True)
                else:
                    H = g.C[0].shape[1]; (r2, l, W, e), A0, mx, mu = g.solve(H, a.hrank); V_, U_ = cut(W, A0, a.hrank); o.setdefault(kk, {}).update(feats=hf, m=(mx + g.sh).view(-1, H).float(), V=V_, U=U_, mu=mu.float()); rep["H"][kk] = r3 = round(g.r2((V_ @ U_), (mu - mx @ (V_ @ U_).double()).float()), 4); print(f"H {kk} lam {l:g} held-out R2 of the remaining error: full {r2:.3f} rank {a.hrank} {r3:.3f} {time.time() - t0:.0f}s", flush=True)
            torch.cuda.empty_cache()
    torch.save({"H": o, "meta": dict(vars(a))}, f"{F.COEF}/{a.model}/H_{a.key}.pt"); cur["H"] = dict(cur.get("H") or {}, key=f"H_{a.key}"); F._C.clear()


def stage_K():
    """one pass per stale depth (the target of one depth has 2 L nkv hd columns)"""
    kf = a.kf.split(","); o = {}; rep["K"] = {}
    for k in range(1, max(S for _, S in arm0.wins)):
        F._C.clear(); arm = Arm16(a.arm, {**cur, "K": {}}, a.model, D); arm.need_acc = True; M = {}

        def fn(dc, lg, q, v, ho):
            E = dc.E; pos = dc.pos - 1; p32 = pos.to(torch.int32)
            for r in lg:
                if r["S"] <= k or r["W"] < 2: continue
                dep = r["j0"] + k; get = lambda: (dc.rot(E.Kb[:, dep][:, dc.ar, :, pos].float().transpose(0, 1), pos, inv=True), E.Vb[:, dep][:, dc.ar, :, pos].float().transpose(0, 1)); k0, v0 = get(); sv = (E.Kb[:, dep][:, dc.ar, :, pos].clone(), E.Vb[:, dep][:, dc.ar, :, pos].clone()); E.lanes_call((dep,), r["z"][k].to(E.dtype), p32, dc.e); k1, v1 = get(); E.Kb[:, dep][:, dc.ar, :, pos], E.Vb[:, dep][:, dc.ar, :, pos] = sv      # offline target only
                t = torch.stack([k1 - k0, v1 - v0], 1).permute(2, 1, 0, 3, 4).flatten(1); dc.acc = r["acc"]; phi = torch.cat([dc.hfeat(f, r["xs"], r["ys"], r["z"][k] - r["xs"][k], k, r["known"], r["av"]) for f in kf], -1); M.setdefault(str(dep), Mom(phi.shape[1], t.shape[1])).add(phi[v], t[v], ho[v])
        rows(arm, fn)
        for dep in list(M):
            g = M.pop(dep); H = model.config.hidden_size if fam != "huginn" else model.config.n_embd; (r2, l, W, e), A0, mx, mu = g.solve(H, a.krank); L_, q2 = e.shape[0], g.yy[1] / g.n[1]; hk = L_ // 2; V_, U_ = cut(W, A0, max(a.krank, 2048)); r_ = {}
            nl = hk // KVD; E_ = lambda t: t.view(-1, 2, nl, KVD)  # noqa
            for rk in (256, 512, 1024, 2048):
                Wk = V_[:, :rk] @ U_[:rk]; r_[rk] = round(g.r2(Wk, (mu.float() - mx.float() @ Wk)), 4); del Wk
            U = E_(U_); b = E_(mu.float()[None])[0]; o[dep] = dict(feats=kf, m=(mx + g.sh).view(-1, H).float(), V=V_, UK=U[:, 0].transpose(0, 1).contiguous(), UV=U[:, 1].transpose(0, 1).contiguous(), bK=b[0], bV=b[1]); rep["K"][dep] = dict(full=round(r2, 4), K=round(float(e[:hk].sum() / q2[:hk].sum()), 4), V=round(float(e[hk:].sum() / q2[hk:].sum()), 4), rank=r_); print("K depth", dep, f"lam {l:g} held-out R2", rep["K"][dep], f"{time.time() - t0:.0f}s", flush=True); del g, W, V_, U_, U; torch.cuda.empty_cache()
    torch.save({"K": o, "meta": dict(vars(a))}, f"{F.COEF}/{a.model}/K_{a.key}.pt")


E0 = Eng16(spec, model, B=1, T=64, D=D, bank_map=list(range(D))); KVD = E0.nkv * E0.hd; E0.close(); del E0
for s in a.stage.split(","): globals()[f"stage_{s}"]()
json.dump(dict(rep=rep, cfg=cur, args=vars(a)), open(f"{RAW}/lf_v16/log/fit_{a.model}_{a.key}.json", "w"), indent=1); print("ALLDONE", round(time.time() - t0), f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.0f}G")
