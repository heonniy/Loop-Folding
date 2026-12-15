"""csr-v1 exact-prefix window evaluator: CSR1 correction pairs (common + architecture-aware features), CSR2 within-window
round x stride (K x S) error surface, CSR3 recovery of ACTUAL committed errors and matched-norm controls.

Every document is prefilled once natively (exact prefix KV); at sampled target positions t every lane is an independent
candidate call F_i(x) against the exact prefix (engine 'cand' mode, no cache writes). This is the exact-prefix
mechanistic diagnostic (KV history = native), NOT own-cache PPL (scripts/policy_v1_replay.py, scripts/csr_v1_kv.py).

Per position t and grid cell (anchor source, a, W) and method m (corrop_v3/v4 grammar; csr FeatOp profiles):
  * window from the anchor with COLD constant initialization X_j = x_a, kx rounds of the frozen method;
    per round k: raw lane output error E(Y_j) vs native h_{a+j+1}, post-update error E(X_j) vs h_{a+j};
  * pairs: d_j = X^(k)_j - X^(k-1)_j (applied input correction), T_j = F(X^(k)_j) - F(X^(k-1)_j) taken from the NEXT
    round's actual lane evaluation (no extra call); feature Gram statistics for every candidate feature (csr_v1);
  * for every k and every S in the stride menu: commit x_{a+S} = X^(k)_S and complete the remaining depth with the
    actual SERIAL backbone (N) from the approximate state (fixed native history), recording E at every intervening
    depth (actual-commit recovery curve) and final KL / NLL / top-1 vs the native full-depth readout; optionally also
    with a fixed cold Jacobi driver (P);
  * recovery controls (CSR3) at selected (k, S) of --rec_methods: actual commit error e and matched-norm directions
    (-e, random isotropic, +-native step) continued serially; fixed-norm injections at --inj_depths.
Anchors: 'nat' = exact native state; 'drv' = inherited from a cold Jacobi driver (W_d, K_d) from depth 0.
Offline labels only (native states, T, logits); nothing here is a deployable online feature.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import stable_int  # noqa: E402
from loopfold.c1f import UidStore, config_hash  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402
from loopfold import corrop_v4 as V4  # noqa: E402
from loopfold import policy_v1_docs as PD  # noqa: E402
from loopfold import csr_v1 as CS  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--docset", required=True, choices=["nat", "gsm"])
ap.add_argument("--panel", required=True, choices=["nat", "sol"])
ap.add_argument("--role", required=True)
ap.add_argument("--split", default="csr", choices=["csr", "pv1"])
ap.add_argument("--n_docs", type=int, required=True)
ap.add_argument("--skip_docs", type=int, default=0)
ap.add_argument("--npos", type=int, default=4)
ap.add_argument("--P", type=int, default=256)
ap.add_argument("--N", type=int, default=256)
ap.add_argument("--grid", required=True, help="'a:W,...' anchor depth : window")
ap.add_argument("--src", default="nat", help="anchor sources: nat,drv")
ap.add_argument("--drv", default="8:3", help="cold Jacobi driver W_d:K_d (inherited anchors / P continuation)")
ap.add_argument("--methods", default="jac")
ap.add_argument("--profile", default="")
ap.add_argument("--kx", type=int, default=4)
ap.add_argument("--smenu", default="all")
ap.add_argument("--pairs", default="jac", help="methods whose trajectories yield (d,T) pairs ('all' | list | '')")
ap.add_argument("--pcont", type=int, default=0, help="also complete commits with the cold Jacobi driver")
ap.add_argument("--rec_methods", default="jac")
ap.add_argument("--rec_k", default="1,2")
ap.add_argument("--inj_depths", default="")
ap.add_argument("--inj_eps", default="0.01,0.03,0.1")
ap.add_argument("--validate", type=int, default=0, help="skip-Jacobian autograd probes on the first position")
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--pos_seed", default="csr1")
ap.add_argument("--exp", default="w")
ap.add_argument("--tag", default="x")
ap.add_argument("--shard", default="0/1")
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
SF = f"{ROOT}/configs/csr_v1/splits/docs.json" if args.split == "csr" else f"{ROOT}/configs/policy_v1_splits/docs.json"
SPLIT = json.load(open(SF))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
PROFILE, PROF_SHA = None, None
if args.profile:
    PROFILE = {"ops": {}}
    shas = []
    for pf in args.profile.split(","):
        P_ = torch.load(pf, map_location="cpu")
        for k_, v_ in P_.get("ops", {}).items():
            PROFILE["ops"].setdefault(k_, v_)
        shas.append(hashlib.sha256(open(pf, "rb").read()).hexdigest()[:16])
    PROF_SHA = ",".join(shas)
METHODS = [m for m in args.methods.split(",") if m]
for m in METHODS:
    V4.make_method(m, PROFILE)
PAIRM = set(METHODS) if args.pairs == "all" else {m for m in args.pairs.split(",") if m}
RECM = {m for m in args.rec_methods.split(",") if m}
REC_K = [int(v) for v in args.rec_k.split(",") if v]
GRID = []
for part in args.grid.split(","):
    a_, w_ = part.split(":")
    a_, w_ = int(a_), int(w_)
    if 0 <= a_ < D:
        GRID.append((a_, max(1, min(w_, D - a_))))
GRID = sorted(set(GRID))
SRCS = [s for s in args.src.split(",") if s]
WD, KD = map(int, args.drv.split(":"))
INJ_D = [int(v) for v in args.inj_depths.split(",") if v]
INJ_E = [float(v) for v in args.inj_eps.split(",") if v]


def fac(n):
    return V4.make_method(n, PROFILE)


docs = SPLIT["roles"][args.docset][args.role][args.skip_docs:args.n_docs]
k_sh, n_sh = map(int, args.shard.split("/"))
mine = [u for u in docs if stable_int(u) % n_sh == k_sh]
cfg = {k: v for k, v in vars(args).items() if k != "shard"}
cfg.update({"protocol": "csr-v1-window", "revision": spec.revision, "profile_sha": PROF_SHA, "runner_version": 1,
            "split_sha": SPLIT["roles_sha256"][:16], "grid": GRID})
CH = config_hash(cfg)
store = UidStore(f"{RAW}/csr_v1/{args.docset}_{args.panel}_{args.role}/{args.model}/{args.exp}_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u)]
print(json.dumps({"model": args.model, "grid": GRID, "methods": METHODS, "todo": len(todo), "store": store.root}),
      flush=True)
json.dump(cfg, open(f"{store.root}/config_{CH}.json", "w"), indent=1, sort_keys=True)
if not todo:
    print("ALLDONE (nothing to do)")
    sys.exit(0)
from loopfold.engine import Engine, load_native  # noqa: E402

dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
model, tok = load_native(spec, depth=D, dtype=dt)
for p_ in model.parameters():
    p_.requires_grad_(False)
if FAM == "ouro":
    V.set_norm(model.model.norm.weight.float())
elif FAM == "huginn":
    V.set_norm(model.transformer.core_block[-1].norm_4.weight.float())
else:
    V.set_norm(None)
V4.set_adapter(model, FAM)

prep, maxlen = [], 0
for u in todo:
    p_ids, t_ids, info = PD.doc_ids(tok, u, args.panel, FAM, P=args.P, N=args.N)
    if len(t_ids) < 8:
        store.write(u, [], expected_rows=0, extra={"skipped": "short target", "G": len(t_ids)})
        continue
    seed = stable_int(f"pv1seed|{u}") % (2 ** 31)
    P0 = len(p_ids)
    cand = list(range(P0, P0 + len(t_ids) - 1))
    rng = random.Random(stable_int(f"{args.pos_seed}|{u}"))
    pos = sorted(rng.sample(cand, min(args.npos, len(cand))))
    prep.append((u, p_ids + t_ids, P0, pos, seed, info))
    maxlen = max(maxlen, P0 + len(t_ids) + 1)
T_eng = maxlen + 4
if getattr(model, "freqs_cis", None) is not None:
    T_eng = min(T_eng, model.freqs_cis.shape[1])
eng = Engine(spec, model, B=1, T=T_eng, D=D)
CS.install(eng)
NAMES = CS.feat_names(FAM)


def smenu(W):
    if args.smenu == "all":
        return list(range(1, W + 1))
    out = set()
    for s in args.smenu.split(","):
        v = {"q": W // 4, "h": W // 2, "3q": (3 * W) // 4, "W": W}.get(s)
        v = int(s) if v is None else v
        if 1 <= v <= W:
            out.add(v)
    return sorted(out)


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


t_all = time.time()
for n_done, (u, ids, P0, pos, seed, dinfo) in enumerate(prep):
    t0 = time.time()
    if FAM == "huginn":
        eng.set_s0(0, seed)
    rows, PAIRS = [], []
    with torch.no_grad():
        out = eng.prefill(0, torch.tensor(ids, dtype=torch.long), depth=D)
        del out
    for t in pos:
        with torch.no_grad():
            ctx, posids, pe = eng._cand_ctx(0, t, 1)
            h, e = eng.pre(torch.tensor([[ids[t]]], device=eng.dev), posids, ctx, pe)
            h0 = (eng.s0[0, t] if FAM == "huginn" else h[0, 0]).float()
        e_t = None if e is None else e[0, 0]
        calls = [0]

        def F(i, X):
            calls[0] += X.shape[0]
            return eng.cand_core(0, t, i, X.to(dt), e_t).float()

        with torch.no_grad():
            hs = [h0]
            for i_ in range(D):
                hs.append(F(i_, hs[-1][None])[0])
            HS = torch.stack(hs)
            HN = HS.norm(dim=-1).clamp_min(1e-30)
            nxt = ids[t + 1]

            def readout(Hs):
                return torch.log_softmax(eng.head(eng.cand_readout(0, t, Hs.to(dt))).float(), -1)
            ref_lp = readout(hs[-1][None])[0]
            base = {"uid": u, "model": args.model, "pos": t, "k_tgt": t + 1 - P0}
            rows.append({**base, "type": "native", "nll_nat": float(-ref_lp[nxt]),
                         "ent_nat": float(-(ref_lp.exp() * ref_lp).sum()), "hnorm": [round(float(v), 4) for v in HN],
                         "step": [round(float((HS[j + 1] - HS[j]).norm() / HN[j]), 5) for j in range(D)]})

            def score(Hs):
                lp = readout(Hs)
                kl = (ref_lp.exp()[None] * (ref_lp[None] - lp)).sum(-1)
                return [{"kl": float(kl[q]), "nll": float(-lp[q, nxt]), "agree": int(lp[q].argmax() == ref_lp.argmax()),
                         "hid_err": float((Hs[q] - hs[-1]).norm() / HN[D])} for q in range(Hs.shape[0])]

            def serial(states, b):
                """actual serial completion of states [R,H] committed at depth b -> (final [R,H], E [R, D-b+1])."""
                x = states
                E = [(x - HS[b][None]).norm(dim=-1) / HN[b]]
                for i_ in range(b, D):
                    x = F(i_, x)
                    E.append((x - HS[i_ + 1][None]).norm(dim=-1) / HN[i_ + 1])
                return x, torch.stack(E, 1)

            def driver(states, b):
                """cold Jacobi driver (W_d, K_d), full commits, from depth b -> final [R,H]"""
                x = states
                while b < D:
                    W = min(WD, D - b)
                    X = x[None].repeat(W + 1, 1, 1)
                    for _ in range(KD):
                        Y = torch.stack([F(b + j, X[j]) for j in range(W)])
                        X = X.clone()
                        X[1:] = Y
                    x = X[W]
                    b += W
                return x

        anchors = {}
        if "nat" in SRCS:
            for (a, W) in GRID:
                anchors[("nat", a)] = hs[a]
        if "drv" in SRCS:
            with torch.no_grad():
                x, b = h0, 0
                while b < D:
                    W = min(WD, D - b)
                    X = x[None].repeat(W + 1, 1)
                    for _ in range(KD):
                        Y = torch.stack([F(b + j, X[j][None])[0] for j in range(W)])
                        X = X.clone()
                        X[1:] = Y
                    for jj in range(1, W + 1):
                        if any(a == b + jj for (a, _) in GRID) and b + jj < D:
                            anchors[("drv", b + jj)] = X[jj].clone()
                    x, b = X[W], b + W
        if args.validate and t == pos[0] and n_done == 0:
            vd = sorted({0, D // 2, D - 1})
            for i_ in vd:
                for r_ in CS.validate_skip(eng, F, i_, hs[i_], nprobe=args.validate):
                    rows.append({**base, "type": "validate", **r_})
        for (src, a), anc in sorted(anchors.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            for (a2, W) in GRID:
                if a2 != a:
                    continue
                for mname in METHODS:
                    with torch.no_grad():
                        meth = fac(mname)
                        X = anc[None].repeat(W + 1, 1)
                        meth.start(X, {"a": a, "W": W})
                        meth.errors = []
                        states, raw, post, errs = [X.clone()], [], [], 0
                        pending, Yprev, steps_prev = {}, None, None
                        collect = mname in PAIRM
                        c0 = calls[0]
                        for k in range(1, args.kx + 1):
                            Y = []
                            snaps = {}
                            for j in range(W):
                                Y.append(F(a + j, X[j][None])[0])
                                if collect:
                                    snaps[j] = CS.snapshot(a + j)
                            Y = torch.stack(Y)
                            for j, (Fm, meta) in pending.items():
                                T = Y[j] - Yprev[j]
                                G, c, tt = CS.gram(Fm, T)
                                PAIRS.append({"G": G.cpu(), "c": c.cpu(), "tt": tt, "src": src, "m": mname,
                                              **meta, "nT": float(T.norm())})
                            pending = {}
                            try:
                                Xn = meth.update(X, Y, {"a": a, "k": k, "F": F})
                                assert torch.isfinite(Xn).all()
                            except Exception:  # noqa: BLE001  recorded Jacobi fallback
                                errs += 1
                                Xn = X.clone()
                                Xn[1:] = Y
                            raw.append([round(rel(Y[j], HS[a + j + 1]), 7) for j in range(W)])
                            post.append([round(rel(Xn[j], HS[a + j]), 7) for j in range(1, W + 1)])
                            if collect:
                                R = Y - X[1:]
                                for j in range(1, W):
                                    dvec = Xn[j] - X[j]
                                    if float(dvec.norm()) == 0.0:
                                        continue
                                    obs = {"x": X[j], "y": Y[j], "r": R[j],
                                           "prev_step": None if steps_prev is None else steps_prev[j]}
                                    Fm = CS.features(dvec, obs, snaps[j], NAMES)
                                    pending[j] = (Fm, {"a": a, "W": W, "k": k, "j": j, "i": a + j,
                                                       "nd": float(dvec.norm()), "nx": float(X[j].norm()),
                                                       "e_in": rel(X[j], HS[a + j])})
                            steps_prev = Y - X[:-1]
                            Yprev = Y
                            X = Xn
                            states.append(X.clone())
                        rows.append({**base, "type": "win", "src": src, "a": a, "W": W, "m": mname, "raw": raw,
                                     "post": post, "fallback": errs, "lane_calls": calls[0] - c0,
                                     "e_anchor": rel(anc, HS[a])})
                        for S in smenu(W):
                            B_ = torch.stack([states[k][S] for k in range(1, args.kx + 1)])
                            fin, E = serial(B_, a + S)
                            sc = score(fin)
                            pc = score(driver(B_, a + S)) if args.pcont else None
                            for kk in range(args.kx):
                                r_ = {**base, "type": "commit", "src": src, "a": a, "W": W, "m": mname, "k": kk + 1,
                                      "S": S, "b": a + S, "E": [round(float(v), 7) for v in E[kk]], **sc[kk]}
                                if pc is not None:
                                    r_.update({"kl_P": pc[kk]["kl"], "nll_P": pc[kk]["nll"], "agree_P": pc[kk]["agree"]})
                                rows.append(r_)
                            if mname in RECM:
                                ctl, lab = [], []
                                g = torch.Generator(device=eng.dev).manual_seed(stable_int(f"rec|{u}|{t}|{a}|{S}") % 2 ** 31)
                                b = a + S
                                st = HS[min(b + 1, D)] - HS[b]
                                for kk in REC_K:
                                    if kk > args.kx:
                                        continue
                                    ev = states[kk][S] - HS[b]
                                    ne = float(ev.norm())
                                    if ne == 0.0:
                                        continue
                                    rnd = torch.randn(ev.shape, generator=g, device=ev.device)
                                    dirs = {"act": ev, "neg": -ev, "rand": rnd / rnd.norm() * ne}
                                    if float(st.norm()) > 0:
                                        dirs["step"] = st / st.norm() * ne
                                        dirs["nstep"] = -dirs["step"]
                                    for dn, dv in dirs.items():
                                        ctl.append(HS[b] + dv)
                                        lab.append((kk, dn))
                                if ctl:
                                    fin, E = serial(torch.stack(ctl), b)
                                    sc = score(fin)
                                    for q, (kk, dn) in enumerate(lab):
                                        rows.append({**base, "type": "ctl", "src": src, "a": a, "W": W, "m": mname,
                                                     "k": kk, "S": S, "b": b, "dir": dn,
                                                     "E": [round(float(v), 7) for v in E[q]], **sc[q]})
        if INJ_D:
            with torch.no_grad():
                g = torch.Generator(device=eng.dev).manual_seed(stable_int(f"inj|{u}|{t}") % 2 ** 31)
                for b in INJ_D:
                    if not 0 <= b < D:
                        continue
                    ctl, lab = [], []
                    nb = float(HS[b].norm())
                    st = HS[b + 1] - HS[b]
                    rnd = torch.randn(HS[b].shape, generator=g, device=eng.dev)
                    for eps in INJ_E:
                        for dn, dv in {"rand": rnd / rnd.norm(), "nrand": -rnd / rnd.norm(),
                                       "step": st / st.norm().clamp_min(1e-30),
                                       "nstep": -st / st.norm().clamp_min(1e-30)}.items():
                            ctl.append(HS[b] + eps * nb * dv)
                            lab.append((eps, dn))
                    ctl.append(HS[b].clone())
                    lab.append((0.0, "zero"))
                    fin, E = serial(torch.stack(ctl), b)
                    sc = score(fin)
                    for q, (eps, dn) in enumerate(lab):
                        rows.append({**base, "type": "inj", "b": b, "eps": eps, "dir": dn,
                                     "E": [round(float(v), 7) for v in E[q]], **sc[q]})
    m = store.write(u, rows, expected_rows=len(rows),
                    extra={"sec": round(time.time() - t0, 2), "n_pos": len(pos), "n_pairs": len(PAIRS), **dinfo,
                           "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    if PAIRS:
        keys = [k for k in PAIRS[0] if k not in ("G", "c")]
        torch.save({"names": NAMES, "G": torch.stack([p["G"] for p in PAIRS]), "c": torch.stack([p["c"] for p in PAIRS]),
                    "meta": {k: [p.get(k) for p in PAIRS] for k in keys}, "uid": u},
                   f"{store.root}/pairs_{hashlib.sha1(u.encode()).hexdigest()[:12]}.pt")
    print(f"  {n_done + 1}/{len(prep)} {u} rows={len(rows)} pairs={len(PAIRS)} {m['sec']}s", flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
