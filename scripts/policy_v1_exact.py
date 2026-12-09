"""policy-v1 exact-prefix evaluator (P1 screen, P2 W/K/S grid, P3 reachable-action branching & injection, P4 dev
policy sweeps). Each document (prompt + reference/native target) is prefilled ONCE natively at full depth (exact prefix
KV = teacher forcing); at sampled positions t of the target span every item runs on candidate calls against the exact
prefix [0,t) (no cache writes): next-token NLL of the ACTUAL target ids[t+1], KL / top-1 vs the native full-depth
readout, hidden error, rounds, lane evaluations. This is the exact-prefix diagnostic, NOT own-cache PPL (see
scripts/policy_v1_replay.py). The native full-depth NLL of every target token is recorded once per document from the
exact prefill logits (absolute native PPL; first target scored from the prompt prefill, flagged).

modes
  items  : --items 'name=body;...' (corrop_v4 grammar) x --methods and --policies 'name=spec[|f][|t<L>];...'
           (policy_v1.make_policy spec; |f protected first loop, |t<L> protected sequential tail) x --methods.
  probe  : P2/P3 branching. --drivers 'name=spec[|f];...' x --methods: the driver policy runs window by window on its
           own inherited (approximate) anchors; at every window the frozen method is iterated up to --kx rounds
           (rounds beyond the driver's choice = 'continue' branches) and for every k and S in the stride menu the
           committed boundary state is completed by (i) native sequential remaining depth ('nat', batched over k) and
           (ii) the driver itself from the new anchor, cold ('drv'); the driver then proceeds with ITS OWN action.
           Exact-anchor single windows: --exact_windows 'a:W,...' (anchor = exact native state, nat continuation).
           Rows carry only observable round features (r, d per lane) + offline labels (boundary/final error, KL, NLL).
  inject : P3 recovery. At boundary depths --inj_depths the exact native state is perturbed with matched relative
           norms --inj_eps along random / native-step / next-step / radial directions (both signs) and completed
           natively ('nat') and by --inj_cont static schedule from the boundary; final error / KL / NLL damage.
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
from loopfold import policy_v1 as P  # noqa: E402
from loopfold import policy_v1_docs as PD  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--docset", required=True, choices=["nat", "gsm", "m500"])
ap.add_argument("--panel", required=True, choices=["nat", "sol", "gen"])
ap.add_argument("--role", required=True)
ap.add_argument("--n_docs", type=int, required=True)
ap.add_argument("--skip_docs", type=int, default=0)
ap.add_argument("--npos", type=int, default=8)
ap.add_argument("--P", type=int, default=256, help="nat panel prefix tokens")
ap.add_argument("--N", type=int, default=256, help="target span cap")
ap.add_argument("--mode", default="items", choices=["items", "probe", "inject"])
ap.add_argument("--items", default="")
ap.add_argument("--policies", default="")
ap.add_argument("--methods", default="jac")
ap.add_argument("--profile", default="")
ap.add_argument("--coef", default="", help="json {policy_name: {coef:{..}, gain:[..]}} for risk policies")
ap.add_argument("--dep", default="", help="json {policy_name: [g_i]} depth multipliers for tol policies")
ap.add_argument("--drivers", default="")
ap.add_argument("--kx", type=int, default=6)
ap.add_argument("--smenu", default="1,q,h,3q,W", help="stride menu: ints and q=W/4,h=W/2,3q=3W/4,W")
ap.add_argument("--drv_cont", type=int, default=1)
ap.add_argument("--exact_windows", default="")
ap.add_argument("--inj_depths", default="")
ap.add_argument("--inj_eps", default="0.003,0.03,0.3")
ap.add_argument("--inj_cont", default="")
ap.add_argument("--ref_tag", default="pv1ref")
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--pos_seed", default="pv1")
ap.add_argument("--exp", default="p1")
ap.add_argument("--tag", default="x")
ap.add_argument("--shard", default="0/1")
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
SF = f"{ROOT}/configs/policy_v1_splits/docs.json"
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
    V4.make_method(m, PROFILE)  # resolve every name from the factory up front (missing profile -> error, not skip)
COEF = json.load(open(args.coef)) if args.coef else {}
DEP = json.load(open(args.dep)) if args.dep else {}


def fac(n):
    return V4.make_method(n, PROFILE)


def parse_pol(part):
    nm, sp = part.split("=", 1)
    first, tail = False, 0
    bits = sp.split("|")
    for b in bits[1:]:
        if b == "f":
            first = True
        elif b.startswith("t"):
            tail = int(b[1:])
    return nm, bits[0], first, tail


def build_policy(nm, sp):
    c = COEF.get(nm, {})
    return P.make_policy(sp, dep=DEP.get(nm), coef=c.get("coef"), gain=c.get("gain"))


ITEMS = []  # (name, kind, payload, method)
for part in args.items.split(";"):
    if part.strip():
        nm, body = part.split("=", 1)
        b = V4.parse_body(body, D)
        if b.kind == "sched":
            for m in METHODS:
                ITEMS.append((f"{nm}|{m}", "body", b, m))
        else:
            ITEMS.append((f"{nm}|{b.kind}", "body", b, "jac"))
for part in args.policies.split(";"):
    if part.strip():
        nm, sp, first, tail = parse_pol(part)
        build_policy(nm, sp)
        for m in METHODS:
            ITEMS.append((f"{nm}|{m}", "pol", (nm, sp, first, tail), m))
DRIVERS = [parse_pol(p_) for p_ in args.drivers.split(";") if p_.strip()]

docs = SPLIT["roles"][args.docset][args.role][args.skip_docs:args.n_docs]
k_sh, n_sh = map(int, args.shard.split("/"))
mine = [u for u in docs if stable_int(u) % n_sh == k_sh]
cfg = {k: v for k, v in vars(args).items() if k != "shard"}
cfg.update({"protocol": "policy-v1-exact", "revision": spec.revision, "profile_sha": PROF_SHA, "runner_version": 1,
            "split_sha": SPLIT["roles_sha256"][:16],
            "coef_sha": hashlib.sha256(open(args.coef, "rb").read()).hexdigest()[:16] if args.coef else None,
            "dep_sha": hashlib.sha256(open(args.dep, "rb").read()).hexdigest()[:16] if args.dep else None})
CH = config_hash(cfg)
store = UidStore(f"{RAW}/policy_v1/{args.docset}_{args.panel}_{args.role}/{args.model}/{args.exp}_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u)]
print(json.dumps({"model": args.model, "mode": args.mode, "items": [i[0] for i in ITEMS], "drivers": DRIVERS,
                  "todo": len(todo), "store": store.root}), flush=True)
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
    ref = None
    if args.panel == "gen":
        ref = PD.load_ref(RAW, args.ref_tag, args.model, D, u)
        if ref is None:
            print("  noref", u)
            store.write(u, [], expected_rows=0, extra={"skipped": "no native reference"})
            continue
    p_ids, t_ids, info = PD.doc_ids(tok, u, args.panel, FAM, P=args.P, N=args.N, ref=ref)
    if len(t_ids) < 8:
        print("  short", u, len(t_ids))
        store.write(u, [], expected_rows=0, extra={"skipped": "short target", "G": len(t_ids)})
        continue
    seed = ref["seed"] if (ref is not None and "seed" in ref) else stable_int(f"pv1seed|{u}") % (2 ** 31)
    P0 = len(p_ids)
    cand = list(range(P0, P0 + len(t_ids) - 1))  # fed token ids[t] (t >= P0), predicts target ids[t+1]
    rng = random.Random(stable_int(f"{args.pos_seed}|{u}"))
    pos = sorted(rng.sample(cand, min(args.npos, len(cand))))
    prep.append((u, p_ids + t_ids, P0, pos, seed, info))
    maxlen = max(maxlen, P0 + len(t_ids) + 1)
T_eng = maxlen + 4
if getattr(model, "freqs_cis", None) is not None:
    T_eng = min(T_eng, model.freqs_cis.shape[1])
eng = Engine(spec, model, B=1, T=T_eng, D=D)


def smenu(W):
    out = set()
    for s in args.smenu.split(","):
        v = {"q": W // 4, "h": W // 2, "3q": (3 * W) // 4, "W": W}.get(s)
        v = int(s) if v is None else v
        if 1 <= v <= W:
            out.add(v)
    return sorted(out)


def lg(x):
    return round(math.log10(max(float(x), 1e-12)), 3)


t_all = time.time()
for n_done, (u, ids, P0, pos, seed, dinfo) in enumerate(prep):
    t0 = time.time()
    if FAM == "huginn":
        eng.set_s0(0, seed)
    rows = []
    with torch.no_grad():
        out = eng.prefill(0, torch.tensor(ids, dtype=torch.long), depth=D, return_all_logits=True)
        lp_all = torch.log_softmax(out["logits_all"].float(), -1)
        tgt = torch.tensor(ids[P0:], device=lp_all.device)
        nat_nll = (-lp_all[P0 - 1:len(ids) - 1].gather(-1, tgt[:, None])[:, 0]).tolist()
        rows.append({"type": "native_all", "uid": u, "model": args.model, "P0": P0, "n_tgt": len(nat_nll),
                     "nll_first": nat_nll[0], "nll": nat_nll[1:], **dinfo})
        del out, lp_all
        for t in pos:
            ctx, posids, pe = eng._cand_ctx(0, t, 1)
            h, e = eng.pre(torch.tensor([[ids[t]]], device=eng.dev), posids, ctx, pe)
            h0 = (eng.s0[0, t] if FAM == "huginn" else h[0, 0]).float()
            e_t = None if e is None else e[0, 0]
            calls = [0]

            def F(i, X):
                calls[0] += X.shape[0]
                return eng.cand_core(0, t, i, X.to(dt), e_t).float()
            hs = [h0]
            for i_ in range(D):
                hs.append(F(i_, hs[-1][None])[0])
            xn = hs[-1]
            nxt = ids[t + 1]

            def readout(Hs):  # [R,H] -> (logprobs [R,V])
                return torch.log_softmax(eng.head(eng.cand_readout(0, t, Hs.to(dt))).float(), -1)
            ref_lp = readout(xn[None])[0]
            nll_nat = float(-ref_lp[nxt])
            base = {"uid": u, "model": args.model, "pos": t, "k_tgt": t + 1 - P0, "nll_nat": nll_nat,
                    "ent_nat": float(-(ref_lp.exp() * ref_lp).sum())}

            def score(Hs):
                lp = readout(Hs)
                kl = (ref_lp.exp()[None] * (ref_lp[None] - lp)).sum(-1)
                return [{"kl": float(kl[q]), "nll": float(-lp[q, nxt]), "agree": int(lp[q].argmax() == ref_lp.argmax()),
                         "hid_err": float((Hs[q] - xn).norm() / xn.norm())} for q in range(Hs.shape[0])]

            def nat_from(states, b):  # sequential native completion of states [R,H] committed at depth b
                x = states
                for i_ in range(b, D):
                    x = F(i_, x)
                return x

            if args.mode == "items":
                for (it, kind, pay, m) in ITEMS:
                    calls[0] = 0
                    if kind == "body":
                        res = V4.run_body(pay, F, h0, D, method=m, factory=fac)
                        tr = None
                    else:
                        nm, sp, first, tail = pay
                        res = P.run_policy_body(F, h0, D, build_policy(nm, sp), m, fac, first=first, tail=tail)
                        tr = res["trace"]
                    sc = score(res["readout"][None])[0]
                    row = {**base, "type": "item", "item": it, "rounds": res["rounds"], "evals": res["evals"],
                           "f_calls": calls[0], **sc}
                    if tr is not None:
                        row["K"] = [w["K"] for w in tr]
                        row["S"] = [w["S"] for w in tr]
                        row["forced"] = sum(int(w["forced"]) for w in tr)
                        row["err"] = len(res.get("errors", []))
                    rows.append(row)
            elif args.mode == "probe":
                for (dn, dsp, first, _t) in DRIVERS:
                    for m in METHODS:
                        drv = build_policy(dn, dsp)
                        lo = 1 if first else 0
                        anchor = F(0, h0[None])[0] if first else h0
                        sunk_r = 1 if first else 0
                        drv.reset(lo, D)
                        a, tail, widx = lo, {}, 0
                        while a < D:
                            W = max(1, min(drv.window(a, D - a), D - a))
                            meth = fac(m)
                            X = anchor[None].repeat(W + 1, 1)
                            if drv.warm:
                                for jj in range(1, W + 1):
                                    if a + jj in tail:
                                        X[jj] = tail[a + jj]
                            X[0] = anchor
                            meth.start(X, {"a": a, "W": W})
                            meth.errors = []
                            kcap = max(1, drv.kmax(a, W))
                            states, feats, hist, dec = [X.clone()], [], [], None
                            kx = max(min(args.kx, W), 1)
                            k = 0
                            while k < kx or dec is None:
                                Y = torch.stack([F(a + j, X[j][None])[0] for j in range(W)])
                                k += 1
                                try:
                                    Xn = meth.update(X, Y, {"a": a, "k": k, "F": F})
                                    assert torch.isfinite(Xn).all()
                                except Exception:  # noqa: BLE001
                                    Xn = X.clone()
                                    Xn[1:] = Y
                                f = P.round_features(X, Y, Xn, a, W, k, D, hist)
                                feats.append(f)
                                hist.append({"k": k, "vmax_r": f["vmax_r"], "vmax_d": f["vmax_d"], "vmax_rd": f["vmax_rd"]})
                                X = Xn
                                states.append(X.clone())
                                if dec is None:
                                    S_ = drv.decide(f)
                                    if not S_ and k >= kcap:
                                        S_ = drv.fallback(f)
                                    if S_:
                                        dec = (k, max(1, min(int(S_), W)))
                            Ks = list(range(1, len(states)))
                            for S in smenu(W):
                                B_ = torch.stack([states[k_][S] for k_ in Ks])
                                fin = nat_from(B_, a + S)
                                scn = score(fin)
                                dcb = None
                                if args.drv_cont and a + S < D and isinstance(drv, P.Static):  # lock-step batch
                                    c = build_policy(dn, dsp)
                                    c.warm = False
                                    fb_, rb_ = P.run_static_batch(F, B_, a + S, D, c, m, fac)
                                    dcb = (score(fb_), rb_)
                                for qi, k_ in enumerate(Ks):
                                    f = feats[k_ - 1]
                                    row = {**base, "type": "probe", "driver": dn, "method": m, "widx": widx, "a": a,
                                           "W": W, "k": k_, "S": S, "drv_k": dec[0], "drv_S": dec[1],
                                           "sunk_rounds": sunk_r, "lr": [lg(v) for v in f["r"]],
                                           "ld": [lg(v) for v in f["d"]],
                                           "bnd_err": float((states[k_][S] - hs[a + S]).norm() / hs[a + S].norm()),
                                           "anc_err": float((anchor - hs[a]).norm() / hs[a].norm().clamp_min(1e-30)),
                                           "nat": scn[qi]}
                                    if dcb is not None:
                                        row["drv"] = dict(dcb[0][qi])
                                        row["drv"]["rounds"] = dcb[1]
                                    elif args.drv_cont and a + S < D:
                                        c = build_policy(dn, dsp)
                                        c.warm = False
                                        rr = P.run_policy(F, states[k_][S], a + S, D, D, c, m, fac, trace=False)
                                        row["drv"] = score(rr["final"][None])[0]
                                        row["drv"]["rounds"] = rr["rounds"]
                                    rows.append(row)
                            kd, Sd = dec
                            Xc = states[kd]
                            anchor = Xc[Sd]
                            tail = {a + jj: Xc[jj] for jj in range(Sd + 1, W + 1)}
                            sunk_r += kd
                            a += Sd
                            widx += 1
                        fin = score(anchor[None])[0]
                        rows.append({**base, "type": "probe_end", "driver": dn, "method": m, "rounds": sunk_r, **fin})
                for wspec in [w for w in args.exact_windows.split(",") if w]:
                    a, W = map(int, wspec.split(":"))
                    W = min(W, D - a)
                    for m in METHODS:
                        meth = fac(m)
                        X = hs[a][None].repeat(W + 1, 1)
                        meth.start(X, {"a": a, "W": W})
                        meth.errors = []
                        states, feats, hist = [X.clone()], [], []
                        for k in range(1, min(args.kx, W) + 1):
                            Y = torch.stack([F(a + j, X[j][None])[0] for j in range(W)])
                            try:
                                Xn = meth.update(X, Y, {"a": a, "k": k, "F": F})
                                assert torch.isfinite(Xn).all()
                            except Exception:  # noqa: BLE001
                                Xn = X.clone()
                                Xn[1:] = Y
                            f = P.round_features(X, Y, Xn, a, W, k, D, hist)
                            feats.append(f)
                            hist.append({"k": k, "vmax_r": f["vmax_r"], "vmax_d": f["vmax_d"], "vmax_rd": f["vmax_rd"]})
                            X = Xn
                            states.append(X.clone())
                        Ks = list(range(1, len(states)))
                        for S in smenu(W):
                            fin = nat_from(torch.stack([states[k_][S] for k_ in Ks]), a + S)
                            scn = score(fin)
                            for qi, k_ in enumerate(Ks):
                                f = feats[k_ - 1]
                                rows.append({**base, "type": "xwin", "method": m, "a": a, "W": W, "k": k_, "S": S,
                                             "lr": [lg(v) for v in f["r"]], "ld": [lg(v) for v in f["d"]],
                                             "bnd_err": float((states[k_][S] - hs[a + S]).norm() / hs[a + S].norm()),
                                             "nat": scn[qi]})
            else:  # inject
                g = torch.Generator(device="cpu").manual_seed(stable_int(f"inj|{u}|{t}") % (2 ** 31))
                eps = [float(x) for x in args.inj_eps.split(",")]
                for b in [int(x) for x in args.inj_depths.split(",") if x]:
                    if not (1 <= b < D):
                        continue
                    xb = hs[b]
                    dirs = {}
                    z = torch.randn(xb.shape, generator=g).to(xb)
                    dirs["rand"] = z / z.norm()
                    # structured directions: native step into b (= constant-predictor error direction at b), next step
                    ustep = hs[b] - hs[b - 1]
                    dirs["step"] = ustep / ustep.norm().clamp_min(1e-30)
                    unext = F(b, xb[None])[0] - xb  # next native step direction (constant-predictor error at b+1)
                    dirs["next"] = unext / unext.norm().clamp_min(1e-30)
                    xpar = xb / xb.norm()
                    dirs["radial"] = xpar
                    keys, Xs = [], []
                    for dn_, dv in dirs.items():
                        for ep in eps:
                            for sg in (1, -1):
                                keys.append((dn_, ep, sg))
                                Xs.append(xb + sg * ep * xb.norm() * dv)
                    Xs = torch.stack(Xs)
                    fin = nat_from(Xs, b)
                    scn = score(fin)
                    conts = {}
                    for cs in [c for c in args.inj_cont.split(";") if c]:
                        cn, csp = cs.split("=", 1)
                        fl = []
                        for q in range(Xs.shape[0]):
                            rr = P.run_policy(F, Xs[q], b, D, D, P.make_policy(csp), METHODS[0], fac, trace=False)
                            fl.append(rr["final"])
                        conts[cn] = score(torch.stack(fl))
                    for q, (dn_, ep, sg) in enumerate(keys):
                        row = {**base, "type": "inject", "b": b, "dir": dn_, "eps": ep, "sign": sg, "nat": scn[q]}
                        for cn, sc_ in conts.items():
                            row[cn] = sc_[q]
                        rows.append(row)
    store.write(u, rows, expected_rows=len(rows), extra={"sec": round(time.time() - t0, 2), "pos": pos, "P0": P0,
                                                          "n_tgt": len(ids) - P0})
    s = {}
    for r in rows:
        if r.get("type") == "item":
            e_ = s.setdefault(r["item"], [0.0, 0.0, 0])
            e_[0] += r["kl"]
            e_[1] += r["nll"] - r["nll_nat"]
            e_[2] += 1
    print(f"  {n_done + 1}/{len(prep)} {u} {time.time() - t0:.1f}s " +
          " ".join(f"{k}:{v[0] / v[2]:.2e}/{v[1] / v[2]:+.1e}" for k, v in list(s.items())[:12]), flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
