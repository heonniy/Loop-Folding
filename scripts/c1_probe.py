"""Category 1 intervention tier (C1-B predictability, C1-C perturbation/propagation, C1-D output sensitivity).

For each selected problem: teacher-force its d_ref reference generation with the exact full-depth prefix cache
(fp32 by default), then at selected decode positions t and anchors i run, with the SAME fixed prefix cache:
  pred  : multi-horizon state predictors from exact anchor/history (const, linear, mean2, mean4, 2nd-order,
          geometric); hidden errors vs truth + native readout of the predicted state           (E1-6/7)
  pert  : F_i(h+e) vs F_i(h) for realistic predictor errors and a magnitude x direction sweep; E_in/E_out/E_drift
          (row 0 of every batch is the unperturbed h -> in-batch zero control)               (E1-9/10)
          each perturbed state then follows the exact recurrence to D: gains G(i,b), readouts right after the
          injection and at D                                                              (E1-11, E1-14/15/16)
  cum   : coherent estimated window from the anchor (linear / geometric predictor); eta_k = g(h_hat)-g(h);
          ||sum eta|| vs sum ||eta|| vs randomized-sign control; Jacobi-style one-step error     (E1-12)
  neigh : states of t-1, a same-token-id position and a distant position (cross-token locality, E1-8; offline)
One JSONL row per (problem, position, anchor, kind, condition); neighbor states in a safetensors file.

python scripts/c1_probe.py --model ouro14t --source pilot --sets gsmp:discovery --limit 20 --tag probe_pilot
"""
import argparse
import glob
import json
import math
import os
import random
import re
import sys
import time

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.engine import Engine, load_native  # noqa: E402
from loopfold.data import load, build_prompt, stable_int  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--source", default="pilot")
ap.add_argument("--native_tag", default="native_disc", help="native-tier collection (positions/regions)")
ap.add_argument("--sets", required=True)
ap.add_argument("--limit", type=int, default=0, help="problems per set (sorted by stable hash)")
ap.add_argument("--npos", type=int, default=8)
ap.add_argument("--anchors", default="", help="comma list; default per model")
ap.add_argument("--dtype", default="fp32")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--tag", default="probe")
ap.add_argument("--parts", default="pred,pert,cum,neigh")
ap.add_argument("--mags", default="0.001,0.003,0.01,0.03,0.1,0.3")
ap.add_argument("--massive", default="auto", choices=["auto", "off"],
                help="auto: coordinates with mean state-energy share > 1% (massive activations) are excluded from "
                     "sweep directions and the sweep magnitude reference norm; both full and non-massive norms logged")
ap.add_argument("--stress_frac", type=float, default=0.25, help="fraction of positions that also get 100%")
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D = spec.d_ref
dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
model, tok = load_native(spec, depth=D, dtype=dt)
parts = set(args.parts.split(","))
MAGS = [float(x) for x in args.mags.split(",")]
if args.anchors:
    ANCH = [int(x) for x in args.anchors.split(",")]
else:
    ANCH = {"huginn": [1, 4, 8, 16, 24]}.get(spec.family, list(range(D)))
k_sh, n_sh = map(int, args.shard.split("/"))
out_dir = f"{RAW}/c1/{args.tag}/{args.model}"
os.makedirs(out_dir, exist_ok=True)
out_path = f"{out_dir}/rows_shard{k_sh}of{n_sh}.jsonl"
done = set()
if os.path.exists(out_path):
    done = {json.loads(l)["uid"] for l in open(out_path)}

# native-tier metadata -> candidate positions (with regions); fall back to uniform positions
nat = {}
for f in sorted(os.listdir(f"{RAW}/c1/{args.native_tag}/{args.model}")) if os.path.isdir(
        f"{RAW}/c1/{args.native_tag}/{args.model}") else []:
    if f.startswith("meta_"):
        for l in open(f"{RAW}/c1/{args.native_tag}/{args.model}/{f}"):
            r = json.loads(l)
            nat[r["uid"]] = r

work = []
for part in args.sets.split(","):
    ds, split = part.split(":")[:2]
    items = {x["uid"]: x for x in load(ds)}
    recs = list({r["uid"]: r for pth in sorted(glob.glob(f"{RAW}/e01/{args.source}/{args.model}/d{D}/{ds}_{split}*.jsonl"))
                 for r in map(json.loads, open(pth))}.values())
    recs.sort(key=lambda r: stable_int("probe|" + r["uid"]))
    if args.limit:
        recs = recs[: args.limit]
    for r in recs:
        if stable_int(r["uid"]) % n_sh == k_sh and r["uid"] not in done:
            work.append((items[r["uid"]], r))
print(f"[{args.model}] {len(work)} problems, anchors {ANCH}, dtype {args.dtype}", flush=True)

prepared, maxlen = [], 0
for item, r in work:
    p_ids = build_prompt(tok, item, spec.family)
    g_ids = list(r["gen_ids"]) if r.get("gen_ids") is not None else tok(r["text"], add_special_tokens=False)["input_ids"]
    if len(g_ids) < 4:
        continue
    prepared.append((item, r, p_ids, g_ids))
    maxlen = max(maxlen, len(p_ids) + len(g_ids))
eng = Engine(spec, model, B=1, T=maxlen + 8, D=D)
print(f"engine T={eng.T}", flush=True)


def nrm(x):
    return x.float().norm(dim=-1)


@torch.no_grad()
def F(i, X, t, e_t):
    return eng.cand_core(0, t, i, X, e_t).float()


@torch.no_grad()
def readout(X, t):
    lg = eng.head(eng.cand_readout(0, t, X))
    return torch.log_softmax(lg.float(), -1)


def out_metrics(lp, ref_lp, same_lp, target):
    """lp [R,V]; ref_lp [V] (truth at D); same_lp [V] (truth at the same depth) -> dict of lists"""
    rp = ref_lp.exp()
    sp = same_lp.exp()
    kl_ref = (rp[None] * (ref_lp[None] - lp)).sum(-1)
    kl_same = (sp[None] * (same_lp[None] - lp)).sum(-1)
    top1 = lp.argmax(-1)
    top5 = lp.topk(5, -1).indices
    ref5 = ref_lp.topk(5).indices
    ov5 = torch.isin(top5, ref5).float().mean(-1)
    return {"kl_ref": kl_ref.tolist(), "kl_same": kl_same.tolist(), "agree_ref": (top1 == ref_lp.argmax()).tolist(),
            "agree_same": (top1 == same_lp.argmax()).tolist(), "agree_target": (top1 == target).tolist(),
            "target_lp": lp[:, target].tolist(), "top5_ov_ref": ov5.tolist()}


def predictors(Hs, a, k):
    """exact-anchor / exact-history extrapolations of h_{a+k} from h_0..h_a. Returns {name: [H]}"""
    h = Hs[a]
    out = {"const": h}
    if a >= 1:
        d1 = Hs[a] - Hs[a - 1]
        out["linear"] = h + k * d1
    if a >= 2:
        d2 = Hs[a - 1] - Hs[a - 2]
        out["mean2"] = h + k * 0.5 * (d1 + d2)
        out["second"] = h + k * d1 + 0.5 * k * (k + 1) * (d1 - d2)
        rho = float(nrm(d1) / nrm(d2).clamp_min(1e-30))
        rho = min(rho, 1.0)  # geometric decay of the update norm along the last direction
        out["geom"] = h + d1 * sum(rho ** j for j in range(1, k + 1))
    if a >= 4:
        out["mean4"] = h + k * (Hs[a] - Hs[a - 4]) / 4
    return out


def rand_dirs(n, H, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(n, H, generator=g)
    return (v / v.norm(dim=-1, keepdim=True)).to(eng.dev)


fh = open(out_path, "a")
t_all = time.time()
MASS, NM = None, None


def nmn(x):  # norm over non-massive coordinates
    return x.float()[..., NM].norm(dim=-1)


def offm(v):  # project a direction off the massive coordinates and renormalize
    v = v.clone()
    v[..., ~NM] = 0
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)
nb_store = {}
for n_done, (item, r, p_ids, g_ids) in enumerate(prepared):
    t0 = time.time()
    uid = r["uid"]
    ids = p_ids + g_ids
    P, G = len(p_ids), len(g_ids)
    rng = random.Random(stable_int(uid + "|probe"))
    lo, hi = P - 1, P + G - 2
    # positions: from the native-tier sample (keeps region labels), random + one answer position if present
    if uid in nat:
        cand = list(zip(nat[uid]["pos"], nat[uid]["region"], nat[uid]["target_type"]))
    else:
        cand = [(t, "uniform", None) for t in rng.sample(range(lo, hi + 1), min(64, hi - lo + 1))]
    cand = [c for c in cand if lo + 1 <= c[0] <= hi]
    ans = [c for c in cand if c[1] == "answer"]
    rest = [c for c in cand if c[1] != "answer"]
    sel = rng.sample(rest, min(args.npos - min(1, len(ans)), len(rest))) + ans[-1:]
    sel = sorted(sel)
    pos = [c[0] for c in sel]
    # neighbors for cross-token locality: t-1, an earlier same-token-id position, a distant position
    neigh = {}
    for t, _, _ in sel:
        same = [s for s in range(lo, t - 1) if ids[s] == ids[t]]
        far = [s for s in range(lo, hi + 1) if abs(s - t) > (hi - lo) // 3]
        neigh[t] = {"prev": t - 1, "same_id": same[-1] if same else None, "far": rng.choice(far) if far else None}
    cap = sorted(set(pos) | {v for d_ in neigh.values() for v in d_.values() if v is not None})
    if spec.family == "huginn":
        eng.set_s0(0, r["seed"])
    out = eng.prefill(0, torch.tensor(ids, dtype=torch.long), depth=D, capture_pos=cap)
    ST = out["states"].float()  # [D+1, ncap, H]
    E = out.get("e")
    cidx = {t: j for j, t in enumerate(cap)}
    H = ST.shape[-1]
    if MASS is None:
        sh = (ST ** 2 / (ST ** 2).sum(-1, keepdim=True)).mean((0, 1))
        MASS = torch.nonzero(sh > 0.01).flatten().tolist() if args.massive == "auto" else []
        NM = torch.ones(H, dtype=torch.bool, device=eng.dev)
        NM[MASS] = False
        print("massive coords", MASS, [round(float(sh[c]), 4) for c in MASS], flush=True)
    if "neigh" in parts:
        nb_store[uid] = {"cap": torch.tensor(cap, dtype=torch.int32), "states": ST.to(torch.bfloat16).cpu().contiguous()}
    for (t, region, ttype) in sel:
        j = cidx[t]
        Hs = ST[:, j]  # [D+1, H] exact reference boundary states at t
        e_t = None if E is None else E[j]
        target = ids[t + 1]
        stress = rng.random() < args.stress_frac
        # truth readouts at every depth (one batch)
        LP = readout(Hs, t)  # [D+1, V]
        ref_lp = LP[D]
        base = {"uid": uid, "ds": item["ds"], "stratum": item["stratum"], "correct": r["grade"]["correct"],
                "pos": t, "region": region, "ttype": ttype, "gen_frac": (t - lo) / max(1, hi - lo),
                "ref_entropy": float(-(ref_lp.exp() * ref_lp).sum()),
                "ref_margin": float(ref_lp.topk(2).values[0] - ref_lp.topk(2).values[1])}
        # per-position row: truth readout agreement by depth + zero control F_i(h_i) vs stored h_{i+1}
        Z = torch.stack([F(i, Hs[i:i + 1], t, e_t)[0] for i in range(D)])
        rows = [dict(base, kind="pos", massive=MASS, truth_agree_by_depth=(LP.argmax(-1) == ref_lp.argmax()).tolist(),
                     truth_target_lp_by_depth=LP[:, target].tolist(),
                     truth_kl_ref_by_depth=(ref_lp.exp()[None] * (ref_lp[None] - LP)).sum(-1).tolist(),
                     zero_ctrl_rel=(nrm(Z - Hs[1:]) / nrm(Hs[1:])).tolist(),
                     h_norm_by_depth=nrm(Hs).tolist(), upd_norm_by_depth=nrm(Hs[1:] - Hs[:-1]).tolist())]
        for a in ANCH:
            if a >= D:
                continue
            h = Hs[a]
            # ---------------------------------------------------------------- pred (E1-6/7)
            if "pred" in parts:
                ks = [k for k in (1, 2, 4, 8, 16) if a + k <= D]
                names, X, meta = [], [], []
                for k in ks:
                    for nm_, x in predictors(Hs, a, k).items():
                        X.append(x); meta.append((nm_, k))
                X = torch.stack(X)
                truth = torch.stack([Hs[a + k] for _, k in meta])
                err = nrm(X - truth)
                tru_upd = nrm(truth - h[None])
                lp = readout(X, t)
                same = torch.stack([LP[a + k] for _, k in meta])
                kl_same = (same.exp() * (same - lp)).sum(-1)
                om = out_metrics(lp, ref_lp, ref_lp, target)
                # next-update prediction (E1-7): predicted Delta_a vs true Delta_a
                upd_true = Hs[a + 1] - h
                for q, (nm_, k) in enumerate(meta):
                    row = dict(base, kind="pred", anchor=a, horizon=k, predictor=nm_,
                               rel_err=float(err[q] / nrm(truth[q])), err_over_true_update=float(err[q] / tru_upd[q].clamp_min(1e-30)),
                               cos_pred_true_update=float(torch.nn.functional.cosine_similarity(X[q] - h, truth[q] - h, dim=0)) if nm_ != "const" else None,
                               kl_same=float(kl_same[q]), kl_ref=om["kl_ref"][q], agree_ref=om["agree_ref"][q],
                               agree_same=bool(lp[q].argmax() == same[q].argmax()), target_lp=om["target_lp"][q],
                               truth_target_lp_same=float(same[q][target]))
                    if k == 1 and nm_ != "const":
                        pu = X[q] - h
                        row["upd_rel_err"] = float(nrm(pu - upd_true) / nrm(upd_true).clamp_min(1e-30))
                        row["upd_cos"] = float(torch.nn.functional.cosine_similarity(pu, upd_true, dim=0))
                    rows.append(row)
            # ---------------------------------------------------------------- pert (E1-9/10/11, C1-D)
            if "pert" in parts:
                conds, Es = [("zero", 0.0, 0)], [torch.zeros(H, device=eng.dev)]
                # realistic predictor errors of h_a (estimating h_a from earlier anchors, native magnitude)
                for k in (1, 2):
                    if a - k >= 0:
                        for nm_, x in predictors(Hs, a - k, k).items():
                            if nm_ in ("const", "linear", "geom"):
                                ev = x - h
                                conds.append((f"pred_{nm_}_k{k}", float(nrm(ev) / nrm(h)), 0)); Es.append(ev)
                                # matched-norm isotropic control (2 seeds)
                                for s in range(2):
                                    rd = rand_dirs(1, H, stable_int(f"{uid}|{t}|{a}|{nm_}{k}|{s}"))[0]
                                    conds.append((f"iso_match_{nm_}_k{k}", float(nrm(ev) / nrm(h)), s)); Es.append(rd * nrm(ev))
                # magnitude x direction sweep
                g_true = Hs[a + 1] - h  # true update direction at this anchor
                u_dir = g_true / nrm(g_true).clamp_min(1e-30)
                h_dir = h / nrm(h)
                rd = rand_dirs(3, H, stable_int(f"{uid}|{t}|{a}|sweep"))
                orth = rd[0] - (rd[0] @ u_dir) * u_dir
                orth = orth / nrm(orth)
                pe = None
                if a >= 1:  # true linear-predictor error direction at horizon 1
                    pe_v = predictors(Hs, a - 1, 1).get("linear", None)
                    pe = None if pe_v is None else (pe_v - h) / nrm(pe_v - h).clamp_min(1e-30)
                dirs = [("rand0", rd[0]), ("rand1", rd[1]), ("rand2", rd[2]), ("state+", h_dir), ("state-", -h_dir),
                        ("update+", u_dir), ("update-", -u_dir), ("update_orth", orth)]
                if pe is not None:
                    dirs += [("prederr+", pe), ("prederr-", -pe)]
                if MASS:  # directions off the massive coordinates; magnitude relative to the non-massive norm
                    dirs = [(n_, offm(v)) for n_, v in dirs]
                ref_norm = nmn(h)
                mags = MAGS + ([1.0] if stress else [])
                for mg in mags:
                    for dn_, v in dirs:
                        conds.append((f"sweep_{dn_}", mg, 0)); Es.append(v * mg * ref_norm)
                Ev = torch.stack(Es)
                X = (h[None] + Ev).to(dt).float()  # post-cast injected state
                Eact = X - h[None]
                Y = F(a, X, t, e_t)  # [R, H] F_a(h+e); row 0 = F_a(h)
                Eout = Y - Y[0:1]
                Edrift = Eout - Eact
                Ein = nrm(Eact)
                # immediate readout (boundary a+1) and exact recurrence to D with gains
                lp1 = readout(Y, t)
                om1 = out_metrics(lp1, ref_lp, LP[a + 1], target)
                traj_err = [nrm(Eout)]
                Z = Y
                for b in range(a + 1, D):
                    Z = F(b, Z, t, e_t)
                    traj_err.append(nrm(Z - Z[0:1]))
                lpD = readout(Z, t)
                omD = out_metrics(lpD, ref_lp, ref_lp, target)
                TE = torch.stack(traj_err, 1)  # [R, D-a] errors at boundaries a+1..D
                for q, (cn, mg, s) in enumerate(conds):
                    rows.append(dict(base, kind="pert", anchor=a, cond=cn, mag=mg, seed=s, stress=stress and mg >= 1.0,
                                     rel_in=float(Ein[q] / nrm(h)), rel_in_nm=float(nmn(Eact[q]) / nmn(h)),
                                     R_out_nm=float(nmn(Eout[q]) / nmn(Eact[q]).clamp_min(1e-30)),
                                     R_drift_nm=float(nmn(Edrift[q]) / nmn(Eact[q]).clamp_min(1e-30)),
                                     E_in=float(Ein[q]), E_out=float(nrm(Eout[q])),
                                     E_drift=float(nrm(Edrift[q])), R_out=float(nrm(Eout[q]) / Ein[q].clamp_min(1e-30)),
                                     R_drift=float(nrm(Edrift[q]) / Ein[q].clamp_min(1e-30)),
                                     upd_norm=float(nrm(g_true)), h_norm=float(nrm(h)),
                                     gain_to_depth=(TE[q] / Ein[q].clamp_min(1e-30)).tolist(),
                                     rel_err_to_depth=(TE[q] / nrm(Hs[a + 1:])).tolist(),
                                     imm={k_: v[q] for k_, v in om1.items()}, fin={k_: v[q] for k_, v in omD.items()}))
            # ---------------------------------------------------------------- cum (E1-12)
            if "cum" in parts and a >= 1 and a + 2 <= D:
                for pname in ("linear", "geom", "const"):
                    if pname not in predictors(Hs, a, 1):
                        continue
                    Wmax = min(D - a, 8)
                    Hhat = [h] + [predictors(Hs, a, k)[pname] for k in range(1, Wmax)]
                    Hh = torch.stack(Hhat)  # estimates of h_a..h_{a+W-1}
                    gh = torch.stack([F(a + k, Hh[k:k + 1], t, e_t)[0] - Hh[k] for k in range(Wmax)])
                    gt = torch.stack([Hs[a + k + 1] - Hs[a + k] for k in range(Wmax)])
                    eta = gh - gt  # [W, H]
                    for W in sorted({w for w in (2, 4, 8) if w <= Wmax} | {Wmax}):
                        S_ = eta[:W].sum(0)
                        sum_norm = float(nrm(eta[:W]).sum())
                        g = torch.Generator(device="cpu").manual_seed(stable_int(f"{uid}{t}{a}{W}"))
                        signs = (torch.randint(0, 2, (64, W), generator=g) * 2 - 1).float().to(eng.dev)
                        rand_sum = nrm(signs @ eta[:W]).mean()
                        cos_pairs = torch.nn.functional.cosine_similarity(eta[:W, None], eta[None, :W], dim=-1)
                        iu = torch.triu_indices(W, W, 1)
                        cum_state = h + gh[:W].sum(0)  # cumulative update estimate of h_{a+W}
                        jac_state = Hh[W - 1] + gh[W - 1]  # Jacobi-style: one step from the estimate h_hat_{a+W-1}
                        pred_state = predictors(Hs, a, W)[pname]
                        tru = Hs[a + W]
                        X3 = torch.stack([cum_state, jac_state, pred_state])
                        lp3 = readout(X3.to(dt), t)
                        om3 = out_metrics(lp3, ref_lp, LP[a + W], target)
                        rows.append(dict(base, kind="cum", anchor=a, predictor=pname, W=W, n_terms=W - 1,
                                         norm_sum_eta=float(nrm(S_)), sum_norm_eta=sum_norm,
                                         coherence=float(nrm(S_)) / max(sum_norm, 1e-30),
                                         randsign_norm=float(rand_sum), rss_norm=float(nrm(eta[:W]).pow(2).sum().sqrt()),
                                         mean_pair_cos=float(cos_pairs[iu[0], iu[1]].mean()) if W > 1 else None,
                                         err_cum=float(nrm(cum_state - tru) / nrm(tru)),
                                         err_jacobi=float(nrm(jac_state - tru) / nrm(tru)),
                                         err_pred=float(nrm(pred_state - tru) / nrm(tru)),
                                         identity_check=float(nrm((cum_state - tru) - S_) / nrm(S_).clamp_min(1e-30)),
                                         out={k_: [v[0], v[1], v[2]] for k_, v in om3.items()}))
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    fh.flush()
    if "neigh" in parts and (len(nb_store) >= 50 or n_done == len(prepared) - 1):
        flat = {}
        for u, d_ in nb_store.items():
            key = re.sub(r"[^A-Za-z0-9_.-]", "_", u)
            flat[f"{key}/cap"] = d_["cap"]; flat[f"{key}/states"] = d_["states"]
        save_file(flat, f"{out_dir}/neigh_shard{k_sh}of{n_sh}_{n_done}.safetensors")
        nb_store = {}
    print(f"  {n_done + 1}/{len(prepared)} {uid} P={P} G={G} {time.time() - t0:.1f}s total {time.time() - t_all:.0f}s",
          flush=True)
fh.close()
print("ALLDONE", time.time() - t_all)
