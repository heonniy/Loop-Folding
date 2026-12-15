"""csr-v1 CSR1 / CSR1-A: fit feature-linear correction operators from paired (d, T) Gram statistics and evaluate local
response on held-out roles. Fit = policy-v1 fit documents (exposed, fitting only); dev = policy-v1 dev documents
(selection); test = csr-v1 fresh test documents (Jacobi trajectories of the CSR2 runs; reported, never used to fit).

Arms (same fitter for every model; only the structural feature S differs by architecture):
  A1   alpha d                          (magnitude only)            C1  alpha d + c q_u(q_u.d)  (common, 1 direction)
  S1   alpha d + beta J_skip d          (structural, 1 direction)   R1  alpha d + c R d         (random-rotation control)
  Sx   beta J_skip d                    (structure only, no d)      H1  alpha d + c W_h d       (Huginn adapter only)
  C16  alpha d + urxp basis (16)        (common, CORROP-v3 basis)   CS  alpha d + beta S + urxp (common + structural)
Levels: L1 one coefficient set per model, L2 per depth bin (Huginn depth/8 bins, D4 per depth), L0 pooled over all
families (normalized per pair), LOFO fit on the other families (Ouro sizes held out together).
Loss: per-pair normalized squared response residual ||T - A d||^2 / ||T||^2 (weights 1/||T||^2), small relative ridge.

python analysis/csr_v1_fit.py --out results/csr_v1/CSR1 --profiles $LF_RAW/csr_v1/profiles
"""
import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold import csr_v1 as CS  # noqa: E402

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/csr_v1/CSR1")
ap.add_argument("--profiles", default=f"{RAW}/csr_v1/profiles")
ap.add_argument("--models", default="huginn,ouro14t,ouro26t,dory")
ap.add_argument("--test_tag", default="c2_ctl")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
os.makedirs(args.profiles, exist_ok=True)
D = {"huginn": 32, "ouro14t": 4, "ouro26t": 4, "dory": 4}
FAMG = {"huginn": "huginn", "ouro14t": "ouro", "ouro26t": "ouro", "dory": "dory"}
B16 = [f"b{a}{b}" for a in "urxp" for b in "urxp"]
ARMS = {"A1": ["d"], "C1": ["d", "cu"], "S1": ["d", "S"], "R1": ["d", "R"], "Sx": ["S"], "H1": ["d", "A"],
        "C16": ["d"] + B16, "CS": ["d", "S"] + B16}


def load(model, roles, tag):
    G, c, tt, meta = [], [], [], {}
    names = None
    for ds, pn in (("nat", "nat"), ("gsm", "sol")):
        for role in roles:
            for f in sorted(glob.glob(f"{RAW}/csr_v1/{ds}_{pn}_{role}/{model}/{tag}/pairs_*.pt")):
                p = torch.load(f, map_location="cpu")
                names = p["names"]
                G.append(p["G"])
                c.append(p["c"])
                tt.append(torch.tensor(p["meta"]["tt"]))
                for k, v in p["meta"].items():
                    meta.setdefault(k, []).extend(v)
                meta.setdefault("panel", []).extend([ds] * len(p["meta"]["tt"]))
    if not G:
        return None
    G, c, tt = torch.cat(G).double(), torch.cat(c).double(), torch.cat(tt).double()
    nd, nx = torch.tensor(meta["nd"]).double(), torch.tensor(meta["nx"]).double()
    # precision guard: drop pairs whose correction or response is below the FP32 noise floor (normalized loss would
    # otherwise be dominated by 0/0-like pairs); the excluded fraction is reported
    ok = (nd / nx >= 1e-4) & (tt.sqrt() / nx >= 1e-5)
    meta = {k: [v for v, o in zip(vs, ok.tolist()) if o] for k, vs in meta.items()}
    return {"names": names, "G": G[ok], "c": c[ok], "tt": tt[ok], "meta": meta, "n_raw": len(ok),
            "excluded_frac": float(1 - ok.double().mean())}


def dbin(model, i):
    return i // 8 if D[model] == 32 else i


def fit(P, arm, model, level, mask=None):
    idx = [P["names"].index(f) for f in ARMS[arm]]
    w = 1.0 / P["tt"].clamp_min(1e-30)
    sel = torch.ones(len(w), dtype=torch.bool) if mask is None else mask
    i_ = torch.tensor(P["meta"]["i"])
    if level == "L1":
        b = CS.fit_ls(P["G"][sel], P["c"][sel], idx, weights=w[sel])
        return {"bins": {"all": b.tolist()}, "coef": b[None].repeat(D[model], 1)}
    nb = max(dbin(model, D[model] - 1) + 1, 1)
    glob_b = CS.fit_ls(P["G"][sel], P["c"][sel], idx, weights=w[sel])
    coef, bins = torch.zeros(D[model], len(idx)), {}
    for bb in range(nb):
        mb = sel & torch.tensor([dbin(model, int(v)) == bb for v in i_])
        if int(mb.sum()) < 30:  # low-count bin: shrink to the model-level fit
            b = glob_b
        else:
            b = CS.fit_ls(P["G"][mb], P["c"][mb], idx, weights=w[mb])
        bins[str(bb)] = b.tolist()
        for i in range(D[model]):
            if dbin(model, i) == bb:
                coef[i] = b
    return {"bins": bins, "coef": coef}


def resid(P, arm, coef):
    idx = [P["names"].index(f) for f in ARMS[arm]]
    i_ = torch.tensor(P["meta"]["i"])
    out = torch.empty(len(P["tt"]))
    for i in i_.unique().tolist():
        m = i_ == i
        out[m] = CS.pair_resid(P["G"][m], P["c"][m], P["tt"][m], idx, coef[min(i, coef.shape[0] - 1)])
    return out


def q(v, p):
    return float(torch.quantile(v.float(), p)) if len(v) else None


def summ(r, tt=None):
    o = {"n": len(r), "mean": float(r.clamp(max=10).mean()), "median": q(r, .5), "p90": q(r, .9),
         "frac_better_than_jacobi": float((r < 1).double().mean())}
    if tt is not None:  # energy-weighted aggregate: sum ||T - A d||^2 / sum ||T||^2
        o["agg"] = float((r.double() * tt).sum() / tt.sum())
    return o


DATA = {}
for m in args.models.split(","):
    DATA[m] = {"fit": load(m, ["fit"], "c1_pairs"), "dev": load(m, ["dev"], "c1_pairs"),
               "test": load(m, ["test"], args.test_tag)}
    print(m, {k: (None if v is None else len(v["tt"])) for k, v in DATA[m].items()}, flush=True)

OUT = {"protocol": "csr-v1 CSR1 local response fits", "arms": ARMS, "loss": "per-pair normalized LS (w=1/||T||^2)",
       "models": {}}
for m, dd in DATA.items():
    P = dd["fit"]
    if P is None:
        continue
    R = {"n_pairs": {k: (None if v is None else len(v["tt"])) for k, v in dd.items()},
         "excluded_frac": {k: (None if v is None else v["excluded_frac"]) for k, v in dd.items()}, "diag": {}, "fits": {}}
    # oracle / geometric diagnostics per split (Jacobi trajectories; per-pair offline labels)
    for split, Q in dd.items():
        if Q is None:
            continue
        nm = Q["names"]
        Gd, Gs = Q["G"][:, nm.index("d"), nm.index("d")], Q["G"][:, nm.index("S"), nm.index("S")]
        cd, cs_ = Q["c"][:, nm.index("d")], Q["c"][:, nm.index("S")]
        tt = Q["tt"]
        cos_d, cos_s = cd / (Gd * tt).sqrt(), cs_ / (Gs * tt).sqrt()
        gain = (tt / Gd).sqrt()
        i_ = torch.tensor(Q["meta"]["i"])
        per = {}
        for bb in sorted({dbin(m, int(v)) for v in i_}):
            mb = torch.tensor([dbin(m, int(v)) == bb for v in i_])
            per[str(bb)] = {"n": int(mb.sum()), "gain_med": q(gain[mb], .5), "cos_Td_med": q(cos_d[mb], .5),
                            "cos_TS_med": q(cos_s[mb], .5), "skipgain_med": q((Gs[mb] / Gd[mb]).sqrt(), .5),
                            "expl_S_med": q(cos_s[mb] ** 2, .5), "expl_d_med": q(cos_d[mb] ** 2, .5)}
        R["diag"][split] = {"gain_med": q(gain, .5), "cos_Td_med": q(cos_d, .5), "cos_TS_med": q(cos_s, .5),
                            "per_bin": per}
    for arm in ARMS:
        if arm == "H1" and FAMG[m] != "huginn":
            continue
        for lev in ("L1", "L2"):
            f = fit(P, arm, m, lev)
            ent = {"bins": f["bins"]}
            for split in ("fit", "dev", "test"):
                Q = dd[split]
                if Q is None:
                    continue
                r = resid(Q, arm, f["coef"])
                ent[split] = summ(r, Q["tt"])
            R["fits"][f"{arm}_{lev}"] = {**ent, "_coef": f["coef"]}
    # Jacobi reference residual = 1 (A = 0) by definition; frac of pairs better than Jacobi
    OUT["models"][m] = R

# L0 pooled across families and leave-one-family-out (common + structural arms with model-agnostic features)
POOL_ARMS = ["A1", "C1", "S1", "Sx", "C16", "CS"]
fams = {"huginn": ["huginn"], "ouro": ["ouro14t", "ouro26t"], "dory": ["dory"]}
for arm in POOL_ARMS:
    for hold in [None] + list(fams):
        Gs, cs, ws = [], [], []
        for m, dd in DATA.items():
            if dd["fit"] is None or (hold and m in fams[hold]):
                continue
            P = dd["fit"]
            idx = [P["names"].index(f) for f in ARMS[arm]]
            Gs.append(P["G"][:, idx][:, :, idx])
            cs.append(P["c"][:, idx])
            ws.append(1.0 / P["tt"].clamp_min(1e-30) / len(P["tt"]))  # each model equal total weight
        if not Gs:
            continue
        Gc, cc, wc = torch.cat(Gs), torch.cat(cs), torch.cat(ws)
        b = CS.fit_ls(Gc, cc, list(range(Gc.shape[1])), weights=wc)
        key = f"{arm}_L0" if hold is None else f"{arm}_LOFO-{hold}"
        for m, dd in DATA.items():
            if dd["fit"] is None or (hold and m not in fams[hold]):
                continue
            ent = {"bins": {"all": b.tolist()}}
            for split in ("dev", "test"):
                Q = dd[split]
                if Q is not None:
                    ent[split] = summ(resid(Q, arm, b[None].repeat(D[m], 1)), Q["tt"])
            OUT["models"][m]["fits"][key] = {**ent, "_coef": b[None].repeat(D[m], 1)}

# profiles (FeatOp specs) + json summary (coefficients are aggregate fitted numbers, no raw data)
for m, R in OUT["models"].items():
    ops = {}
    for key, ent in R["fits"].items():
        arm = key.split("_")[0]
        ops[f"csr_{key}"] = {"cls": "FeatOp", "kwargs": {"feats": ARMS[arm], "coef": ent["_coef"].float(),
                                                          "name": f"csr_{key}", "fam": FAMG[m]}}
    torch.save({"ops": ops, "protocol": "csr-v1 FeatOp profile", "model": m}, f"{args.profiles}/{m}_csr.pt")
    for ent in R["fits"].values():
        ent.pop("_coef", None)
json.dump(OUT, open(f"{args.out}/csr1_fits.json", "w"), indent=1)
for m, R in OUT["models"].items():
    print("==", m, R["n_pairs"], "diag(test)", {k: R["diag"].get("test", {}).get(k) for k in ("gain_med", "cos_Td_med", "cos_TS_med")})
    for key, ent in sorted(R["fits"].items()):
        print(f"  {key:16s} dev med={ent.get('dev', {}).get('median')!s:.6} agg={ent.get('dev', {}).get('agg')!s:.6}"
              f"  test med={ent.get('test', {}).get('median')!s:.6} agg={ent.get('test', {}).get('agg')!s:.6}"
              f"  coef={[round(v, 3) for v in list(ent['bins'].values())[0]][:3]}")
