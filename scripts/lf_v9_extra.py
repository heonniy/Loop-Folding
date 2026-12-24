"""Token-wise damping sets (wave G), raw PPL, memory and GPU time. -> analysis/lf_v9/extra.{json,txt}
Damping: one-token interventions under the common native history, set {0,.125,.25,.5,1}. fixed = one g for all tokens; hid = g with the smallest
error of the predicted inputs against the sequential states (ORACLE); nll = g with the smallest next-token loss (ORACLE, a minimum over a set with
0 and therefore biased downwards: 'null' applies the same minimum after shuffling the candidate losses' deviations across tokens)."""
import glob, json, os
import numpy as np
from lf_v9_agg import boot
RAW = os.environ["LF_RAW"] + "/lf_v9"; MS = ("ouro14t", "ouro26t", "huginn"); J, T = {}, ["# damping sets (dNLL vs g = 0)"]
for m in MS:
    for p in ("nat", "sol"):
        Z = [np.load(f) for f in sorted(glob.glob(f"{RAW}/G/{m}/{p}_dev/*/b*.npz"))]; ar = [str(a) for a in Z[0]["arms"]]; rng = np.random.default_rng(0)
        K = max(z["nll"].shape[2] for z in Z); pad = lambda x, ax, c: np.pad(x, [(0, K - x.shape[i] if i == ax else 0) for i in range(x.ndim)], constant_values=c)  # noqa
        nl = np.concatenate([pad(z["nll"].astype(np.float64), 2, np.nan) for z in Z], 1); va = np.concatenate([pad(z["valid"].astype(bool), 1, False) for z in Z]); pe = np.concatenate([pad(z["perr"].astype(np.float32), 2, np.nan) for z in Z], 1); uid = np.concatenate([z["uids"] for z in Z])
        assert len(set(uid)) == len(uid) == 16, (m, p, len(uid)); den = va.sum(1).astype(float); dep = [3] if m[0] == "o" else list(range(2, 9))
        for s in ("n", "x"):
            ix = [ar.index(f"{s}{g}_nat") for g in ("0", "12", "25", "50", "100")]; L = nl[ix]; d = np.where(va, L - L[:1], 0); e = np.nanmean(pe[ix][..., dep], -1); e = np.where(np.isfinite(e), e, 9e9); q = {}
            for i, g in enumerate((0, .125, .25, .5, 1)): q[f"fixed {g}"] = boot(d[i].sum(1), den)
            pick = e.argmin(0); q["hid"] = boot(np.take_along_axis(d, pick[None], 0)[0].sum(1), den); q["nll"] = boot(d.min(0).sum(1), den)
            fl = d[:, va]; pm = rng.permutation(fl.shape[1]); c = fl - fl.mean(1, keepdims=True); q["null"] = float(np.minimum.reduce([c[i][rng.permutation(fl.shape[1])] if i else fl[0] for i in range(5)]).mean())
            share = [float((pick[va] == i).mean()) for i in range(5)]; J[f"{m}/{p}/{s}"] = dict(q, share_hid=share)
            T.append(f"{m} {p} {'P1' if s == 'n' else 'P2'} " + " | ".join(f"{k} {v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}]" if isinstance(v, list) else f"{k} {v:+.4f}" for k, v in q.items()) + f" | hid picks {np.round(share, 2)}")
T.append("\n# raw PPL (geometric, token-weighted) native and arms")
for w, role in (("C8", "dev"), ("test", "test")):
    for m in MS:
        for p in ("nat", "sol"):
            a, n = {}, 0; nat = 0.
            for f in sorted(glob.glob(f"{RAW}/{w}/{m}/{p}_{role}/*/b*.npz")):
                z = np.load(f); v = z["valid"].astype(bool); n += v.sum(); nat += z["nat_nll"][v].astype(np.float64).sum()
                for i, x in enumerate(z["arms"]): a[str(x)] = a.get(str(x), 0.) + z["nll"][i][v].astype(np.float64).sum()
            if n: r = {"native": float(np.exp(nat / n)), **{k: float(np.exp(v / n)) for k, v in a.items()}}; J[f"ppl/{w}/{m}/{p}"] = r; T.append(f"{w} {m} {p} tokens {n} " + " ".join(f"{k.replace('_own', '')} {v:.3f}" for k, v in r.items()))
T.append("\n# jobs: GPU hours (last attempt), attempts, allocated memory after each batch")
for w in ("P", "H", "K", "W", "G", "C8", "test"):
    D = [json.load(open(f)) for f in glob.glob(f"{RAW}/{w}/*/*/*/done*.json")]; g = [[x[0] for x in d["mem_allocated_reserved_peak_gib"]] for d in D]
    if w == "test":   # three adopted jobs were re-entered after completion (0 s): their time is in the job log
        import re
        lost = [max(map(int, re.findall(r"ALLDONE (\d+)", open(f"{RAW}/queue/s4/h/test_huginn_nat_{k}.log").read()))) for k in (24, 32, 40)] if D else []; assert sum(not x for x in g) in (0, 3); D += [dict(sec=x, mem_allocated_reserved_peak_gib=[]) for x in lost]; g = [x for x in g if x]
    if D: J[f"jobs/{w}"] = dict(jobs=len(D) - (3 if w == 'test' else 0), gpu_h=sum(d["sec"] for d in D) / 3600, max_growth_gib=max(max(x) - min(x) for x in g), peak_gib=max(y[2] for d in D for y in d["mem_allocated_reserved_peak_gib"])); T.append(f"{w} " + str({k: round(v, 3) for k, v in J[f"jobs/{w}"].items()}))
at = {}
for f in glob.glob(f"{RAW}/queue/*/[oha]/*.json"):
    s = json.load(open(f)); q = f.split("/")[-3]; at.setdefault(q, []).append(s.get("attempts", 1))
T.append("attempts " + str({k: dict(jobs=len(v), retried=sum(x > 1 for x in v)) for k, v in at.items()})); J["attempts"] = at
json.dump(J, open("analysis/lf_v9/extra.json", "w"), indent=1); open("analysis/lf_v9/extra.txt", "w").write("\n".join(T) + "\n"); print("\n".join(T))
