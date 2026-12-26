"""explained displacement of stored later-window predictors on the cal moments of a rollout (same weighting as lf_v12_fitL.py, so numbers from different histories compare).  python scripts/lf_v12_evalL.py QLx,QMx gL,gM"""
import glob, json, os, sys
import torch
torch.set_grad_enabled(False); R, C = f"{os.environ['LF_RAW']}/lf_v12/gram/huginn", f"{os.environ['LF_RAW']}/lf_v12/coef/huginn"; rep = {}
for tag in sys.argv[2].split(","):
    D = {p: [torch.load(f, map_location="cpu", mmap=True, weights_only=False) for f in sorted(glob.glob(f"{R}/{tag}/{p}_cal_*.pt"))] for p in ("nat", "sol")}
    for key in sys.argv[1].split(","):
        P = torch.load(f"{C}/{key}.pt", map_location="cpu", mmap=True, weights_only=False)["P"]
        for w, (av, K) in D["nat"][0]["win"].items():
            for p, d in D.items():
                S = {k: sum(x["S"][w][k].cuda().double() for x in d) for k in ("XX", "XT", "TT")}; H = S["XT"].shape[1] // K; o = []
                for k in range(1, K + 1):
                    q = P[f"{w}.{k}"]; V, U, m, mu = (q[n].cuda().double() for n in ("V", "U", "m", "mu")); B = torch.cat([V @ U.T, (mu - m.reshape(-1) @ V @ U.T)[None]]); st = (B * S["XT"][:, (k - 1) * H:k * H]).sum(); ss = (B * (S["XX"] @ B)).sum(); o.append([round(float((2 * g * st - g * g * ss) / S["TT"][k - 1]), 4) for g in (1., .5)] + [round(float(st / ss), 3)])
                rep[f"{tag}|{key}|{w}|{p}"] = o; print(tag, key, "window", w, p, "R2 at gain 1 / .5, best gain:", o[0], flush=True); del S
json.dump(rep, open("analysis/lf_v12/fit/evalL.json", "w"), indent=1); print("ALLDONE")
