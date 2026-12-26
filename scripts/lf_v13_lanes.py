"""lf_v13 S4 from traces (Huginn): how much a change at the output of lane j of window si still matters after the REAL remaining schedule (exact gradients at fixed past K/V), and which direction would help to first order.
sens  mean |d NLL / d z| |z|   err  |h* - z| / |h*|   E, H, d, rnd: first-order dNLL of adding the full error, the present correction, the input change, a random vector of |E|.  python scripts/lf_v13_lanes.py [--n 64]"""
import argparse, glob, json, os
import torch
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=128); ap.add_argument("--tag", default="N"); ap.add_argument("--role", default="fit"); a = ap.parse_args(); PR = f"{os.environ['LF_RAW']}/lf_v13/prof/huginn/{a.tag}"; c = json.load(open(sorted(glob.glob(f"{PR}/config_*.json"))[0])); segs = c["segs"]; out = {}; n1 = lambda t: t.norm(dim=-1)  # noqa
S = {}
for p in ("nat", "sol"):
    for f in sorted(glob.glob(f"{PR}/{p}_{a.role}_*.pt")):
        if int(f.split("_")[-2]) >= a.n: continue
        d = torch.load(f, map_location="cpu", mmap=True)
        for si, (A, W, _) in enumerate(segs):
            if W == 1: continue
            X, Y, Z, g, gn, kn, hs = (d[k].cuda().float() for k in (f"X{si}", f"Y{si}", f"Z{si}", f"gn{si}", f"gn{si}_n", f"gk{si}_n", "hs")); E = hs[:, A + 1:A + W + 1] - Z; G = g * gn[..., None]
            for j in range(W):
                z = Z[:, j]; dd = (Z[:, j - 1] - X[:, j]) if j else 0 * z; r = torch.randn_like(z); r = r / n1(r)[:, None] * n1(E[:, j])[:, None]; dot = lambda v: (G[:, j] * v).sum(-1)  # noqa
                S.setdefault((si, j, p), []).append(torch.stack([gn[:, j] * n1(z), kn[:, j] * n1(z), n1(E[:, j]) / n1(hs[:, A + j + 1]), dot(E[:, j]), dot(Z[:, j] - Y[:, j]), dot(dd), dot(r).abs(), n1(Z[:, j] - Y[:, j]) / n1(z), n1(dd) / n1(z)], -1).cpu())
        del d
K = ["sens_nll", "sens_kl", "err", "E", "H", "d", "|rnd|", "|H|/|z|", "|d|/|z|"]
for (si, j, p), v in S.items(): out[f"{si}.{j}|{p}"] = dict(zip(K, [round(float(x), 5) for x in torch.cat(v).mean(0)]))
os.makedirs("analysis/lf_v13", exist_ok=True); json.dump(out, open(f"analysis/lf_v13/lanes_{a.tag}.json", "w"), indent=0); print("depth of output = start + lane + 1;", K)
for si, (A, W, _) in enumerate(segs):
    if W > 1: print("win", si, "start", A, "| nat sens", [round(out[f"{si}.{j}|nat"]["sens_nll"], 2) for j in range(W)], "E", [round(out[f"{si}.{j}|nat"]["E"], 3) for j in range(W)], "| sol sens", [round(out[f"{si}.{j}|sol"]["sens_nll"], 2) for j in range(W)] if f"{si}.0|sol" in out else "", "err", [round(out[f"{si}.{j}|nat"]["err"], 2) for j in range(W)])
