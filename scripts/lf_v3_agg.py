"""lf_v3 aggregate: one row per (exp, model, panel_role, tag, config hash, arm): token-weighted means of the rollout npz
files of THAT config hash (a re-launched job with other arms never mixes with an earlier one).
python scripts/lf_v3_agg.py --exp k1 [--out analysis/lf_v3/k1.json] [--filter huginn] [--quiet]"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--out", default="")
ap.add_argument("--filter", default="")
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
KEYS = ("kl", "klm", "dnll", "agree", "agreem", "hidf", "hidmf", "nat_nll", "map_kl", "map_dnll")


def one(d, cf):
    ch = cf.split("config_")[1][:-5]
    fs = sorted(glob.glob(f"{d}/b*_{ch}.npz"))
    if not fs:
        return []
    model, pr, tag = d.split("/")[-3:]
    cfg = json.load(open(cf))
    done = os.path.exists(f"{d}/done_{ch}.json")
    acc, ntok = {}, 0
    sec = 0.0
    for f in fs:
        z = np.load(f)
        v = z["valid"]
        ntok += int(v.sum())
        sec += float(z["sec"])
        for n, arm in enumerate(z["arms"]):
            r = acc.setdefault(str(arm), dict.fromkeys(KEYS, 0.0))
            r["kl"] += z["kl"][n][v].sum()
            r["klm"] += z["klm"][n][v].sum()
            r["dnll"] += (z["nll"][n] - z["nat_nll"])[v].sum()
            r["agree"] += z["agree"][n][v].sum()
            r["agreem"] += z["agreem"][n][v].sum()
            r["hidf"] += z["hid"][n][..., -1].astype(np.float32)[v].sum()
            r["hidmf"] += z["hidm"][n][..., -1].astype(np.float32)[v].sum()
            r["nat_nll"] += z["nat_nll"][v].sum()
            r["map_kl"] += z["map_kl"][v].sum()
            r["map_dnll"] += (z["map_nll"] - z["nat_nll"])[v].sum()
    rows = []
    for arm, r in acc.items():
        o = {k: float(x / max(ntok, 1)) for k, x in r.items()}
        o["ppl_ratio"] = float(np.exp(o["dnll"]))
        o["map_ppl_ratio"] = float(np.exp(o["map_dnll"]))
        rows.append(dict(exp=a.exp, model=model, set=pr, tag=tag, hash=ch, arm=arm, tokens=ntok, done=done, sched=cfg["sched"],
                         map=cfg["map_list"], prefill=cfg["prefill"], adapt=cfg.get("adapt", ""), F_per_tok=cfg["rounds"],
                         lane_evals=cfg["lane_evals"], gpu_sec=sec, **o))
    return rows


rows = []
for d in sorted(glob.glob(f"{RAW}/lf_v3/{a.exp}/*/*/*")):
    if a.filter and a.filter not in d:
        continue
    for cf in sorted(glob.glob(f"{d}/config_*.json")):
        rows += one(d, cf)
if not a.quiet:
    for r in rows:
        print(f"{r['model']:9s} {r['set']:8s} {r['tag'][3:]:34s} {r['hash'][:4]} {r['arm']:8s} n={r['tokens']:5d}{'' if r['done'] else '*'} "
              f"F={r['F_per_tok']:3d} KL={r['kl']:.2e} KLm={r['klm']:.2e} PPLx={r['ppl_ratio']:.4f} agr={r['agree']:.3f} "
              f"agrm={r['agreem']:.3f} hid={r['hidf']:.3f} hidm={r['hidmf']:.3f} | mapKL={r['map_kl']:.2e} mapPPLx={r['map_ppl_ratio']:.4f}")
if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)
