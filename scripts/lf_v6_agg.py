"""lf_v6 aggregation of lf_v6_roll stores (copy of lf_v5_agg; + normalised executor stats and per-token tails): one row per (model, panel, role, tag, arm).

metrics (token-weighted over valid scored tokens; CIs = 95% bootstrap over documents, 1000 resamples, paired with the
native reference for the PPL ratio):
  kl        mean KL(native full || arm)           kl_p95 / kl_p99   token tails
  ppl       exp(mean NLL_arm - mean NLL_native)   (relative PPL; 1.01 = +1%)
  top1      top-1 agreement with native full      hidf   final-state relative error vs native full
  klm       mean KL(same-map full depth || arm)    map_kl  sharing-only KL(native || same-map full depth)
  F         deployable backbone evaluations per token, live = evaluated lanes per token (pruned executor)
python scripts/lf_v6_agg.py --exp s0 --out analysis/lf_v6/s0_dev.json
"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
rng = np.random.default_rng(0)
rows = []
for cf in sorted(glob.glob(f"{a.raw}/lf_v6/{a.exp}/*/*/*/config_*.json")):
    d = os.path.dirname(cf)
    ch = os.path.basename(cf)[7:-5]
    dn = sorted(glob.glob(f"{d}/done_*.json"), key=os.path.getmtime)
    if dn and os.path.basename(dn[-1])[5:-5] != ch:  # stale duplicate store (re-hashed after a code push): keep newest finished only
        continue
    cfg = json.load(open(cf))
    fs = sorted(glob.glob(f"{d}/b*_{ch}.npz"))
    if not fs:
        continue
    done = os.path.exists(f"{d}/done_{ch}.json")
    Z = [np.load(f, allow_pickle=True) for f in fs]
    arms = list(Z[0]["arms"])
    per_doc = {}  # arm -> list of (doc stats)
    for z in Z:
        v = z["valid"]
        for n, arm in enumerate(arms):
            for j in range(v.shape[0]):
                m = v[j]
                if not m.any():
                    continue
                per_doc.setdefault(arm, []).append({
                    "n": int(m.sum()), "kl": z["kl"][n, j][m], "nll": z["nll"][n, j][m], "nat": z["nat_nll"][j][m],
                    "agree": z["agree"][n, j][m], "hidf": z["hidf"][n, j][m] if "hidf" in z else z["hid"][n, j][m][:, -1].astype(np.float32),
                    "klm": z["klm"][n, j][m], "map_kl": z["map_kl"][j][m]})
    nF = sum(int(z["nF"]) for z in Z)
    ntok = sum(int(z["n_tok"]) for z in Z)
    live = sum(int(z["live"]) for z in Z) if "live" in Z[0] else 0
    st = {}
    for z in Z:
        if "stats" in z:
            for k, v in json.loads(str(z["stats"])).items():
                st[k] = st.get(k, 0) + v
    for arm, dl in per_doc.items():
        def agg(ix):
            cat = lambda k: np.concatenate([dl[i][k] for i in ix])  # noqa: E731
            kl = cat("kl")
            return {"kl": float(kl.mean()), "ppl": float(np.exp(cat("nll").mean() - cat("nat").mean())),
                    "top1": float(cat("agree").mean()), "hidf": float(cat("hidf").mean()), "klm": float(cat("klm").mean()),
                    "map_kl": float(cat("map_kl").mean()), "kl_p95": float(np.quantile(kl, 0.95)), "kl_p99": float(np.quantile(kl, 0.99))}
        full = agg(range(len(dl)))
        bs = [agg(rng.integers(0, len(dl), len(dl))) for _ in range(a.boot)] if a.boot else []
        ci = {k: [float(np.quantile([b[k] for b in bs], q)) for q in (0.025, 0.975)] for k in ("kl", "ppl", "top1", "hidf")} if bs else {}
        sl = {k[len("sec_late_"):]: v for k, v in st.items() if k.startswith("sec_late_") and not k.startswith("sec_late_n_")}
        sec_late = None
        if arm in sl and st.get(f"sec_late_n_{arm}"):
            sec_late = sl[arm] / st[f"sec_late_n_{arm}"]
        stn = {}
        for k, v in st.items():  # normalise sums by their counters (err*/err_n, w_*/w_n, sec_*/sec_n, o2_hull/(2 o2_n))
            for pre, cnt in (("err", "err_n"), ("w_", "w_n"), ("sec_", "sec_n"), ("o2_hull", "o2_n"), ("lv_rel", "lv_n")):
                if k.startswith(pre) and k != cnt and st.get(cnt):
                    stn[k] = v / st[cnt] / (2 if pre == "o2_hull" else 1)
        rows.append(dict(stats=stn, model=cfg["model"], panel=cfg["panel"], role=cfg["role"], tag=cfg["tag"], arm=arm, sched=cfg["sched"],
                         map=cfg["map_list"], depth=cfg.get("depth_eff"), exec=cfg.get("exec"), F=nF / max(ntok, 1), live=live / max(ntok, 1) or None,
                         docs=len(dl), tokens=int(sum(x["n"] for x in dl)), done=done, ci=ci, sec_late=sec_late, **full))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(rows, open(a.out, "w"), indent=1)
if not a.quiet:
    for r in sorted(rows, key=lambda r: (r["model"], r["panel"], r["F"], r["kl"])):
        print(f"{r['model']:8s} {r['panel']:4s} {r['tag'][r['tag'].find(r['model']) + len(r['model']) + 1:][:14]:14s} {r['arm']:5s} F={r['F']:5.2f} "
              f"KL={r['kl']:.2e} [{r['ci'].get('kl', [0, 0])[0]:.1e},{r['ci'].get('kl', [0, 0])[1]:.1e}] PPL={r['ppl']:.4f} "
              f"top1={r['top1']:.3f} hid={r['hidf']:.3f} klm={r['klm']:.1e} map={r['map_kl']:.1e} docs={r['docs']} {'' if r['done'] else 'PARTIAL'}"
              + (f" secLate={r['sec_late']:.2e}" if r['sec_late'] else ""))
