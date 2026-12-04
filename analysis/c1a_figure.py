"""C1-A figure: one row per model — (a) relative-update quantile bands + representative / counterexample tokens,
(b) raw update-direction cosine matrix, (c) depth-mean-centered cosine matrix, (d) readout agreement with the
full-depth reference and top-1 flip rate by boundary, (e) pooled update-subspace captured variance (eval) vs random.

PYTHONPATH=~/lf_tools/pylib python analysis/c1a_figure.py --models ouro14t,ouro26t,dory,huginn --tag native_disc
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="ouro14t,ouro26t,dory,huginn")
ap.add_argument("--tag", default="native_disc")
ap.add_argument("--raw", default=os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")))
ap.add_argument("--out", default=None)
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(__file__), "..")
NAMES = {"ouro14t": "Ouro-1.4B-T", "ouro26t": "Ouro-2.6B-T", "huginn": "Huginn-0125", "dory": "Dory-4B"}
models = [m for m in args.models.split(",") if os.path.exists(f"{ROOT}/results/category1/geometry/{m}.json")]
fig, axes = plt.subplots(len(models), 5, figsize=(22, 3.9 * len(models)), squeeze=False)
for row, m in zip(axes, models):
    # prefer the massive-coordinate-masked analysis when one exists (Dory: 2 coords hold ~96% of state energy)
    sfx = "_nomassive" if os.path.exists(f"{ROOT}/results/category1/geometry/{m}_nomassive.json") else ""
    R = json.load(open(f"{ROOT}/results/category1/geometry/{m}{sfx}.json"))
    D = R["D"]
    df = pd.read_parquet(f"{args.raw}/c1/analysis/c1a_{m}_{args.tag}{sfx}.parquet")
    mk = R.get("massive_coords_zeroed") or []
    mtxt = f", masked {len(mk)} massive coords" if sfx and len(mk) else ""
    x = np.arange(D)
    ru = R["E1_1"]["rel_update"]
    ax = row[0]
    ax.fill_between(x, [r["p10"] for r in ru], [r["p90"] for r in ru], alpha=.15, color="C0", label="P10–P90")
    ax.fill_between(x, [r["p25"] for r in ru], [r["p75"] for r in ru], alpha=.3, color="C0", label="P25–P75")
    ax.plot(x, [r["p50"] for r in ru], "C0-", lw=2, label="median")
    cols = [f"rel{i}" for i in range(D)]
    A = df[cols].to_numpy()
    # representative = closest to the median profile; counterexamples = largest late update / non-monotone
    med = np.nanmedian(np.log(A), 0)
    rep = np.nanargmin(np.nansum((np.log(A) - med) ** 2, 1))
    ax.plot(x, A[rep], "k-", lw=1, label="representative")
    late = np.nanargmax(A[:, -1] / A[:, max(1, D // 2)])
    ax.plot(x, A[late], "r--", lw=1, label="counterex.: late growth")
    ax.set_yscale("log"); ax.set_xlabel("update i (h_i→h_{i+1})"); ax.set_ylabel("||Δ_i|| / ||h_i||")
    ax.set_title(f"{NAMES.get(m, m)} D={D}: relative update (n={R['n_positions']} tok, {R['n_problems']} prob{mtxt})", fontsize=8)
    ax.legend(fontsize=6)
    for k, key, ttl in ((1, "cos_matrix_raw_mean", "cos(Δ_i,Δ_j) raw"), (2, "cos_matrix_centered_mean", "cos, depth-mean centered")):
        Cm = np.array(R["E1_2"][key])
        im = row[k].imshow(Cm, vmin=-1, vmax=1, cmap="RdBu_r")
        row[k].set_title(ttl, fontsize=9); row[k].set_xlabel("j"); row[k].set_ylabel("i")
        plt.colorbar(im, ax=row[k], fraction=.046)
    ax = row[3]
    ax.plot(range(D + 1), R["E1_5"]["agree_ref"], "o-", label="top-1 = full-depth ref")
    ax.plot(range(1, D + 1), R["E1_5"]["flip_rate"], "s--", label="top-1 changed vs prev")
    ax.set_xlabel("boundary i"); ax.set_ylim(-.02, 1.02); ax.legend(fontsize=7); ax.set_title("native readout", fontsize=9)
    ax = row[4]
    pu = R["E1_4"]["pooled_update_subspace"]
    ax.plot(pu["k"], pu["eval_captured_update_pca"], "o-", label="update PCA (fit→eval)")
    ax.plot(pu["k"], pu["eval_captured_state_pca"], "^-", label="state PCA (fit→eval)")
    ax.plot(pu["k"], pu["eval_captured_random"], "k:", label="random subspace")
    ax.set_xscale("log", base=2); ax.set_ylim(0, 1); ax.set_xlabel("k"); ax.set_ylabel("captured update variance")
    ax.set_title(f"pooled subspace ({pu['eval']})", fontsize=8); ax.legend(fontsize=7)
fig.suptitle("C1-A  Native recurrent trajectory geometry (teacher-forced own greedy generations, exact prefix KV)",
             fontsize=11)
fig.tight_layout()
out = args.out or f"{ROOT}/figures/c1a_geometry.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=120)
print("wrote", out)
