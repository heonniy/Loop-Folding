"""E0-1 small multiples: accuracy vs fixed recurrent depth, one panel per model, one line per benchmark
(ALL strata), 95% Wilson intervals; hollow markers where the truncation rate exceeds 10%.

PYTHONPATH=~/lf_tools/pylib python analysis/e01_figure.py results/category0/e01_heldout.json figures/e01_depth.png
"""
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
rows = [r for r in json.load(open(src))["rows"] if r["stratum"] == "ALL"]
MODELS = ["ouro14t", "ouro26t", "dory", "huginn"]
NAMES = {"ouro14t": "Ouro-1.4B-Thinking", "ouro26t": "Ouro-2.6B-Thinking", "huginn": "Huginn-0125",
         "dory": "Dory-4B"}
COL = {"smallmath": "#d62728", "math500": "#9467bd", "gsmp": "#1f77b4", "gsmsym": "#17becf", "mmlupro": "#2ca02c"}


def wilson(p, n, z=1.96):
    if n == 0:
        return 0, 0
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


fig, axes = plt.subplots(1, len(MODELS), figsize=(4 * len(MODELS), 3.6), sharey=True)
for ax, m in zip(axes, MODELS):
    for r in [x for x in rows if x["model"] == m]:
        ds = r["ds"]
        d = sorted(int(k) for k in r["depths"])
        acc = [r["depths"][str(k)]["acc"] if str(k) in r["depths"] else r["depths"][k]["acc"] for k in d]
        ent = [r["depths"].get(str(k), r["depths"].get(k)) for k in d]
        lo = [wilson(e["acc"], e["n"])[0] for e in ent]
        hi = [wilson(e["acc"], e["n"])[1] for e in ent]
        ax.fill_between(d, [100 * x for x in lo], [100 * x for x in hi], color=COL.get(ds, "k"), alpha=.12)
        ax.plot(d, [100 * a for a in acc], "-", color=COL.get(ds, "k"), lw=1.5, label=f"{ds} (n={ent[-1]['n']})")
        for k, e in zip(d, ent):
            ax.plot(k, 100 * e["acc"], "o", ms=5, color=COL.get(ds, "k"),
                    mfc="white" if e["trunc_rate"] > 0.10 else COL.get(ds, "k"))
    ax.set_title(NAMES[m], fontsize=10)
    ax.set_xscale("log", base=2)
    ds_ = sorted({int(k) for r in rows if r["model"] == m for k in r["depths"]})
    ax.set_xticks(ds_); ax.set_xticklabels(ds_)
    ax.set_xlabel("fixed recurrent depth (native reference = rightmost)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=7, loc="upper left")
axes[0].set_ylabel("accuracy (%)  [95% Wilson]")
fig.suptitle("E0-1  Task accuracy vs fixed recurrent depth (greedy, identical problems/prompts/caps; hollow = >10% "
             "truncated)", fontsize=10)
fig.tight_layout()
fig.savefig(dst, dpi=140)
print("wrote", dst)
