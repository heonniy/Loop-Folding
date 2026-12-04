"""Category 1 key-claim figure (one panel per claim) from results/category1/probe_*_probe_disc.json.

A  predictor error relative to the constant predictor (median ratio, middle anchor, horizon 1; 1 = constant)
B  error propagation R_out at the middle anchor: realistic constant-predictor error vs matched-norm isotropic vs
   true update direction (relative magnitude 0.01)
C  final top-1 agreement after a random perturbation of relative size 0.3, by reference-margin tercile

PYTHONPATH=~/lf_tools/pylib python analysis/c1_key_figure.py
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODELS = [("ouro14t", "Ouro-1.4B", 2), ("ouro26t", "Ouro-2.6B", 2), ("dory", "Dory", 2), ("huginn", "Huginn", 8)]
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4 (validated, fixed order)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
R = {m: json.load(open(f"{ROOT}/results/category1/probe_{m}_probe_disc.json")) for m, _, _ in MODELS}


def pred_ratio(m, a, p):
    t = [x for x in R[m]["pred"] if x["anchor"] == a and x["horizon"] == 1 and x["predictor"] == p]
    return float(np.exp(t[0]["median_log_gain_vs_const"])) if t else np.nan


def real(m, a, cond, key="R_out"):
    t = [x for x in R[m]["E1_9_realistic"] if x["anchor"] == a and x["cond"] == cond]
    return t[0][key]["p50"] if t else np.nan


def sweep(m, a, d, mag=0.01):
    t = [x for x in R[m]["E1_10_sweep"] if x["anchor"] == a and x["dir"] == d and abs(x["mag"] - mag) < 1e-9]
    return t[0]["R_out_med"] if t else np.nan


def margin(m, b, mag=0.3):
    t = [x for x in R[m]["E1_16_margin"] if x["margin_bin"] == b and abs(x["mag"] - mag) < 1e-9]
    return t[0]["fin_agree_ref"] if t else np.nan


panels = [
    ("A  Extrapolation vs constant predictor", "error ÷ constant-predictor error (log)",
     [("linear", lambda m, a: pred_ratio(m, a, "linear")), ("geometric", lambda m, a: pred_ratio(m, a, "geom"))], 1.0, True),
    ("B  Error propagation through one loop", "R_out = ‖F(h+e)−F(h)‖ / ‖e‖",
     [("realistic (constant-pred. error)", lambda m, a: real(m, a, "pred_const_k1")),
      ("isotropic, same norm", lambda m, a: real(m, a, "iso_match_const_k1")),
      ("true update direction", lambda m, a: sweep(m, a, "update+"))], 1.0, False),
    ("C  Final top-1 agreement after 30% random error", "agreement with full-depth reference",
     [(f"{b} margin", (lambda b_: lambda m, a: margin(m, b_))(b)) for b in ("low", "mid", "high")], None, False),
]
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
x = np.arange(len(MODELS))
for ax, (title, ylab, series, ref, logy) in zip(axes, panels):
    w = 0.8 / len(series)
    for k, (lab, fn) in enumerate(series):
        vals = [fn(m, a) for m, _, a in MODELS]
        xs = x - 0.4 + w * (k + 0.5)
        ax.bar(xs, vals, w - 0.02, color=C[k], label=lab, edgecolor="white", linewidth=1.0)
        for xi, v in zip(xs, vals):
            if np.isfinite(v):
                ax.text(xi, v * (1.04 if logy else 1) + (0 if logy else 0.01), f"{v:.2f}", ha="center", va="bottom",
                        fontsize=7.5, color=INK2)
    if ref is not None:
        ax.axhline(ref, color=INK, lw=1, ls="--")
    if logy:
        ax.set_yscale("log")
        ax.set_yticks([1, 1.5, 2, 3, 4, 5], ["1", "1.5", "2", "3", "4", "5"])
        ax.minorticks_off()
    if title.startswith("B"):
        ax.set_ylim(0, 1.95)
    if title.startswith("C"):
        ax.set_ylim(0.6, 1.1)
    ax.set_xticks(x, [f"{n}\n(anchor {a})" for _, n, a in MODELS], color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylab, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if title.startswith("C"):
        ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=3)
    else:
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
fig.text(0.01, 0.005, "discovery split, 200 problems × 8 positions per model, fp32 teacher-forced native trajectories; "
         "medians (A, B) and means (C). Dashed line = constant predictor (A) / no amplification (B).",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = f"{ROOT}/figures/c1_key_claims.png"
fig.savefig(out, dpi=150)
print("wrote", out)
