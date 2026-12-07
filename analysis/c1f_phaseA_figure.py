"""C1F Phase A summary figure from results/category1f/phaseA_<model>.json (fp32 mechanism/jacobian/precision tiers).

A  backbone: one-step gain of structured directions relative to matched-norm random (geometric-mean ratio, mid anchor,
   relative magnitude 0.1 on the primary scale; kry_hi/kry_lo from the jacobian tier, median ratio)
B  output: final-readout KL of the ACTUAL hidden prediction error vs a random direction with the same final-error norm
   (mean per-problem log ratio, mid anchor, horizon 1)
C  magnitude vs direction (geom predictor, mid anchor, horizon 1): hidden relative error / constant predictor for
   est, predicted-direction+true-magnitude, true-direction+predicted-magnitude, optimal signed projection
D  bf16 numerical floor: local one-step bf16 error on the fp32 reference input vs the fp32 update size, by depth

python analysis/c1f_phaseA_figure.py
"""
import json
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODELS = [("ouro14t", "Ouro-1.4B", 2), ("ouro26t", "Ouro-2.6B", 2), ("dory", "Dory", 2), ("huginn", "Huginn", 8)]
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4 (validated, fixed order; as c1_key_figure)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
R = {m: json.load(open(f"{ROOT}/results/category1f/phaseA_{m}.json")) for m, _, _ in MODELS}


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def f4_ratio(m, a, cond):
    d = R[m]
    if cond.startswith("kry"):
        num, den = g(d, "krylov", f"{a}|{cond}|0.1", "gain", "p50"), g(d, "krylov", f"{a}|rand|0.1", "gain", "p50")
        return num / den if num and den else np.nan
    v = g(d, "F4", f"a{a}|{cond}|0.1|{d['primary_scale']}", "dlog_gain_vs_rand", "mean")
    return math.exp(v) if v is not None else np.nan


fig, axs = plt.subplots(2, 2, figsize=(13, 8.6))
x = np.arange(len(MODELS))
names = [f"{n}\n(anchor {a})" for _, n, a in MODELS]

# A backbone direction gain
ax = axs[0, 0]
conds = [("upd_next+", "next-update dir"), ("upd_prev+", "previous-update dir"), ("span_orth", "orth. to update span"),
         ("kry_hi", "top Jacobian dir (kry_hi)")]
w = 0.8 / len(conds)
for k, (c, lab) in enumerate(conds):
    vals = [f4_ratio(m, a, c) for m, _, a in MODELS]
    ax.bar(x + (k - 1.5) * w, vals, w - 0.02, color=C[k], label=lab, edgecolor="white", linewidth=1.0)
ax.set_yscale("log")
ax.axhline(1, color=INK, lw=1, ls="--")
ax.set_xticks(x, names, color=INK)
ax.set_title("A  Backbone one-step gain vs random direction (mag 0.1)", loc="left", fontsize=11, color=INK)
ax.set_ylabel("gain ratio to matched random (log)", color=INK2)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_ylim(top=150)
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)

# B output harm of actual errors vs matched random
ax = axs[0, 1]
preds = [("const", "constant"), ("linear", "linear"), ("geom", "geometric")]
w = 0.8 / len(preds)
for k, (p, lab) in enumerate(preds):
    vals, lo, hi = [], [], []
    for m, _, a in MODELS:
        e = g(R[m], "F1", f"a{a}|k1|{p}|est", "log_kl_vs_rand")
        v = e["mean"] if e else np.nan
        vals.append(math.exp(v) if e else np.nan)
        ci = (e or {}).get("ci95") or [v, v]
        lo.append(math.exp(v) - math.exp(ci[0]) if e else 0)
        hi.append(math.exp(ci[1]) - math.exp(v) if e else 0)
    ax.bar(x + (k - 1) * w, vals, w - 0.02, color=C[k], label=lab, edgecolor="white", linewidth=1.0,
           yerr=[lo, hi], error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
ax.set_yscale("log")
ax.axhline(1, color=INK, lw=1, ls="--")
ax.set_xticks(x, names, color=INK)
ax.set_title("B  Output KL: actual prediction error vs random dir. (same final norm)", loc="left", fontsize=11,
             color=INK)
ax.set_ylabel("KL ratio (geo-mean, 95% group CI)", color=INK2)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.legend(frameon=False, fontsize=8, title="predictor", title_fontsize=8)

# C magnitude vs direction
ax = axs[1, 0]
vars_ = [("est", "as predicted"), ("estdir_truemag", "pred. dir + true mag"), ("truedir_estmag", "true dir + pred. mag"),
         ("proj_signed", "best scalar on pred. dir")]
w = 0.8 / len(vars_)
for k, (v_, lab) in enumerate(vars_):
    vals = []
    for m, _, a in MODELS:
        e = g(R[m], "F1", f"a{a}|k1|geom|{v_}", "rel_err", "mean")
        c0 = g(R[m], "F1", f"a{a}|k1|const|est", "rel_err", "mean")
        vals.append(e / c0 if e is not None and c0 else np.nan)
    ax.bar(x + (k - 1.5) * w, vals, w - 0.02, color=C[k], label=lab, edgecolor="white", linewidth=1.0)
ax.set_yscale("log")
ax.axhline(1, color=INK, lw=1, ls="--")
ax.set_xticks(x, names, color=INK)
ax.set_title("C  Geometric predictor: hidden error / constant (horizon 1)", loc="left", fontsize=11, color=INK)
ax.set_ylabel("relative error ratio (log; <1 beats constant)", color=INK2)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_ylim(top=8)
ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)

# D bf16 floor vs update size
ax = axs[1, 1]
for k, (m, n, _) in enumerate(MODELS):
    P, D = R[m].get("precision", {}), R[m]["D"]
    dd = [i for i in range(1, D) if g(P, f"local|{i}", "local", "mean") is not None]
    xs = [i / D for i in dd]
    ax.plot(xs, [P[f"local|{i}"]["local"]["mean"] for i in dd], color=C[k], lw=2, marker="o", ms=4,
            label=f"{n} bf16 local step error")
    ax.plot(xs, [P[f"local|{i}"]["upd"]["mean"] for i in dd], color=C[k], lw=2, ls=":", label=f"{n} fp32 update size")
ax.set_yscale("log")
ax.set_xlabel("relative depth i/D (steps i>=1)", color=INK2)
ax.set_ylabel("relative to ||h_i|| (log)", color=INK2)
ax.set_title("D  bf16 one-step error (solid) vs true update size (dotted)", loc="left", fontsize=11, color=INK)
ax.grid(color=GRID, lw=0.8)
ax.set_ylim(top=12)
ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")

for a_ in axs.flat:
    for s in ("top", "right"):
        a_.spines[s].set_visible(False)
fig.text(0.01, 0.005, "fp32 (TF32 off), fit role, 200 problems x 8 positions (A kry: 30 x 4); "
         "Dory primary scale = non-massive norm. Hidden-level numbers are descriptive; see findings/c1f_phase_A.md.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 1))
out = f"{ROOT}/figures/c1f_phaseA.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150)
print("wrote", out)
