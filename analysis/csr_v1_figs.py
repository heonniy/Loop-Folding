"""csr-v1 figures Fig1-Fig7 from the committed aggregate JSON (results/csr_v1/*). Needs matplotlib (any env).

python analysis/csr_v1_figs.py [--root .]
"""
import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
args = ap.parse_args()
R = f"{args.root}/results/csr_v1"
OUT = f"{R}/figs"
os.makedirs(OUT, exist_ok=True)
MODELS = ["huginn", "ouro14t", "ouro26t", "dory"]
# fixed-order CVD-safe categorical palette (Okabe-Ito order); identity also carried by labels/markers
PAL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#7F7F7F"]
MK = ["o", "s", "^", "D", "v", "P", "X"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "lines.linewidth": 2})


def load(p):
    try:
        return json.load(open(f"{R}/{p}"))
    except OSError:
        return None


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=150)
    plt.close(fig)
    print("wrote", name)


FIN = json.load(open(f"{args.root}/configs/csr_v1/finalists.json"))["finalists"]
ARMS = ["scalar", "random_ctl", "common", "structural", "combined"]
LAB = {"scalar": "A1 scalar", "random_ctl": "R1 random dir", "common": "common basis", "structural": "structural (skip-path)",
       "combined": "combined"}

# ---------------------------------------------------------------- Fig1 local residual by arm (dev & test)
F1 = load("CSR1/csr1_fits.json")
if F1:
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, split in zip(axs, ["dev", "test"]):
        w = .16
        for j, a in enumerate(ARMS):
            xs, ys = [], []
            for i, m in enumerate(MODELS):
                key = FIN[m]["arms"].get(a, "").replace("v3:csr_", "")
                v = F1["models"][m]["fits"].get(key, {}).get(split, {}) or {}
                if v.get("agg") is not None:
                    xs.append(i + (j - 2) * w)
                    ys.append(v["agg"])
            ax.bar(xs, ys, w * .9, color=PAL[j], label=LAB[a])
        ax.axhline(1, color="k", lw=1, ls="--")
        ax.set_xticks(range(len(MODELS)), MODELS)
        ax.set_title(f"local residual vs Jacobi ({split}; 1 = Jacobi)")
        ax.set_ylim(.5, 1.15)
    axs[0].set_ylabel("sum||T - A d||^2 / sum||T||^2")
    axs[1].legend(fontsize=7, loc="lower right")
    save(fig, "fig1_csr1_local_residual")

# ---------------------------------------------------------------- Fig2 structural signal: cos(T, S d) and skip validation
S2 = load("CSR2/csr2_surface.json")
if F1:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    vals = [(F1["models"][m]["diag"].get("fit") or {}) for m in MODELS]
    x = range(len(MODELS))
    ax.bar([i - .2 for i in x], [v.get("cos_TS_med") or 0 for v in vals], .38, color=PAL[3], label="cos(T, J_skip d) (pairs)")
    if S2:
        ax.bar([i + .2 for i in x], [(S2.get(m, {}).get("skip_validation") or {}).get("cos_skip_true_med") or 0 for m in MODELS],
               .38, color=PAL[0], label="cos(J_skip v, J v) (JVP probe)")
    ax.set_xticks(list(x), MODELS)
    ax.set_ylim(-.1, 1)
    ax.set_title("how much of the true response lies on the skip path")
    ax.legend(fontsize=7)
    save(fig, "fig2_structural_alignment")

# ---------------------------------------------------------------- Fig3 K x S surface (Jacobi, cold exact anchor)
REP = {"huginn": (0, 8), "ouro14t": (0, 4), "ouro26t": (0, 4), "dory": (0, 4)}
if S2:
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, m in zip(axs, MODELS):
        a, W = REP[m]
        surf = S2.get(m, {}).get("surface", {})
        for k in (1, 2, 3, 4):
            pts = sorted((int(key.split("|")[5]), v["kl_med"]) for key, v in surf.items()
                         if key.startswith(f"nat|{a}|{W}|jac|{k}|") and v["kl_med"] is not None)
            if pts:
                ax.plot([p[0] for p in pts], [max(p[1], 1e-9) for p in pts], marker=MK[k - 1], color=PAL[k - 1], label=f"K={k}")
        ax.set_yscale("log")
        ax.set_title(f"{m}  window a={a}, W={W}")
        ax.set_xlabel("commit stride S")
        for t in (1e-4, 1e-3):
            ax.axhline(t, color="grey", lw=.8, ls=":")
    axs[0].set_ylabel("median KL at commit")
    axs[0].legend(fontsize=7)
    save(fig, "fig3_csr2_KxS_surface")

# ---------------------------------------------------------------- Fig4 safe stride vs K (tau = 1e-3), Jacobi vs csr arms
if S2:
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.2), sharey=False)
    for ax, m in zip(axs, MODELS):
        st = S2.get(m, {}).get("stride", {})
        meths = [("jac", "Jacobi")] + [(FIN[m]["arms"][a], LAB[a]) for a in ("common", "structural", "combined") if a in FIN[m]["arms"]]
        for j, (mt, lb) in enumerate(meths):
            pts = []
            for k in (1, 2, 3, 4):
                # matched window only (Huginn a=0 W=8, D=4 models a=0 W=4): arms ran on different window sets
                Wm = "8" if m == "huginn" else "4"
                v = [(e["smax_mean"], e["n"]) for key, e in st.items()
                     if key.split("|")[:3] == ["nat", "a0", Wm] and key.split("|")[3] == mt
                     and key.split("|")[4] == str(k) and key.split("|")[5] == "0.001" and e["smax_mean"] is not None]
                if v:
                    pts.append((k, sum(a * n for a, n in v) / sum(n for _, n in v)))
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=MK[j], color=PAL[j], label=lb)
        ax.set_title(f"{m} (a=0, W={'8' if m == 'huginn' else '4'})")
        ax.set_xlabel("rounds K")
        ax.set_xticks([1, 2, 3, 4])
    axs[0].set_ylabel("mean max feasible S (KL<=1e-3)")
    axs[0].legend(fontsize=7)
    save(fig, "fig4_csr2_safe_stride")

# ---------------------------------------------------------------- Fig5 recovery curves
S3 = load("CSR3/csr3_recovery.json")
if S3:
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, m in zip(axs, MODELS):
        rec = S3.get(m, {}).get("recovery", {})
        Ls = [1, 2, 3] + ([4, 8, 16, 24] if m == "huginn" else [])
        curves = [("commit|jac|ball", "actual Jacobi commit")] + \
                 [(f"ctl|{d}|ball", f"matched-norm {d}") for d in ("rand", "act", "step")] + \
                 [(f"commit|{FIN[m]['arms'].get('structural' if m == 'huginn' else 'combined', '')}|ball", "csr commit")]
        for j, (key, lb) in enumerate(curves):
            e = rec.get(key)
            if not e:
                continue
            pts = [(0, 1.0)] + [(l, e.get(f"R{l}_med")) for l in Ls if e.get(f"R{l}_med") is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=MK[j], color=PAL[j], label=lb)
        ax.axhline(1, color="k", lw=.8, ls="--")
        ax.set_yscale("log")
        ax.set_title(m)
        ax.set_xlabel("continuation depth l after the commit")
    axs[0].set_ylabel("median E_l / E_0 (relative hidden error)")
    axs[0].legend(fontsize=6)
    save(fig, "fig5_csr3_recovery")

# ---------------------------------------------------------------- Fig6 KV decomposition + persistence
KV = load("KV/kv_mechanism.json")
if KV:
    main = {m: next((v for k, v in KV.items() if k.startswith(m + "|") and k.endswith("|kv_jac")), None) for m in MODELS}
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    ax = axs[0]
    cells = [("2x2:hid_only", "hidden-only"), ("2x2:kv_only_APX", "KV-only"), ("APX", "joint (actual)"),
             ("2x2:kv_only_APX_RA", "KV-only, refreshed all")]
    for j, (c, lb) in enumerate(cells):
        xs = [i + (j - 1.5) * .2 for i, m in enumerate(MODELS) if main[m] and c in main[m]]
        ys = [main[m][c]["kl_mean"] for m in MODELS if main[m] and c in main[m]]
        ax.bar(xs, ys, .18, color=PAL[j], label=lb)
    ax.set_xticks(range(len(MODELS)), MODELS)
    ax.set_yscale("log")
    ax.set_ylabel("mean token KL vs native")
    ax.set_title("hidden vs KV contribution (Jacobi schedule)")
    ax.legend(fontsize=7)
    ax = axs[1]
    for j, m in enumerate(MODELS):
        T = main[m]
        if not T:
            continue
        for row, ls in (("FK", "-"), ("FK_RA", ":")):
            ka = (T.get(row) or {}).get("kl_after")
            if not ka:
                continue
            o = sorted(int(x) for x in ka)
            ax.plot([x + 1 for x in o], [max(ka[str(x)]["mean"], 1e-8) for x in o], ls=ls, marker=MK[j], color=PAL[j],
                    label=f"{m} {'stale KV kept' if row == 'FK' else 'KV refreshed'}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("tokens after the single approximate token (+1)")
    ax.set_ylabel("mean KL vs native")
    ax.set_title("one approximate token: does its KV error persist?")
    ax.legend(fontsize=6, ncol=2)
    save(fig, "fig6_kv_mechanism")

# ---------------------------------------------------------------- Fig7 own-cache PPL vs rounds
C4 = load("CSR4/csr4_owncache.json")
if C4:
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, m in zip(axs, MODELS):
        T = next((v for k, v in C4.items() if k.startswith(m + "|")), None)
        if not T:
            continue
        items = sorted({k.split("|")[0] for k in T if k.split("|")[0] != "native"})
        meths = []
        for k in T:
            p = k.split("|")
            if len(p) == 3 and p[1] not in meths:
                meths.append(p[1])
        for j, mt in enumerate(meths):
            pts = [(T[f"{it}|{mt}|full"]["rounds"], T[f"{it}|{mt}|full"]["relppl"], it) for it in items if f"{it}|{mt}|full" in T]
            if not pts:
                continue
            lb = "Jacobi" if mt == "jac" else next((LAB[a] for a, v in FIN[m]["arms"].items() if v == mt and a in LAB),
                                                  "prior frozen" if mt == FIN[m]["prior"] else mt)
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], color=PAL[j % 7], marker=MK[j % 7], label=lb, s=30)
        ax.axhline(1, color="k", lw=.8, ls="--")
        ax.set_yscale("log")
        ax.set_title(m)
        ax.set_xlabel("mean core rounds / token")
    axs[0].set_ylabel("relative PPL vs native (own cache)")
    axs[0].legend(fontsize=6)
    save(fig, "fig7_csr4_ppl_vs_rounds")
