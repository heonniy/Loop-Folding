"""corrop-v2 summary figures from the public aggregate JSON (results/corrop/C*/).

figures/corrop/corrop_rounds.png   mean final KL vs correction round K for the main windows (cal split): Jacobi, best online,
                                   offline structured operators, sequential FD-Newton (diagnostic, dashed)
figures/corrop/corrop_stride.png   C5 sliding-commit schedules (policy split): lowest mean final KL reachable at each
                                   sequential-round budget per method class (Ouro) / per schedule shape (Huginn, Jacobi)
figures/corrop/corrop_geom.png     C2 operator families (cal energy_rel_d) incl. geom basis ablation, per model

python analysis/corrop_figure.py
"""
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = f"{ROOT}/figures/corrop"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # categorical slots 1-5, fixed order (validated; tables in findings/corrop_*.md)
INK, INK2, GRID, NEUTRAL = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def load_win(model):
    """merge all cal window reports for a model: (window, method) -> entry (first file wins)"""
    out = {}
    for f in sorted(glob.glob(f"{ROOT}/results/corrop/C[123]/win_cal*.json")):
        R = json.load(open(f))
        for wk, mm in R["models"].get(model, {}).items():
            for m, e in mm.items():
                out.setdefault((wk, m), e)
    return out


# ------------------------------------------------------------------------------------------------ figure 1
PANELS = [("ouro14t", "a0w4", "Ouro-1.4B  window (0,4)"), ("ouro14t", "a1w3", "Ouro-1.4B  window (1,3)"),
          ("ouro26t", "a0w4", "Ouro-2.6B  window (0,4)"), ("ouro26t", "a1w3", "Ouro-2.6B  window (1,3)"),
          ("huginn", "a0w32", "Huginn  window (0,32)"), ("huginn", "a16w16", "Huginn  window (16,16)")]
SERIES = [("Jacobi (A=0)", ["jac"], C[0], "-"),
          ("best online (subspace/Broyden secant)", ["subsec_I_m4", "bro_msec_I_m4", "bro_msec_0_m4"], C[1], "-"),
          ("offline geom, magnitude experts", ["prof=binned4_geom"], C[2], "-"),
          ("offline geom, anchor experts", ["prof=anchor_binned4_geom"], C[3], "-"),
          ("sequential FD-Newton (diagnostic)", ["newton_fd_g0.3", "newton_fd"], C[4], "--")]


TOP = 30.0


def fig_rounds():
    fig, axs = plt.subplots(3, 2, figsize=(8.4, 8.2), sharex=False)
    for ax, (model, wk, title) in zip(axs.flat, PANELS):
        W = load_win(model)
        for lab, names, col, ls in SERIES:
            cand = [W[(wk, n)] for n in names if (wk, n) in W]
            if not cand:
                continue
            e = min(cand, key=lambda x: x["rounds_to_0.001"]["mean_capped"])  # best of the class on this window
            Ks = sorted(int(k) for k in e["K"])
            kl = [max(e["K"][str(k)]["kl_mean"], 1e-9) for k in Ks]
            ax.plot(Ks, [min(v, TOP) for v in kl], ls, color=col, lw=2, marker="o", ms=4, label=lab)
            for k, v in zip(Ks, kl):
                if v > TOP:
                    ax.annotate(f"{v:.0e} (off-scale)", (k, TOP), textcoords="offset points", xytext=(4, -10),
                                fontsize=7, color=INK2)
        ax.set_yscale("log")
        ax.set_ylim(3e-9, TOP * 3)
        ax.axhline(1e-3, color=INK2, lw=0.8, ls=":")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("correction round K")
        ax.set_ylabel("mean final KL vs native")
        style(ax)
    h, l = axs.flat[0].get_legend_handles_labels()
    h2, l2 = axs.flat[4].get_legend_handles_labels()
    for hh, ll in zip(h2, l2):
        if ll not in l:
            h.append(hh)
            l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle("Window rollouts (cal, teacher-forced, exact anchor, FP32); dotted line KL = 1e-3", fontsize=10,
                 color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(f"{OUT}/corrop_rounds.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ figure 2
def mclass(m):
    if m == "jac":
        return 0
    if m.startswith("newton") or m == "s0.5":
        return None  # sequential diagnostic / collapsed relaxation: in tables only
    if "anchor" in m:
        return 3
    if m.startswith(("prof=", "gate", "igate")):
        return 2
    return 1  # online (aa, bro)


CLS = [("Jacobi", C[0]), ("online (Anderson/Broyden)", C[1]), ("offline operator", C[2]),
       ("offline operator, anchor experts", C[3])]
HSC = [("uniform", C[0], "s"), ("aggressive early / conservative late", C[2], "o"), ("aggressive late", C[1], "v")]


def hclass(s):
    if s.startswith("A"):
        return None
    if s.startswith(("E", "P")):
        return 1
    if s == "R":
        return 2
    return 0


def frontier(pts):
    best = {}
    for r, kl in pts:
        best[r] = min(best.get(r, 1e9), kl)
    xs = sorted(best)
    return xs, [best[x] for x in xs]


def fig_stride():
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.0))
    for ax, (model, name) in zip(axs[:2], [("ouro14t", "Ouro-1.4B"), ("ouro26t", "Ouro-2.6B")]):
        R = json.load(open(f"{ROOT}/results/corrop/C5/stride_all_{model}.json"))["models"][model]
        pts = {i: [] for i in range(len(CLS))}
        for k, d in R.items():
            s, m = k.split("|", 1)
            mc = mclass(m)
            if mc is None or s.startswith("A"):
                continue
            pts[mc].append((d["rounds_mean"], max(d["kl_mean"], 1e-9)))
        for i, (lab, col) in enumerate(CLS):
            xs, ys = frontier(pts[i])
            ax.plot(xs, ys, "-", color=col, lw=2, marker="o", ms=5, label=lab)
        ax.set_xticks([1, 2, 3])
        ax.set_title(f"{name}: best schedule per round budget (native 4)", fontsize=9, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=7.5)
    R = json.load(open(f"{ROOT}/results/corrop/C5/stride_base_huginn.json"))["models"]["huginn"]
    pts = {i: [] for i in range(len(HSC))}
    for k, d in R.items():
        s, m = k.split("|", 1)
        hc = hclass(s)
        if m != "jac" or hc is None:
            continue
        pts[hc].append((d["rounds_mean"], d["kl_mean"]))
    ax = axs[2]
    for i, (lab, col, mk) in enumerate(HSC):
        xs, ys = frontier(pts[i])
        ax.plot(xs, ys, "-" if len(xs) > 1 else "", color=col, lw=2, marker=mk, ms=6, label=lab)
    ax.set_title("Huginn, Jacobi: schedule shape (native 32)", fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.5)
    for ax in axs:
        ax.set_yscale("log")
        ax.set_xlabel("sequential backbone rounds")
        ax.set_ylabel("mean final KL vs native")
        style(ax)
    fig.suptitle("Sliding-commit stride (policy split, inherited approximate anchors; lower-left is better)",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f"{OUT}/corrop_stride.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ figure 3
FAMS = [("scalar_depth", "scalar per depth"), ("magscalar", "scalar per magnitude bin"),
        ("lowrank", "best shared low-rank"), ("geom_r", "geom: residual slot only"), ("geom_s", "geom: step slot only"),
        ("geom", "geom (step+residual+state)"), ("binned4_geom", "geom, 4 magnitude experts")]


def fig_geom():
    models = [("ouro14t", "Ouro-1.4B"), ("ouro26t", "Ouro-2.6B"), ("huginn", "Huginn")]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    bw = 0.26
    for j, (m, nm) in enumerate(models):
        fams = {}
        for f in (f"C2/fit_{m}_c.json", f"C2/gabl_{m}_c.json"):
            p = f"{ROOT}/results/corrop/{f}"
            if os.path.exists(p):
                for n, e in json.load(open(p))["families"].items():
                    if "failed" not in e:
                        fams[n] = (e["eval"] or e["fit"])["all"]["energy_rel_d"]
        lr = [v for n, v in fams.items() if re.match(r"^lr\d+-l", n)]
        fams["lowrank"] = min(lr) if lr else None
        vals = [fams.get(k) for k, _ in FAMS]
        xs = [i + (j - 1) * bw for i in range(len(FAMS))]
        ax.bar([x for x, v in zip(xs, vals) if v is not None], [v for v in vals if v is not None], width=bw - 0.03,
               color=C[j], label=nm)
    ax.axhline(1.0, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(range(len(FAMS)))
    ax.set_xticklabels([l for _, l in FAMS], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("cal residual energy (1 = Jacobi)")
    ax.set_title("Predicting the actual correction transport T(x,c) (lower is better)", fontsize=10, color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/corrop_geom.png", dpi=160)
    plt.close(fig)


os.makedirs(OUT, exist_ok=True)
fig_rounds()
fig_stride()
fig_geom()
print("wrote", sorted(os.listdir(OUT)))
