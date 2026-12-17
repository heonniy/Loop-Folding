"""lf_v2 figures from committed aggregate JSON (results/lf_v2/**). Needs matplotlib. python analysis/lf_v2_figs.py [names...]
Every figure plots measured aggregates except `provenance`, which is a schematic and says so."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "lf_v2")
OUT = f"{R}/figs"
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
INK, SUB, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 2, "lines.markersize": 6})
NAME = {"huginn": "Huginn", "ouro14t": "Ouro 1.4B", "ouro26t": "Ouro 2.6B", "dory": "Dory"}
MS = list(NAME)


def load(p):
    return json.load(open(f"{R}/{p}"))


def ix(rows):
    return {(r["model"], r["sched"], r["arm"]): r for r in rows}


def save(f, n):
    f.savefig(f"{OUT}/{n}.png")
    plt.close(f)
    print("wrote", n)


def provenance():
    """schematic: which function evaluation each lane's committed bank comes from (Jacobi W=4, K=1..3; protect-first 1:1/3:2)"""
    f, ax = plt.subplots(1, 3, figsize=(11, 2.7))
    col = {"exact": BLUE, "stale": ORANGE, "missing": GRAY}
    for x, (t, segs) in zip(ax, (("W4 K2 (2 rounds)", [(4, 2)]), ("W1 K1 / W3 K2 (3 rounds)", [(1, 1), (3, 2)]), ("W2 K1 / W2 K1 (2 rounds)", [(2, 1), (2, 1)]))):
        a0, r0 = 0, 0
        inherited = False
        for W, K in segs:
            for r in range(K):
                for i in range(W):
                    ok = i <= r and not inherited
                    com = r == K - 1
                    x.add_patch(plt.Rectangle((a0 + i + .05, r0 + r + .08), .9, .84, facecolor=col["exact"] if ok else col["stale"], alpha=1 if com else .3, edgecolor="white", lw=1.5))
                    lab = "exact" if ok else ("from approx.\nanchor" if i <= r else "input = guess" if r == 0 else f"input from\nround {r}")
                    x.text(a0 + i + .5, r0 + r + .5, lab, ha="center", va="center", fontsize=6.5, color="white" if com else INK)
            inherited = inherited or W > K
            a0, r0 = a0 + W, r0 + K
        x.set(xlim=(0, 4), ylim=(r0, 0), title=t, xlabel="recurrent loop", ylabel="sequential round" if x is ax[0] else "", xticks=[.5, 1.5, 2.5, 3.5], xticklabels=[1, 2, 3, 4], yticks=[i + .5 for i in range(r0)], yticklabels=range(1, r0 + 1))
        x.grid(False)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)]
    f.legend(h, ["bank from the exact input", "bank from an input that was later corrected (stale) or from an approximate anchor"], loc="lower center", ncol=1, bbox_to_anchor=(.5, -.2))
    f.suptitle("Schematic (not data): where each committed K/V bank comes from. Solid = committed round, pale = scratch", x=.01, ha="left", fontsize=10)
    f.tight_layout()
    save(f, "fig1_bank_provenance")


def headroom():
    """KL after replacing part of the committed bank by native values, relative to keeping stale banks"""
    r = ix(load("phase1/headroom.json"))
    f, ax = plt.subplots(1, 4, figsize=(13, 3.1), sharey=True)
    pick = {"huginn": ["8:1+", "8:2+", "8:3+", "4:2+", "16:4+"], "ouro14t": ["1:1/3:2", "1:1/3:1", "4:2"], "ouro26t": ["1:1/3:2", "1:1/3:1", "4:2"], "dory": ["4:2", "4:1", "1:1/3:1"]}
    arms = [("natK", "native K only", YELLOW), ("natV", "native V only", ORANGE), ("nat", "native K and V", BLUE)]
    for x, m in zip(ax, MS):
        for j, (a, l, c) in enumerate(arms):
            v = [r[(m, s, a)] for s in pick[m]]
            p = np.arange(len(v)) + (j - 1) * .27
            x.bar(p, [q["kl_ratio"] for q in v], .24, color=c, label=l)
            x.errorbar(p, [q["kl_ratio"] for q in v], [[q["kl_ratio"] - q["kl_ratio_ci"][0] for q in v], [q["kl_ratio_ci"][1] - q["kl_ratio"] for q in v]], fmt="none", ecolor=INK, lw=.8)
        x.axhline(1, color=SUB, lw=1)
        x.set(title=NAME[m], xticks=range(len(pick[m])), xticklabels=[s.rstrip("+") for s in pick[m]], ylim=(0, 1.1))
        x.grid(axis="x", visible=False)
    ax[0].set_ylabel("KL / KL with stale banks")
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.03, -.01), ncol=3)
    f.suptitle("Oracle headroom: most of the cache damage is carried by V, not K (dev, own cache, 95% CI over documents)", x=.01, ha="left")
    f.tight_layout()
    save(f, "fig2_kv_headroom")


def depth():
    r = ix(load("phase1/headroom.json"))
    f, ax = plt.subplots(1, 4, figsize=(13, 2.9), sharey=True)
    for x, m, ss in zip(ax, MS, (["8:1+", "8:2+", "8:3+"], ["1:1/3:2", "1:1/3:1", "4:2"], ["1:1/3:2", "1:1/3:1", "4:2"], ["4:2", "4:1", "1:1/3:1"])):
        g = ["d0-7", "d8-15", "d16-23", "d24-31"] if m == "huginn" else ["d0", "d1", "d2", "d3"]
        for s, c in zip(ss, (BLUE, ORANGE, AQUA)):
            x.plot(range(4), [r[(m, s, q)]["kl_ratio"] for q in g], "o-", color=c, label=s.rstrip("+"))
        x.axhline(1, color=SUB, lw=1)
        x.set(title=NAME[m], xticks=range(4), xticklabels=["1-8", "9-16", "17-24", "25-32"] if m == "huginn" else [1, 2, 3, 4], ylim=(0, 1.15), xlabel="loops whose bank is made native")
        x.legend(loc="lower left")
    ax[0].set_ylabel("KL / KL with stale banks")
    f.suptitle("Where the cache damage sits: last loop for the 4-loop models, spread over depth for Huginn", x=.01, ha="left")
    f.tight_layout()
    save(f, "fig3_kv_depth")


def local_vs_closed():
    """local held-out bank residual (x) against closed-loop KL ratio (y) for every commit-time KV correction"""
    r = ix(load("phase1/closedB.json"))
    f, ax = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    groups = [("inter-round secants", ["round_layer"], ORANGE, "s"), ("other loops' banks", ["cross_layer"], AQUA, "^"), ("projected unseen input (+ others)", ["xp_layer", "xcross_layer", "xfull_layer"], BLUE, "o")]
    for x, m in zip(ax, MS):
        for l, ks, c, mk in groups:
            X, Y = [], []
            for fn in sorted(os.listdir(f"{R}/fits")):
                d = json.load(open(f"{R}/fits/{fn}"))
                if d["model"] != m:
                    continue
                for (mm, s, a), q in r.items():
                    if mm == m and a[2:] in ks and SN(m, d["sched"]) == s:
                        e = d["kv"].get(a[2:])
                        if e:
                            X.append(np.mean([e[p]["all"] for p in e]))
                            Y.append(q["kl_ratio"])
            x.scatter(X, Y, s=34, color=c, marker=mk, edgecolor="white", lw=1, label=l)
        x.axhline(1, color=SUB, lw=1)
        x.axvline(1, color=SUB, lw=1)
        x.set(title=NAME[m], yscale="log", xlabel="held-out local bank residual (1 = stale)")
    ax[0].set_ylabel("closed-loop KL / stale")
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.03, -.01), ncol=3)
    f.suptitle("A better local K/V reconstruction is not enough: it transfers to closed loop on Huginn, not on Ouro (dev)", x=.01, ha="left")
    f.tight_layout()
    save(f, "fig4_local_vs_closed")


def SN(m, name):
    sys.path.insert(0, os.path.join(R, "..", "..", "scripts"))
    import lf_v2_jobs as J
    return {n: s + ("w" if w else "") for n, s, w in J.xsched(m) + J.p2sched(m)}.get(name)


def joint():
    """2 x 2 (hidden commit correction x KV correction), closed loop"""
    r = ix(load("phase1/closedB.json"))
    f, ax = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    pick = {"huginn": ["8:1+", "8:2+", "8:3+", "4:2+"], "ouro14t": ["1:1/3:2", "3:2/1:1", "4:3", "2:1/2:1"], "ouro26t": ["1:1/3:2", "3:2/1:1", "4:3", "2:1/2:1"], "dory": ["1:1/3:2", "3:2/1:1", "4:3", "4:2"]}
    for x, m in zip(ax, MS):
        kv = "k_xp_layer" if m == "huginn" else "k_xfull_layer"
        for j, (a, l, c) in enumerate(((kv, "K/V only", BLUE), ("h_l", "hidden only", ORANGE), ("j_l", "both", AQUA))):
            v = [r[(m, s, a)] for s in pick[m]]
            p = np.arange(len(v)) + (j - 1) * .25
            y = [q["kl_ratio"] for q in v]
            x.vlines(p, np.minimum(y, 1), np.maximum(y, 1), color=c, lw=2)
            x.plot(p, y, "o", color=c, label=l, ms=7)
        x.axhline(1, color=SUB, lw=1)
        x.set(title=NAME[m], xticks=range(len(pick[m])), xticklabels=[s.rstrip("+") for s in pick[m]], yscale="log")
        x.grid(axis="x", visible=False)
    ax[0].set_ylabel("closed-loop KL / no correction")
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.03, -.01), ncol=3)
    f.suptitle("What has to be corrected depends on the model: banks on Huginn, the committed hidden state on Ouro (dev)", x=.01, ha="left")
    f.tight_layout()
    save(f, "fig5_joint_ablation")


def drift():
    """own-cache drift with scored position (long natural documents, 1024 scored tokens)"""
    R_ = load("phase1/long1_drift.json")
    pick = [("huginn", "8:2+", [("stale", "no correction", ORANGE), ("uni", "K/V correction", BLUE), ("nat", "native K/V (oracle)", GRAY)]),
            ("huginn", "8:1+", [("stale", "no correction", ORANGE), ("uni", "K/V correction", BLUE), ("nat", "native K/V (oracle)", GRAY)]),
            ("ouro26t", "1:1/3:2", [("stale", "no correction", ORANGE), ("h2", "hidden correction", AQUA), ("nat", "native K/V (oracle)", GRAY)]),
            ("ouro14t", "2:1/2:1", [("stale", "no correction", ORANGE), ("h2", "hidden correction", AQUA), ("nat", "native K/V (oracle)", GRAY)])]
    f, ax = plt.subplots(1, 4, figsize=(13, 3))
    for x, (m, s, arms) in zip(ax, pick):
        for a, l, c in arms:
            q = next((r for r in R_ if (r["model"], r["sched"], r["arm"]) == (m, s, a)), None)
            if q:
                e = q["edges"]
                x.plot([(u + v) / 2 for u, v in zip(e, e[1:])], q["kl"], "o-", color=c, label=l)
                x.text(905, q["kl"][-1], " " + l.split(" (")[0], va="center", fontsize=7, color=SUB)
        x.set(title=f"{NAME[m]}  {s.rstrip('+')}  (n={q['docs']} docs)", yscale="log", xlabel="scored token position", xlim=(0, 1330))
    ax[0].set_ylabel("KL to native")
    f.suptitle("Long own-cache runs: the correction keeps its advantage and the error reaches a plateau instead of growing", x=.01, ha="left")
    f.tight_layout()
    save(f, "fig6_long_drift")


def skip():
    """fitted hidden commit correction vs simply skipping the mispredicted loops (Ouro)"""
    r = ix(load("phase1/skipctl.json"))
    ss = ["1:1/3:2", "3:2/1:1", "2:1/1:1/1:1", "4:3", "1:1/3:1", "2:1/2:1", "4:2"]
    f, ax = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
    for x, m in zip(ax, ("ouro14t", "ouro26t")):
        for j, (a, l, c) in enumerate((("skip", "skip the mispredicted loops", ORANGE), ("h2", "fitted hidden correction", BLUE), ("pr", "in-window corrector (prior)", AQUA))):
            y = [r[(m, s, a)]["kl_ratio"] if (m, s, a) in r else np.nan for s in ss]
            p = np.arange(len(ss)) + (j - 1) * .24
            x.vlines(p, np.minimum(y, 1), np.maximum(y, 1), color=c, lw=2)
            x.plot(p, y, "o", color=c, label=l, ms=7)
        x.axhline(1, color=SUB, lw=1)
        x.axvline(3.5, color=GRID, lw=1.5)
        x.set(title=NAME[m], yscale="log", xticks=range(len(ss)), xticklabels=ss)
        x.tick_params(axis="x", labelsize=7)
        x.grid(axis="x", visible=False)
    ax[0].set_ylabel("closed-loop KL / no correction")
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.03, -.01), ncol=3)
    f.suptitle("Where the hidden correction is real: only where it beats skipping (left of the line 3 rounds, right 2 rounds; dev)", x=.01, ha="left")
    f.tight_layout()
    save(f, "fig7_skip_control")


def traj():
    """error of the committed state of each window and its inherited / new / history parts; the first non-native boundary is marked"""
    T = {(r["model"], r["sched_name"], r["arm"]): r for r in load("phase2/traj.json")}
    pick = [("huginn", "w4k2"), ("huginn", "w8k2"), ("ouro14t", "w2k1"), ("ouro14t", "s13_12")]
    f, ax = plt.subplots(1, 4, figsize=(13, 3.1))
    for x, (m, sn) in zip(ax, pick):
        r = T[(m, sn, "j")]
        w = r["win"]
        b = [q["a"] + q["S"] for q in w]
        for k, l, c in (("P", "total error", INK), ("N", "new approximation in this window", ORANGE), ("Q", "approximate K/V history", BLUE), ("I", "inherited from earlier windows", AQUA)):
            x.plot(b, [q[k] for q in w], "o-", color=c, label=l, lw=2 if k != "P" else 1.5, ls="-" if k != "P" else "--", ms=5)
        fb = next((q["a"] + q["S"] for q in w if q["W"] > q["K"]), None)
        if fb:
            x.axvline(fb, color=GRAY, lw=1, ls=":")
            last = fb == b[-1]
            x.text(fb, x.get_ylim()[1] * 1.03, "first approximate commit ", fontsize=6.5, color=SUB, va="bottom", ha="right" if last else "left")
        x.set_title(f"{NAME[m]} {r['sched']}", pad=14)
        x.set(xlabel="committed loop", xticks=b, ylim=(0, None))
        x.text(.5, .9, f"KL {r['kl']:.3g}", transform=x.transAxes, ha="center", fontsize=8, color=SUB)
    ax[0].set_ylabel("error / native state norm")
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.03, -.01), ncol=4)
    f.suptitle("What each window adds: inherited error fades, new approximation and history dominate (dev, own cache, stale banks)", x=.01, ha="left")
    f.tight_layout()
    save(f, "fig8_trajectory")


def regional():
    """same number of rounds and lane evaluations, different placement of the rounds over depth (Huginn)"""
    T = [r for r in load("phase2/traj.json") if r["model"] == "huginn" and r["sched_name"][0] == "k"] + [r for r in load("phase2/traj.json") if r["model"] == "huginn" and r["sched_name"] in ("w8k2", "w8k3")]
    f, ax = plt.subplots(1, 3, figsize=(12, 3.2), gridspec_kw={"width_ratios": [4, 7, 5]})
    for x, n in zip(ax, (6, 8, 12)):
        R_ = [r for r in T if r["rounds"] == n]
        names = sorted({r["sched_name"] for r in R_}, key=lambda q: next(r["kl"] for r in R_ if (r["sched_name"], r["arm"]) == (q, "j")))
        for j, (a, l, c) in enumerate((("j", "stale banks", ORANGE), ("b", "banks with K/V correction", BLUE))):
            y = [next(r for r in R_ if (r["sched_name"], r["arm"]) == (q, a)) for q in names]
            p = np.arange(len(names)) + (j - .5) * .2
            x.vlines(p, [q["kl_ci"][0] for q in y], [q["kl_ci"][1] for q in y], color=c, lw=1.5)
            x.plot(p, [q["kl"] for q in y], "o", color=c, label=l)
        lab = {"w8k2": "2-2-2-2", "w8k3": "3-3-3-3"}
        x.set(title=f"{n} rounds in total", xticks=range(len(names)), xticklabels=[lab.get(q, "-".join(q[1:])) for q in names], ylim=(0, None))
        x.tick_params(axis="x", labelsize=7, rotation=30)
        x.grid(axis="x", visible=False)
    ax[0].set_ylabel("KL to native")
    ax[1].set_xlabel("rounds given to the four 8-loop windows, first to last")
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.03, -.01), ncol=2)
    f.suptitle("Huginn: the number of rounds decides the error, placement hardly; 2-2-2-2 is the exception with stale banks (dev, 95% document bootstrap)", x=.01, ha="left")
    f.tight_layout()
    save(f, "fig9_regional")



def suffix():
    """Huginn dev: sequential last-R loops with four bank rules, and the folded schedules at the same number of rounds with the same rule"""
    T = load("phase3/int01_h.json")
    P = [r for r in T if r["sched"].endswith("/1:1+")]
    rs = sorted({r["rounds"] for r in P})
    f, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for a, l, c in (("stale", "own banks", ORANGE), ("last", "one shared last bank", AQUA), ("lx", "shared last bank + projection", BLUE)):
        y = [next(r for r in P if (r["rounds"], r["arm"]) == (n, a)) for n in rs]
        ax[0].plot(rs, [q["kl"] for q in y], "o-", color=c, label=l)
        ax[1].plot(rs, [100 * (q["relppl"] - 1) for q in y], "o-", color=c, label=l)
    F = [("8:2+", "8:2 (64 lanes)", "^"), ("s16/4:2+", "skip 16, 4:2 (32)", "s"), ("s16/8:4+", "skip 16, 8:4 (64)", "D"), ("8:3+", "8:3 (96)", "v")]
    for sc, l, mk in F:
        y = next(r for r in T if (r["sched"], r["arm"]) == (sc, "lx_j"))
        ax[0].plot(y["rounds"], y["kl"], mk, color=VIOLET, ms=7, label=l, mec="white", mew=.8)
        ax[1].plot(y["rounds"], 100 * (y["relppl"] - 1), mk, color=VIOLET, ms=7, mec="white", mew=.8)
    ax[0].set(yscale="log", xlabel="sequential rounds (= lanes for the lines)", ylabel="KL to native", title="Output divergence")
    ax[1].set(yscale="symlog", xlabel="sequential rounds", ylabel="PPL change (%)", title="Perplexity", ylim=(-.3, 60))
    ax[1].set_yscale("symlog", linthresh=1)
    ax[1].set_yticks([0, 1, 3, 10, 50], ["0", "1", "3", "10", "50"])
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.03, .02), ncol=4, fontsize=8, title="lines: last R loops in sequence; violet: folds with the projection", title_fontsize=8, alignment="left")
    f.suptitle("Huginn: most of the error of running fewer loops sits in the K/V history (dev, 64 documents)", x=.01, ha="left")
    f.tight_layout()
    save(f, "fig10_suffix")


def propagation():
    """direction quality of the in-window correction, by round (last lane of the first window)"""
    T = [r for r in load("phase3/trace.json") if r["arm"] == "r"]
    G = [("huginn", "w16k4"), ("huginn", "w32k6"), ("ouro14t", "w4k3"), ("ouro26t", "w4k3")]
    f, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for (m, sn), c in zip(G, (BLUE, AQUA, ORANGE, YELLOW)):
        R_ = [r for r in T if (r["model"], r["sched_name"]) == (m, sn) and r["win"] == 0]
        if not R_:
            continue
        L = max(r["lane"] for r in R_)
        R_ = sorted([r for r in R_ if r["lane"] == L], key=lambda r: r["round"])
        k = [r["round"] + 1 for r in R_]
        lab = f"{NAME[m]} {sn[1:].replace('k', ':')}"
        ax[0].plot(k, [np.nan if r["cos_med"] is None else r["cos_med"] for r in R_], "o-", color=c, label=lab)
        ax[1].plot(k, [100 * r["harm"] for r in R_], "o-", color=c, label=lab)
    ax[0].axhline(0, color=GRAY, lw=1)
    ax[0].set(xlabel="round in the window", ylabel="cosine, predicted vs true response", title="Direction of the correction", ylim=(-1, 1))
    ax[1].set(xlabel="round in the window", ylabel="tokens made worse (%)", title="How often it hurts", ylim=(0, 100))
    ax[0].legend(fontsize=8)
    f.suptitle("In-window correction, last lane (dev)", x=.01, ha="left")
    f.tight_layout()
    save(f, "fig11_propagation")


def pareto():
    """frozen test quality vs isolated latency at batch 1, context 512"""
    T = [r for r in load("phase4/pareto.json") if (r["B"], r["ctx"]) == (1, 512)]
    f, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    H = [r for r in T if r["model"] == "huginn"]
    G = [("last R loops, own banks", ORANGE, "o-", [f"nat{r}" for r in (4, 6, 8, 11, 16)]), ("last R loops, shared bank + projection", BLUE, "o-", [f"p{r}_lx" for r in (4, 6, 8, 11, 16)]),
         ("folds, Phase 1 K/V correction", GRAY, "s", ["w8k2_uni", "w8k3_uni"]), ("folds, shared bank + projection", VIOLET, "s", ["w8k2_lx", "a42_lx", "a84_lx", "w8k3_lx"])]
    nm = {"w8k2": "8:2", "a42": "skip16 4:2", "a84": "skip16 8:4", "w8k3": "8:3"}
    for l, c, st, its in G:
        y = [next(r for r in H if r["item"] == i) for i in its if any(r["item"] == i for r in H)]
        ax[0].plot([q["speedup"] for q in y], [q["kl"] for q in y], st, color=c, label=l)
        if c == BLUE:
            for q in y:
                ax[0].annotate("R=" + q["item"][1:-3], (q["speedup"], q["kl"]), textcoords="offset points", xytext=(4, -11), fontsize=7.5, color=SUB)
        if st == "s":
            for q in y:
                t = {"w8k2_lx": "8:2 = skip16 8:4", "a42_lx": "skip16 4:2", "w8k3_lx": "8:3", "w8k2_uni": "8:2", "w8k3_uni": "8:3"}.get(q["item"])
                if t:
                    o = {"w8k2_lx": (-8, 6), "a42_lx": (6, 6), "w8k3_lx": (7, -4)}.get(q["item"], (-6, 6))
                    ax[0].annotate(t, (q["speedup"], q["kl"]), textcoords="offset points", xytext=o, fontsize=7.5, color=VIOLET if c == VIOLET else SUB, ha="left" if o[0] > 0 else "right")
    ax[0].set(yscale="log", xlabel="speedup over native", ylabel="KL to native", title="Huginn")
    ax[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, -.17))
    lab = {"s13_12": "1:1/3:2", "s121_111": "1:1/2:1/1:1", "s13_11": "1:1/3:1", "w4k3": "4:3"}
    for x, m in zip(ax[1:], ("ouro14t", "ouro26t")):
        O = [r for r in T if r["model"] == m]
        for l, c, st, ok in (("fewer loops in sequence", ORANGE, "o-", lambda i: i in ("nat2", "nat3")), ("folds, no correction", GRAY, "s", lambda i: i.endswith("_stale") and not i.startswith("w4k3")), ("folds, best correction", BLUE, "s", lambda i: i in ("s13_12_h2", "s121_111_kr", "w4k3_h2"))):
            y = sorted([r for r in O if ok(r["item"])], key=lambda r: r["speedup"])
            x.plot([q["speedup"] for q in y], [q["kl"] for q in y], st, color=c, label=l)
            if c != GRAY:
                for q in y:
                    t = lab.get(q["item"].rsplit("_", 1)[0], q["item"].replace("nat", "R="))
                    x.annotate(t, (q["speedup"], q["kl"]), textcoords="offset points", xytext=(-6, -3) if c == BLUE else (6, 4), fontsize=7.5, color=SUB, ha="right" if c == BLUE else "left")
        x.set(yscale="log", xlabel="speedup over native", title=NAME[m])
        x.set_xlim(.8, 2.1)
        x.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, -.17))
    f.suptitle("Frozen test (128 documents) against isolated latency, batch 1, context 512", x=.01, ha="left")
    f.tight_layout()
    save(f, "fig12_pareto")


if __name__ == "__main__":
    F = {k: v for k, v in globals().items() if callable(v) and getattr(v, "__module__", "") == "__main__" and k not in ("load", "ix", "save", "SN")}
    for k in sys.argv[1:] or F:
        try:
            F[k]()
        except FileNotFoundError as e:
            print("skip", k, e)
