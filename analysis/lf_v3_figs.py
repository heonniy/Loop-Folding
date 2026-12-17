"""lf_v3 figures (static PNG, light surface) from the aggregate JSON files in analysis/lf_v3/.
python analysis/lf_v3_figs.py --dir analysis/lf_v3 --bench $LF_RAW/lf_v3/bench"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="analysis/lf_v3")
ap.add_argument("--bench", default="")
a = ap.parse_args()
OUT = f"{a.dir}/figs"
os.makedirs(OUT, exist_ok=True)
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # categorical, fixed order
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False})
MODELS = ["huginn", "ouro14t", "ouro26t", "dory"]
PRIMARY = {"huginn": [31] * 32, "ouro14t": [0, 3, 3, 3], "ouro26t": [0, 3, 3, 3], "dory": [3, 3, 3, 3]}


def load(name):
    p = f"{a.dir}/{name}.json"
    return json.load(open(p)) if os.path.exists(p) else []


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# F1: quality vs backbone evaluations, physical primary map vs full KV (dev, nat panel), cold arm
k1 = [r for r in load("k1_dev") if r["arm"] == "jac" and r["prefill"] == "mapseq"]
if k1:
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, m in zip(axs, MODELS):
        D = len(PRIMARY[m])
        for k, (lab, mp) in enumerate((("primary map (V3, physical)", PRIMARY[m]), ("full KV", list(range(D))))):
            pts = sorted({(r["F_per_tok"], r["kl"]) for r in k1 if r["model"] == m and r["set"] == "nat_dev" and r["map"] == mp})
            if not pts:
                continue
            best = {}
            for f, kl in pts:
                best[f] = min(best.get(f, 9e9), kl)
            xs = sorted(best)
            ax.plot(xs, [best[x] for x in xs], "-o", color=S[k], label=lab)
        ax.set_yscale("log")
        ax.set_title(m, color=TXT)
        ax.set_xlabel("backbone evaluations / token")
    axs[0].set_ylabel("KL vs native full (nat dev)")
    axs[0].legend(loc="lower left")
    save(fig, "k1_quality_vs_evals")

# F2: C1 / C4 arms on one schedule per model (dev, both panels averaged by tokens)
c1 = load("c1_dev")
if c1:
    pick = {"huginn": "c1_huginn_w8k2", "ouro14t": "c1_ouro14t_s13_12", "ouro26t": "c1_ouro26t_s13_12", "dory": "c1_dory_w4k2"}
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, m in zip(axs, MODELS):
        rr = [r for r in c1 if r["model"] == m and r["tag"].startswith(pick[m]) and r["done"]]
        agg = {}
        for r in rr:
            s = agg.setdefault(r["arm"], [0.0, 0])
            s[0] += r["kl"] * r["tokens"]
            s[1] += r["tokens"]
        arms = sorted(agg, key=lambda x: agg[x][0] / agg[x][1])
        ax.barh(range(len(arms)), [agg[x][0] / agg[x][1] for x in arms], color=S[0], height=0.6)
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels(arms)
        ax.set_xscale("log")
        ax.invert_yaxis()
        ax.set_title(pick[m][3:], color=TXT)
        ax.set_xlabel("KL vs native full (dev)")
        ax.grid(axis="y", visible=False)
    save(fig, "c1_arms")

# F3: C2 span ceilings
c2 = load("c2_ceiling")
if c2:
    rows = []
    for k, v in c2.items():
        s = v["summary"]
        rows.append((k.split("/")[-1][3:], s.get("eta_cur/ALL", 0), s.get("eta_prev/ALL", 0), s.get("eta_all/ALL", 0), s.get("eta_rand/ALL", 0), s.get("rho/ALL", 0)))
    rows.sort()
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(rows)), 3.4))
    w = 0.2
    labs = ["this round's responses", "+ previous round", "+ lane input differences", "random span (same dim.)"]
    for i, lab in enumerate(labs):
        ax.bar([x + (i - 1.5) * w for x in range(len(rows))], [r[1 + i] for r in rows], width=w * 0.9, color=S[i], label=lab)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], rotation=60, ha="right")
    ax.set_ylabel("explainable fraction of the\nneeded correction (median)")
    ax.legend(ncol=2, loc="upper left")
    ax.set_ylim(0, max(0.25, max(r[3] for r in rows) * 1.3))
    save(fig, "c2_span_ceiling")

# F4 / F5: latency and memory surfaces
bench = []
if a.bench:
    for f in sorted(glob.glob(f"{a.bench}/s0_*.json")):
        bench += json.load(open(f))
if bench:
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.4))
    for ax, m in zip(axs, MODELS):
        R = [r for r in bench if r["model"] == m and not r.get("oom")]
        if not R:
            continue
        cmax = max(r["ctx"] for r in R)
        items = [("nat", "native"), (None, "V2 fold (logical, full KV)"), ("seqt", "sequential, physical + S2"),
                 (None, "fold, physical + S2 + S3 (pruned)"), (None, "fold, physical, gather (S1 only)")]
        v2 = next((r["item"] for r in R if r["item"].startswith("v2")), None)
        pr = next((r["item"] for r in R if r["kind"] == "pruned"), None)
        ga = next((r["item"] for r in R if r["impl"] == "gather"), None)
        names = ["nat", v2, "seqt", pr, ga]
        for k, (it, (_, lab)) in enumerate(zip(names, items)):
            pts = sorted((r["B"], r["ms"]) for r in R if r["item"] == it and r["ctx"] == cmax)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=S[k], label=lab)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"{m}, context {cmax}", color=TXT)
        ax.set_xlabel("batch")
    axs[0].set_ylabel("whole-token latency (ms)")
    axs[0].legend(loc="upper left", fontsize=7)
    save(fig, "s0_latency_vs_batch")
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.2))
    for ax, m in zip(axs, MODELS):
        R = [r for r in bench if r["model"] == m and not r.get("oom") and r["B"] == 8]
        if not R:
            continue
        cmax = max(r["ctx"] for r in R)
        kinds = [("native", "nat"), ("V2 logical", next((r["item"] for r in R if r["item"].startswith("v2")), None)),
                 ("V3 physical", "seqt")]
        vals = [next((r["kv_bytes"] / 2 ** 30 for r in R if r["item"] == it and r["ctx"] == cmax), 0) for _, it in kinds]
        ax.bar(range(3), vals, color=S[0], width=0.6)
        for x, v in enumerate(vals):
            ax.text(x, v, f"{v:.1f}", ha="center", va="bottom", color=TXT, fontsize=8)
        ax.set_xticks(range(3))
        ax.set_xticklabels([k for k, _ in kinds])
        ax.set_title(f"{m}, B=8, context {cmax}", color=TXT)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("allocated KV (GiB)")
    save(fig, "s1_kv_memory")


# F6: integrated frontier on the fresh test: quality (nat_test KL vs native full) vs measured whole-token latency.
# Latency cell per model (all methods fit): Huginn B8 ctx3072, Ouro B8 ctx4096, Dory B8 ctx4096 (exclusive H200, CUDA graph).
test = load("test")
if test and a.bench:
    B = []
    for f in glob.glob(f"{a.bench}/s0*_*.json") + glob.glob(f"{a.bench}/s1_*.json"):
        if "/s0k" in f:
            continue
        B += [r for r in json.load(open(f)) if not r.get("oom")]
    CELL = {"huginn": (8, 3072), "ouro14t": (8, 4096), "ouro26t": (8, 4096), "dory": (8, 4096)}
    # test job/arm -> (bench item, family label); family decides color, fixed order
    FAM = [("v2", "V2 logical fold (full KV)"), ("seq", "V3 same-map sequential"),
           ("fold", "V3 fold, pruned (cold Jacobi)"), ("corr", "V3 fold + deployable correction"), ("p3", "Ouro P=3 reference map")]
    MAPB = {"huginn": {("seq", "jac"): ("seqt", "seq"), ("p8", "jac"): ("p8", "fold"), ("p8", "lx"): ("p8", "corr"),
                       ("p16", "jac"): ("w4k2p", "fold"), ("w8k2pfs", "pfs"): ("w8k2pfsp", "corr"),
                       ("v2w8k2", "jac"): ("v2w8k2", "v2"), ("v2w4k2", "jac"): ("w4k2l", "v2")},
            "dory": {("seq", "jac"): ("seqt", "seq"), ("w4k2", "jac"): ("w4k2p", "fold"), ("w4k1", "jac"): ("w4k1p", "fold"),
                     ("v2w4k2", "jac"): ("v2w4k2", "v2")}}
    for m in ("ouro14t", "ouro26t"):
        MAPB[m] = {("seq", "jac"): ("seqt", "seq"), ("s13_12", "jac"): ("s13_12p", "fold"), ("v2s13_12", "h2"): ("v2s13_12", "v2"),
                   ("v2s13_12", "jac"): ("v2s13_12", "v2"), ("seqP3", "jac"): ("seqP3t", "p3")}
    LBL = {"seq": "seq", "p8": "p8", "p16": "p16", "w8k2pfs": "p8+pfs", "v2w8k2": "V2 w8k2", "v2w4k2": "V2 w4k2", "w4k2": "w4k2",
           "w4k1": "w4k1", "s13_12": "s13_12", "v2s13_12": "V2 s13_12", "seqP3": "P=3 seq"}
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.2), gridspec_kw={"wspace": 0.32})
    for ax, m in zip(axs, MODELS):
        bs, cx = CELL[m]
        lat = {}
        for r in B:
            if r["model"] == m and r["B"] == bs and r["ctx"] == cx:
                lat[r["item"]] = r["ms"]
        rows = [r for r in test if r["model"] == m and r["set"] == "nat_test"]
        used = set()
        xs = []
        for r in rows:
            job = r["tag"].split("_", 2)[2].rsplit("_", 1)[0]
            k = MAPB[m].get((job, r["arm"]))
            if not k or k[0] not in lat:
                continue
            fi = [f for f, _ in FAM].index(k[1])
            ax.scatter(lat[k[0]], r["kl"], s=46, color=S[fi], edgecolor="white", linewidth=1.5, zorder=3,
                       label=FAM[fi][1] if k[1] not in used else None)
            used.add(k[1])
            xs.append(lat[k[0]])
            name = LBL.get(job, job) + ("" if r["arm"] in ("jac",) else f" {r['arm']}")
            off = {"p8": (8, 7), "p8 lx": (8, -13), "p8+pfs pfs": (8, -3), "s13_12": (6, -9), "seq": (6, -11) if m == "dory" else (6, 2),
                   "V2 s13_12": (-6, -10), "V2 s13_12 h2": (-6, 4),
                   "V2 w8k2": (-6, 4), "V2 w4k2": (6, 5)}.get(name, (6, 3))
            ax.annotate(name.replace("p8+pfs pfs", "p8 + pfs"), (lat[k[0]], r["kl"]), textcoords="offset points", xytext=off,
                        fontsize=7.5, color=TXT2, ha="right" if off[0] < 0 else "left")
        if "nat" in lat:
            nat = lat["nat"]
            ax.axvline(nat, color=TXT2, linewidth=1, linestyle=(0, (3, 3)))
            xs.append(nat)
            ax.annotate("native (reference)", (nat, 0.0), xycoords=("data", "axes fraction"), xytext=(4, 4),
                        textcoords="offset points", fontsize=7.5, color=TXT2, ha="left", va="bottom")
        ax.set_yscale("log")
        ax.set_xlim(0, max(xs) * 1.3 if xs else None)
        ax.set_title(f"{m}  (B{bs}, ctx {cx})", color=TXT)
        ax.set_xlabel("whole-token latency (ms)")
    axs[0].set_ylabel("KL vs native full (fresh test, nat)")
    h, l = [], []
    for ax in axs:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.06))
    save(fig, "t_frontier")
