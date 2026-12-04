"""E0-2 aggregate: sequential-bottleneck / headroom table + figure.

Inputs (LF_RAW/e02): {model}.json (decode, share, group), {model}_group*.json (group reruns),
results/category0/e02_nsys_{model}.json (timeline analysis).
Outputs: results/category0/e02_headroom.json, figures/e02_headroom.png

PYTHONPATH=~/lf_tools/pylib python analysis/e02_report.py
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
ROOT = os.path.join(os.path.dirname(__file__), "..")
HBM_TBPS = 4.8  # H200 HBM3e peak
# bf16 bytes of the weights touched once per recurrent loop (from safetensors headers; Huginn ckpt is fp32 -> /2)
LOOP_WEIGHT_GB = {"ouro14t": 2.467, "ouro26t": 4.933, "huginn": (6.326 + 0.223) / 2, "dory": None}
MODELS_ORDER = ["ouro14t", "ouro26t", "huginn", "dory"]

out = {}
for m in MODELS_ORDER:
    main = json.load(open(f"{RAW}/e02/{m}.json"))
    groups = list(main.get("group", []))
    for f in sorted(glob.glob(f"{RAW}/e02/{m}_group*.json")):
        for r in json.load(open(f)).get("group", []):
            groups = [g for g in groups if (g["B"], g["ctx"], g["W"]) != (r["B"], r["ctx"], r["W"])] + [r]
    D = MODELS[m].d_ref
    dec = {(r["B"], r["ctx"], r["depth"]): r for r in main["decode"]}
    # graph-mode recurrent share from the linear depth fit T(d) = a + d*c (D and D/2)
    fits = []
    for (B, ctx, d), r in dec.items():
        if d != D or (B, ctx, D // 2) not in dec:
            continue
        t1, t2 = r["graph"]["tpot_ms_median"], dec[(B, ctx, D // 2)]["graph"]["tpot_ms_median"]
        c = (t1 - t2) / (D - D // 2)
        a = t1 - D * c
        fits.append({"B": B, "ctx": ctx, "per_loop_ms": c, "nonloop_ms": a, "recurrent_share_graph": D * c / t1,
                     "tpot_graph_ms": t1, "tpot_eager_ms": r["eager"]["tpot_ms_median"],
                     "eager_over_graph": r["eager"]["tpot_ms_median"] / t1})
    share_eager = [r["recurrent_share"] for r in main["share"]]
    lw = LOOP_WEIGHT_GB.get(m)
    roof = lw / HBM_TBPS if lw else None  # ms per loop if weight-bandwidth bound
    for f_ in fits:
        f_["hbm_roofline_loop_ms"] = roof
        f_["frac_of_hbm_roofline"] = roof / f_["per_loop_ms"] if roof else None
    nsys_p = f"{ROOT}/results/category0/e02_nsys_{m}.json"
    nsys = json.load(open(nsys_p)) if os.path.exists(nsys_p) else []
    out[m] = {"d_ref": D, "fits": fits, "recurrent_share_eager_events": [min(share_eager), max(share_eager)],
              "group": sorted(groups, key=lambda g: (g["ctx"], g["B"], g["W"])), "skipped": main["skipped"],
              "nsys": [{k: n[k] for k in ("range", "kernels_per_step", "per_step_span_ms", "idle_frac",
                                         "kernel_dur_median_us", "frac_kernels_under_10us", "class_time_frac")}
                       for n in nsys]}

os.makedirs(f"{ROOT}/results/category0", exist_ok=True)
json.dump(out, open(f"{ROOT}/results/category0/e02_headroom.json", "w"), indent=1)

for m, o in out.items():
    print(f"== {m} (D={o['d_ref']}) eager-event share {o['recurrent_share_eager_events']}")
    for f_ in sorted(o["fits"], key=lambda x: (x["ctx"], x["B"])):
        print(f"  B{f_['B']:3d} c{f_['ctx']:5d} tpot {f_['tpot_graph_ms']:6.2f}ms loop {f_['per_loop_ms']:6.2f}ms "
              f"share {f_['recurrent_share_graph']:.3f} eager/graph {f_['eager_over_graph']:.2f} "
              f"roof% {100 * f_['frac_of_hbm_roofline'] if f_['frac_of_hbm_roofline'] else float('nan'):5.1f}")
    for g in o["group"]:
        print(f"  grp B{g['B']:3d} c{g['ctx']:5d} W{g['W']} graph ratio {g['graph_ratio']:.2f} "
              f"(reqbatch {g.get('graph_T_reqbatch_ms', '-')}) err {g['max_rel_err_grouped']:.3f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit(0)
NAMES = {"ouro14t": "Ouro-1.4B-Thinking (D=4)", "ouro26t": "Ouro-2.6B-Thinking (D=4)", "huginn": "Huginn-0125 (D=32)",
         "dory": "Dory-4B (D=4)"}
COL = {1: "#1f77b4", 4: "#2ca02c", 16: "#d62728"}
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, m in zip(axes, MODELS_ORDER):
    o = out[m]
    Ws = sorted({g["W"] for g in o["group"]})
    ax.set_title(NAMES[m], fontsize=10)
    if not Ws:
        ax.text(.5, .5, "grouped diagnostic\nnot measured", ha="center", va="center", transform=ax.transAxes)
        continue
    ax.plot(Ws, Ws, "k:", lw=1, label="ideal (=W)")
    for B in (1, 4, 16):
        for ctx, ls in ((512, "--"), (2048, "-")):
            pts = [(g["W"], g["graph_ratio"]) for g in o["group"] if g["B"] == B and g["ctx"] == ctx]
            if pts:
                ax.plot(*zip(*pts), ls, marker="o", color=COL[B], ms=4,
                        label=f"B={B} ctx={ctx}" if m == "ouro14t" else None)
    ax.set_title(NAMES[m], fontsize=10)
    ax.set_xlabel("W (depth slots folded into one step)")
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xticks(Ws); ax.set_xticklabels(Ws); ax.set_yticks([1, 2, 4, 8]); ax.set_yticklabels([1, 2, 4, 8])
    ax.grid(alpha=.3)
    best = max(o["fits"], key=lambda x: (x["B"] == 1, x["ctx"] == 2048))
    ax.text(0.03, 0.97, f"recurrent share {best['recurrent_share_graph']:.2f}\n"
                        f"loop {best['per_loop_ms']:.1f} ms (B=1)", transform=ax.transAxes, va="top", fontsize=8)
axes[0].set_ylabel("T(W serial loops) / T(1 grouped call)\n[CUDA graph]")
axes[0].legend(fontsize=7, loc="lower right")
fig.suptitle("E0-2  Folding headroom: W consecutive recurrent loops as one batched call (H200, bf16)", fontsize=11)
fig.tight_layout()
os.makedirs(f"{ROOT}/figures", exist_ok=True)
fig.savefig(f"{ROOT}/figures/e02_headroom.png", dpi=140)
print("wrote figures/e02_headroom.png")
