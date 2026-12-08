"""corrop-v3 figures as dependency-free SVG (no plotting library in the experiment environments).

  pareto  : per model, sequential rounds (latency proxy) vs mean KL (log) of every fresh-test static item;
            series = selected-depth path / Jacobi schedule / correction operator (hollow = v2 operator)
  latency : per model, measured H200 bf16 recurrent-core latency (B, ctx chosen) vs fresh-test mean KL of the same item

python analysis/corrop_v3_figures.py --policy results/corrop_v3/V5/policy_fresh_test.json \
   --bench 'results/corrop_v3/V5/bench_*.json' --outdir figures/corrop_v3
"""
import argparse
import glob
import json
import math
import os

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True)
ap.add_argument("--bench", default="")
ap.add_argument("--B", type=int, default=1)
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--outdir", required=True)
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)
POL = json.load(open(args.policy))["models"]
SER = [("path", "selected-depth path", "#257de0"), ("jac", "Jacobi schedule", "#f47230"),
       ("op", "correction operator", "#00b894")]
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"
TITLE = {"ouro14t": "Ouro-1.4B-T (D=4)", "ouro26t": "Ouro-2.6B-T (D=4)", "huginn": "Huginn-3.5B (D=32)",
         "dory": "Dory (D=4)"}


def kind(item):
    s, m = item.split("|", 1)
    if m == "path":
        return "path", False
    if m == "jac":
        return "jac", False
    return "op", "binned4_geom" in m  # v2 operator (anchor / binned4 geom) drawn hollow


def panel(x0, y0, w, h, pts, xlab, title, xlog=False):
    """pts: [(x, y, series, hollow, label_or_None)] ; y is log10-scaled KL."""
    o = []
    pts = [p for p in pts if p[1] > 0 and p[0] > 0]
    if not pts:
        return ""
    xs = [math.log10(p[0]) if xlog else p[0] for p in pts]
    ys = [math.log10(p[1]) for p in pts]
    xa, xb = min(xs), max(xs)
    pad = (xb - xa) * 0.08 or 0.5
    xa, xb = xa - pad, xb + pad
    ya, yb = math.floor(min(ys)), math.ceil(max(ys))
    L, R, T, Bm = 56, 12, 28, 40
    pw, ph = w - L - R, h - T - Bm
    fx = lambda v: x0 + L + (v - xa) / (xb - xa) * pw  # noqa: E731
    fy = lambda v: y0 + T + (yb - v) / (yb - ya) * ph  # noqa: E731
    o.append(f'<text x="{x0 + L}" y="{y0 + 16}" font-size="13" font-weight="600" fill="{TXT}">{title}</text>')
    for e in range(ya, yb + 1):
        yy = fy(e)
        o.append(f'<line x1="{x0 + L}" x2="{x0 + L + pw}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        o.append(f'<text x="{x0 + L - 6}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="{TXT2}">1e{e}</text>')
    if xlog:
        ticks = [v for v in (1, 2, 5, 10, 20, 50, 100, 200) if xa <= math.log10(v) <= xb]
        tk = [(math.log10(v), str(v)) for v in ticks]
    else:
        step = 1 if xb - xa <= 8 else 4
        tk = [(v, str(v)) for v in range(math.ceil(xa), math.floor(xb) + 1) if v % step == 0]
    for v, s in tk:
        o.append(f'<text x="{fx(v):.1f}" y="{y0 + T + ph + 14}" font-size="10" text-anchor="middle" fill="{TXT2}">{s}</text>')
    o.append(f'<line x1="{x0 + L}" x2="{x0 + L + pw}" y1="{y0 + T + ph}" y2="{y0 + T + ph}" stroke="{TXT2}" stroke-width="1"/>')
    o.append(f'<text x="{x0 + L + pw / 2}" y="{y0 + h - 8}" font-size="11" text-anchor="middle" fill="{TXT2}">{xlab}</text>')
    o.append(f'<text x="{x0 + 14}" y="{y0 + T + ph / 2}" font-size="11" text-anchor="middle" fill="{TXT2}" '
             f'transform="rotate(-90 {x0 + 14} {y0 + T + ph / 2})">mean KL vs native</text>')
    col = {k: c for k, _, c in SER}
    for (x, y, s, hol, lab), xv, yv in zip(pts, xs, ys):
        cx, cy = fx(xv), fy(yv)
        fill = "none" if hol else col[s]
        o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{fill}" stroke="{col[s]}" stroke-width="2">'
                 f'<title>{lab or ""} rounds/latency {x:.3g}, KL {y:.2e}</title></circle>')
        if lab:
            if s == "path":  # paths sit left of their round cluster: label to the left
                o.append(f'<text x="{cx - 8:.1f}" y="{cy + 4:.1f}" font-size="10" text-anchor="end" fill="{TXT}">{lab}</text>')
            else:
                o.append(f'<text x="{cx + 8:.1f}" y="{cy + 4:.1f}" font-size="10" fill="{TXT}">{lab}</text>')
    return "\n".join(o)


def legend(x, y):
    o = []
    for j, (k, name, c) in enumerate(SER):
        o.append(f'<circle cx="{x + j * 190 + 6}" cy="{y}" r="4.5" fill="{c}" stroke="{c}" stroke-width="2"/>')
        o.append(f'<text x="{x + j * 190 + 16}" y="{y + 4}" font-size="11" fill="{TXT}">{name}</text>')
    o.append(f'<circle cx="{x + 3 * 190 + 6}" cy="{y}" r="4.5" fill="none" stroke="{SER[2][2]}" stroke-width="2"/>')
    o.append(f'<text x="{x + 3 * 190 + 16}" y="{y + 4}" font-size="11" fill="{TXT}">v2 operator (hollow)</text>')
    return "\n".join(o)


def svg(parts, W, H, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'font-family="system-ui, sans-serif"><rect width="{W}" height="{H}" fill="#ffffff"/>'
            f'<text x="16" y="22" font-size="15" font-weight="600" fill="{TXT}">{title}</text>' + "\n".join(parts) + "</svg>")


LABEL = {"ouro14t": {"s13_12|v3:ret_a_lin_urxp", "p023|path"}, "ouro26t": {"s13_12|v3:ret_a_lin_urxp", "p013|path"},
         "huginn": {"suf8|path", "suf12|path", "suf16|path"}, "dory": {"p23|path", "p123|path"}}
JIT = {"path": -0.12, "jac": 0.0, "op": 0.12}  # horizontal offset (in rounds) so discrete-round series do not overlap
models = [m for m in ("ouro14t", "ouro26t", "huginn", "dory") if m in POL]
PW, PH = 440, 300
parts = [legend(16, 44)]
for j, m in enumerate(models):
    pts = []
    for it, e in POL[m]["items"].items():
        if e.get("adaptive"):
            continue
        s, hol = kind(it)
        dx = JIT[s] * (4 if m == "huginn" else 1)
        pts.append((e["rounds"] + dx, e["kl_mean"], s, hol,
                    it.replace("|path", "").replace("v3:", "") if it in LABEL[m] else None))
    parts.append(panel(16 + (j % 2) * PW, 60 + (j // 2) * PH, PW, PH, pts, "sequential rounds (latency proxy)", TITLE[m]))
open(f"{args.outdir}/pareto_rounds_kl_test.svg", "w").write(
    svg(parts, 2 * PW + 32, 60 + 2 * PH + 10, "corrop-v3 fresh test: rounds vs mean KL (static items)"))
print("wrote", f"{args.outdir}/pareto_rounds_kl_test.svg")

if args.bench:
    BEN = {}
    for f in glob.glob(args.bench):
        b = json.load(open(f))
        if "rows" not in b or "model" not in b:  # e.g. bench_summary.json
            continue
        for row in b["rows"]:
            if row.get("B") == args.B and row.get("ctx") == args.ctx and "sched" in row:
                BEN[b["model"]] = row
    parts = [legend(16, 44)]
    for j, m in enumerate([m for m in models if m in BEN]):
        row = BEN[m]
        pts = []
        for it, e in POL[m]["items"].items():
            s_, meth = it.split("|", 1)
            kern = "path" if meth == "path" else ("jac" if meth == "jac" else
                                                   ("ret" if "ret_" in meth else "linb"))
            key = f"{s_}|{kern}"
            if key not in row["sched"] or "graph" not in row["sched"][key] or e.get("adaptive"):
                continue
            s, hol = kind(it)
            pts.append((row["sched"][key]["graph"]["med"], e["kl_mean"], s, hol,
                        it.replace("|path", "").replace("v3:", "") if it in LABEL[m] else None))
        nat = row["seq_graph"]["med"]
        parts.append(panel(16 + (j % 2) * PW, 60 + (j // 2) * PH, PW, PH, pts,
                           f"H200 bf16 core latency ms (B={args.B}, ctx={args.ctx}; native {nat:.2f} ms)", TITLE[m]))
    open(f"{args.outdir}/latency_kl_B{args.B}_ctx{args.ctx}.svg", "w").write(
        svg(parts, 2 * PW + 32, 60 + 2 * PH + 10, "corrop-v3: measured core latency vs fresh-test mean KL"))
    print("wrote", f"{args.outdir}/latency_kl_B{args.B}_ctx{args.ctx}.svg")
