"""corrop-v4 figures as dependency-free SVG.

  cache_pareto_<model>.svg : sequential rounds vs mean replay KL (own committed cache) per item and KV policy
                             (filled = last-only / shared, hollow = full per-loop KV)
  latency_kl_B<B>_ctx<ctx>.svg : measured H200 BF16 total decode latency (prelude+body+coda+head) vs test replay KL
  ouro_intervals.svg      : replay KL by generated-token interval (Ouro gate items)
  b1_energy.svg           : Huginn B1 oracle explained energy of T by candidate group (late small-m) and the
                            deployable held-out error (offline vector metric)

python analysis/corrop_v4_figures.py --replay huginn=results/corrop_v4/C/c4_huginn_test.json,... \
   --bench 'results/corrop_v4/C/bench_*.json' --b1 results/corrop_v4/B/b1_pilot_policydev.json --outdir figures/corrop_v4
"""
import argparse
import glob
import json
import math
import os

ap = argparse.ArgumentParser()
ap.add_argument("--replay", required=True, help="model=report.json[,model=...]")
ap.add_argument("--bench", default="")
ap.add_argument("--b1", default="")
ap.add_argument("--B", type=int, default=1)
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--outdir", required=True)
ap.add_argument("--metric", default="kl", choices=["kl", "mm", "kl_p95"],
                help="y metric for the rounds / latency panels (mean KL is spike-dominated on Huginn test)")
ap.add_argument("--suffix", default="", help="output filename suffix")
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)
REP = {}
for part in args.replay.split(","):
    m, p = part.split("=", 1)
    REP.setdefault(m, {}).update(json.load(open(p))["cells"])
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"
COL = {"path": "#257de0", "jac": "#f47230", "op": "#00b894", "nat": "#7a7a7a"}
NAME = {"path": "selected-depth / suffix path", "jac": "Jacobi schedule (+tail)", "op": "fitted operator", "nat": "native depth"}
TITLE = {"ouro14t": "Ouro-1.4B-T (D=4)", "ouro26t": "Ouro-2.6B-T (D=4)", "huginn": "Huginn-3.5B (D=32)", "dory": "Dory (D=4)"}


def parse(cell):
    p = cell.split("|")
    return (p[0], "nat", p[1]) if len(p) == 2 else tuple(p)


def kind(cell):
    it, meth, pol = parse(cell)
    if it in ("native", "nat"):
        return "nat"
    return "path" if meth == "path" else ("jac" if meth == "jac" else "op")


def svg(parts, W, H, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'font-family="system-ui, sans-serif"><rect width="{W}" height="{H}" fill="#ffffff"/>'
            f'<text x="16" y="22" font-size="15" font-weight="600" fill="{TXT}">{title}</text>' + "\n".join(parts) + "</svg>")


def legend(x, y, kinds, hollow_note):
    o = []
    for j, k in enumerate(kinds):
        o.append(f'<circle cx="{x + j * 200 + 6}" cy="{y}" r="4.5" fill="{COL[k]}" stroke="{COL[k]}" stroke-width="2"/>')
        o.append(f'<text x="{x + j * 200 + 16}" y="{y + 4}" font-size="11" fill="{TXT}">{NAME[k]}</text>')
    j = len(kinds)
    if not hollow_note:
        return "\n".join(o)
    o.append(f'<circle cx="{x + j * 200 + 6}" cy="{y}" r="4.5" fill="none" stroke="{TXT2}" stroke-width="2"/>')
    o.append(f'<text x="{x + j * 200 + 16}" y="{y + 4}" font-size="11" fill="{TXT}">{hollow_note}</text>')
    return "\n".join(o)


YLAB = {"kl": "mean KL vs native", "mm": "top-1 mismatch vs native", "kl_p95": "p95 KL vs native"}


def panel(x0, y0, w, h, pts, xlab, title, ylab=None):
    ylab = ylab or YLAB[args.metric]
    """pts: [(x, y, kind, hollow, label)]; y log10"""
    o = []
    pts = [p for p in pts if p[1] and p[1] > 0 and p[0] and p[0] > 0]
    if not pts:
        return ""
    xs = [p[0] for p in pts]
    ys = [math.log10(p[1]) for p in pts]
    xa, xb = min(xs), max(xs)
    pad = (xb - xa) * 0.08 or 0.5
    xa, xb = xa - pad, xb + pad
    ya, yb = math.floor(min(ys)), math.ceil(max(ys))
    if yb == ya:
        yb += 1
    L, R, T, Bm = 56, 12, 28, 40
    pw, ph = w - L - R, h - T - Bm
    fx = lambda v: x0 + L + (v - xa) / (xb - xa) * pw  # noqa: E731
    fy = lambda v: y0 + T + (yb - v) / (yb - ya) * ph  # noqa: E731
    o.append(f'<text x="{x0 + L}" y="{y0 + 16}" font-size="13" font-weight="600" fill="{TXT}">{title}</text>')
    for e in range(ya, yb + 1):
        yy = fy(e)
        o.append(f'<line x1="{x0 + L}" x2="{x0 + L + pw}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        o.append(f'<text x="{x0 + L - 6}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="{TXT2}">1e{e}</text>')
    span = xb - xa
    step = next(s for s in (0.25, 0.5, 1, 2, 4, 5, 10, 20, 50) if span / s <= 9)
    v = math.ceil(xa / step) * step
    while v <= xb:
        o.append(f'<text x="{fx(v):.1f}" y="{y0 + T + ph + 14}" font-size="10" text-anchor="middle" fill="{TXT2}">{v:g}</text>')
        v += step
    o.append(f'<line x1="{x0 + L}" x2="{x0 + L + pw}" y1="{y0 + T + ph}" y2="{y0 + T + ph}" stroke="{TXT2}" stroke-width="1"/>')
    o.append(f'<text x="{x0 + L + pw / 2}" y="{y0 + h - 8}" font-size="11" text-anchor="middle" fill="{TXT2}">{xlab}</text>')
    o.append(f'<text x="{x0 + 14}" y="{y0 + T + ph / 2}" font-size="11" text-anchor="middle" fill="{TXT2}" '
             f'transform="rotate(-90 {x0 + 14} {y0 + T + ph / 2})">{ylab}</text>')
    for (x, y, k, hol, lab), yv in zip(pts, ys):
        cx, cy = fx(x), fy(yv)
        o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{"none" if hol else COL[k]}" stroke="{COL[k]}" '
                 f'stroke-width="2"><title>{lab} x={x:.3g} KL={y:.2e}</title></circle>')
        if lab and not hol:
            o.append(f'<text x="{cx + 7:.1f}" y="{cy - 5:.1f}" font-size="10" fill="{TXT}">{lab}</text>')
    return "\n".join(o)


PW, PH = 460, 320
# ---------------------------------------------------------------- 1. rounds vs KL under KV policies
for m, cells in REP.items():
    pts = []
    for c, e in cells.items():
        it, meth, pol = parse(c)
        if it == "native" or pol not in ("full", "last") or not e.get(args.metric):
            continue
        if it == "nat" and pol == "full":
            continue
        k = kind(c)
        pts.append((e["rounds"], e[args.metric], k, pol == "full", ("nat" if it == "nat" else it) + ("" if pol == "last" else "")))
    if not pts:
        continue
    note = "full per-loop KV (hollow); filled = last-only KV" if m == "huginn" else "full per-loop KV (hollow)"
    parts = [legend(16, 44, ["path", "jac", "op", "nat"], note),
             panel(16, 60, 2 * PW, PH + 60, pts, "sequential rounds", TITLE.get(m, m))]
    open(f"{args.outdir}/cache_pareto_{m}{args.suffix}.svg", "w").write(svg(parts, 2 * PW + 32, PH + 140,
                                                                f"corrop-v4 own-cache replay: rounds vs {YLAB[args.metric].replace(' vs native', '')} ({m})"))
    print("wrote", f"{args.outdir}/cache_pareto_{m}{args.suffix}.svg")

# ---------------------------------------------------------------- 2. latency vs KL
if args.bench:
    BEN = {}
    for f in sorted(glob.glob(args.bench)):  # several bench files per model are merged (first file wins per item)
        b = json.load(open(f))
        spec = dict(t.split("=", 1) for t in b.get("items", "").split(";") if "=" in t)  # name -> 'body|method'
        for row in b.get("rows", []):
            if row.get("B") == args.B and row.get("ctx") == args.ctx and "items" in row:
                if b["model"] not in BEN:
                    BEN[b["model"]] = dict(row, items={}, _bodies={})
                tgt = BEN[b["model"]]
                for k, v in row["items"].items():
                    if k not in tgt["items"]:
                        tgt["items"][k] = v
                        tgt["_bodies"][k] = spec.get(k, "").split("|")[0]
    parts = [legend(16, 44, ["path", "jac", "op"], "")]
    for j, m in enumerate([m for m in ("ouro14t", "ouro26t", "huginn", "dory") if m in BEN and m in REP]):
        row, cells = BEN[m], REP[m]
        pts = []
        for nm, e in row["items"].items():
            if "total" not in e:
                continue
            meth = e["method"]
            mk = "path" if row["_bodies"].get(nm, "").startswith("@") else meth
            for pol in (("last",) if m == "huginn" else ("full",)):
                key = f"{nm}|{mk}|{pol}"
                if key not in cells:
                    # bench name suffixes: r = v3 ret operator, j = Jacobi, f = fused deferred ^K refresh (cost proxy)
                    key = next((k for k in cells if k.startswith(f"{nm.rstrip('jrf')}|") and k.endswith(f"|{pol}")
                                and (k.split('|')[1] == mk)), None)
                if key and cells[key].get(args.metric):
                    pts.append((e["total"]["graph"]["med"], cells[key][args.metric], kind(key), False, nm))
        nat = row["native_total"]["graph"]["med"]
        parts.append(panel(16 + (j % 2) * PW, 60 + (j // 2) * PH, PW, PH, pts,
                           f"H200 BF16 decode ms, B={args.B} ctx={args.ctx} (native {nat:.2f} ms)", TITLE[m]))
    open(f"{args.outdir}/latency_kl_B{args.B}_ctx{args.ctx}{args.suffix}.svg", "w").write(
        svg(parts, 2 * PW + 32, 60 + 2 * PH + 10, f"corrop-v4: measured total decode latency vs test replay {YLAB[args.metric].replace(' vs native', '')}"))
    print("wrote", f"{args.outdir}/latency_kl_B{args.B}_ctx{args.ctx}{args.suffix}.svg")

# ---------------------------------------------------------------- 3. Ouro KL by token interval
BINS = ["0-16", "16-64", "64-128", "128-256", "256-512"]
oparts, j = [], 0
for m in ("ouro14t", "ouro26t", "dory"):
    if m not in REP:
        continue
    x0, y0 = 16 + (j % 2) * PW, 60 + (j // 2) * PH
    series = [(c, e) for c, e in REP[m].items() if parse(c)[2] == "full" and parse(c)[0] not in ("native", "nat")]
    vals = [e["intervals"][b]["kl"] for _, e in series for b in BINS if b in e.get("intervals", {}) and e["intervals"][b]["kl"] > 0]
    if not vals:
        continue
    ya, yb = math.floor(math.log10(min(vals))), math.ceil(math.log10(max(vals)))
    L, T, pw, ph = 56, 28, PW - 68, PH - 84
    fy = lambda v: y0 + T + (yb - math.log10(v)) / (yb - ya) * ph  # noqa: E731
    fx = lambda i: x0 + L + i / (len(BINS) - 1) * pw  # noqa: E731
    oparts.append(f'<text x="{x0 + L}" y="{y0 + 16}" font-size="13" font-weight="600" fill="{TXT}">{TITLE[m]}</text>')
    for e_ in range(ya, yb + 1):
        yy = y0 + T + (yb - e_) / (yb - ya) * ph
        oparts.append(f'<line x1="{x0 + L}" x2="{x0 + L + pw}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{GRID}"/>')
        oparts.append(f'<text x="{x0 + L - 6}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="{TXT2}">1e{e_}</text>')
    for i, b in enumerate(BINS):
        oparts.append(f'<text x="{fx(i):.1f}" y="{y0 + T + ph + 14}" font-size="10" text-anchor="middle" fill="{TXT2}">{b}</text>')
    oparts.append(f'<text x="{x0 + L + pw / 2}" y="{y0 + T + ph + 32}" font-size="11" text-anchor="middle" fill="{TXT2}">generated-token interval</text>')
    for c, e in series:
        k = kind(c)
        pp = [(fx(i), fy(e["intervals"][b]["kl"])) for i, b in enumerate(BINS)
              if b in e.get("intervals", {}) and e["intervals"][b]["kl"] > 0]
        if len(pp) > 1:
            oparts.append(f'<polyline points="{" ".join(f"{a:.1f},{b_:.1f}" for a, b_ in pp)}" fill="none" '
                          f'stroke="{COL[k]}" stroke-width="2"><title>{c}</title></polyline>')
            oparts.append(f'<text x="{pp[-1][0] + 4:.1f}" y="{pp[-1][1] + 4:.1f}" font-size="9" fill="{TXT}">{c.split("|")[0]}{"+op" if k == "op" else ""}</text>')
    j += 1
if oparts:
    open(f"{args.outdir}/ouro_intervals.svg", "w").write(
        svg([legend(16, 44, ["path", "jac", "op"], "")] + oparts, 2 * PW + 32, 60 + 2 * PH + 10,
            "corrop-v4 test replay (full KV): mean KL by generated-token interval"))
    print("wrote", f"{args.outdir}/ouro_intervals.svg")

# ---------------------------------------------------------------- 4. B1 energy bars
if args.b1:
    r = json.load(open(args.b1))
    LATE = "late_small_m (i>=16, 1e-3<=m<0.1)"
    groups = [("G0", "G0 v3 basis"), ("G0+G1", "+G1 prelude"), ("G0+G2", "+G2 adapter (W_h d)"), ("G0+G3", "+G3 block branches"),
              ("G0+G4", "+G4 history/secant"), ("G0+G5a_coda_prev", "+G5 coda prev"), ("G0+G5b_lm_sketch", "+G5 LM sketch"),
              ("G0+R", "+random (control)"), ("all_nonrandom", "all groups")]
    W, H = 760, 60 + 30 * len(groups) + 40
    o = []
    for i, (g, lab) in enumerate(groups):
        v = r["oracle_energy"][LATE].get(g, {}).get("mean")
        if v is None:
            continue
        y = 60 + 30 * i
        o.append(f'<text x="200" y="{y + 15}" font-size="11" text-anchor="end" fill="{TXT}">{lab}</text>')
        o.append(f'<rect x="210" y="{y + 4}" width="{v * 900:.1f}" height="16" rx="4" fill="{COL["op"] if g == "G0+G2" else COL["path"]}"/>')
        o.append(f'<text x="{216 + v * 900:.1f}" y="{y + 16}" font-size="11" fill="{TXT}">{v:.3f}</text>')
    o.append(f'<text x="16" y="44" font-size="11" fill="{TXT2}">Huginn depths 16-31, 1e-3&lt;=m&lt;0.1: mean fraction of ||T||^2 '
             f'in the span (per-pair optimal coefficients = offline oracle, not a deployable predictor)</text>')
    open(f"{args.outdir}/b1_energy.svg", "w").write(svg(o, W, H, "corrop-v4 B1: oracle explained energy of the transmission T"))
    print("wrote", f"{args.outdir}/b1_energy.svg")
