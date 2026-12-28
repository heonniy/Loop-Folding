"""Figure 1 (recovery of injected errors) from analysis/lf_v15/fig1.csv -> figures/lf_v15/fig1_{main,dory}.svg. No plotting library needed.  python analysis/lf_v15_fig1.py"""
import csv, math, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); rows = list(csv.DictReader(open(R + "/analysis/lf_v15/fig1.csv")))
for r in rows:
    for k in ("x", "median", "lo", "hi"): r[k] = float(r[k])
INK, SUB, GRID = "#191919", "#666666", "#e4e4e4"; W, H, L, T, PW, PH, GAP = 1180, 430, 70, 92, 290, 250, 88


def fig(models, fn, title):
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif"><rect width="{W}" height="{H}" fill="#ffffff"/>', f'<text x="{L}" y="26" font-size="16" font-weight="600" fill="{INK}">{title}</text>']
    x0 = L
    for m, (nm, c) in models.items(): o.append(f'<circle cx="{x0 + 5}" cy="47" r="4.5" fill="{c}"/><text x="{x0 + 15}" y="51" font-size="12.5" fill="{INK}">{nm}</text>'); x0 += 30 + 7.4 * len(nm)
    for pi, (p, head, xl) in enumerate((("a", "(a) One loop later, middle depth", "injected error, % of the state norm"), ("b", "(b) Same position and size, two directions", "direction of the error"), ("c", "(c) 10 % random error, last state", "loops left after the injection"))):
        X, S = L + pi * (PW + GAP), [r for r in rows if r["panel"] == p and r["model"] in models and (p != "a" or .001 <= r["x"] <= 1)]
        lo = math.floor(math.log10(min(r["lo"] for r in S) * .97)); hi = math.ceil(math.log10(max(r["hi"] for r in S)) * 1.0001); hi = max(hi, 0)
        if hi - lo <= 2: ymin, ymax = min(r["lo"] for r in S) / 1.25, max(max(r["hi"] for r in S), 1) * 1.25; tk = [t for t in (.01, .02, .05, .1, .2, .5, 1, 2, 5) if ymin <= t <= ymax]
        else: ymin, ymax = 10 ** lo, max(max(r["hi"] for r in S), 1) * 1.6; tk = [10 ** e for e in range(lo, 1)]
        fy = lambda v: T + PH * (1 - math.log(v / ymin) / math.log(ymax / ymin))  # noqa: E731
        xs = sorted({r["x"] for r in S}); mxl = max(xs)
        if p == "a": fx = lambda r: X + 12 + (PW - 24) * (math.log10(r["x"]) + 3) / 3; xt = [(f"{100 * v:g}", fx(dict(x=v))) for v in xs]  # noqa: E731
        elif p == "b": fx = lambda r: X + PW * (.27 if r["series"].startswith("copy") else .73); xt = [("copy prediction error", X + PW * .27), ("random, same norm", X + PW * .73)]  # noqa: E731
        else: fx = lambda r: X + 12 + (PW - 24) * math.log2(r["x"]) / max(1, math.log2(mxl)); xt = [(f"{v:g}", fx(dict(x=v))) for v in xs if v not in (3, 28, 31, 24)] + ([("31", fx(dict(x=31)))] if 31 in xs else [("3", fx(dict(x=3)))])  # noqa: E731
        o.append(f'<text x="{X - 34}" y="{T - 16}" font-size="13" font-weight="600" fill="{INK}">{head}</text>')
        for t in tk: o.append(f'<line x1="{X}" x2="{X + PW}" y1="{fy(t):.1f}" y2="{fy(t):.1f}" stroke="{GRID}"/><text x="{X - 7}" y="{fy(t) + 4:.1f}" font-size="11" text-anchor="end" fill="{SUB}">{t:g}</text>')
        o.append(f'<line x1="{X}" x2="{X + PW}" y1="{fy(1):.1f}" y2="{fy(1):.1f}" stroke="{SUB}" stroke-width="1.5" stroke-dasharray="6 4"/><text x="{X + (PW if p == "c" else 2)}" y="{fy(1) + (15 if p == "a" else -6):.1f}" font-size="11" text-anchor="{"end" if p == "c" else "start"}" fill="{SUB}">1 = no recovery</text>')
        for s, x in xt: o.append(f'<text x="{x:.1f}" y="{T + PH + 18}" font-size="11" text-anchor="middle" fill="{SUB}">{s}</text>')
        o.append(f'<text x="{X + PW / 2}" y="{T + PH + 38}" font-size="12" text-anchor="middle" fill="{SUB}">{xl}</text>')
        for mi, (m, (nm, c)) in enumerate(models.items()):
            q = sorted((r for r in S if r["model"] == m), key=fx); dx = (mi - (len(models) - 1) / 2) * 5 if p == "b" else (mi - 1) * 6 if p == "c" and len(models) > 1 else 0
            o.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" points="{" ".join(f"{fx(r) + dx:.1f},{fy(r[chr(109) + "edian"]):.1f}" for r in q)}"/>')
            for r in q:
                x, y = fx(r) + dx, fy(r["median"]); init = p == "c" and int(r["anchor"]) == 0
                o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{fy(r["lo"]):.1f}" y2="{fy(r["hi"]):.1f}" stroke="{c}" stroke-width="2"/><circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{"#ffffff" if init else c}" stroke="{c if init else "#ffffff"}" stroke-width="2"/>')
    o.append(f'<text x="{L}" y="{H - 14}" font-size="11.5" fill="{SUB}">y: size of the remaining error / size of the injected error (log scale). Medians, 95 % intervals over 200 problems, FP32, fixed prefix and K/V. Open circle: injected into the initial state.</text></svg>'); open(f"{R}/figures/lf_v15/{fn}.svg", "w").write("\n".join(o))


fig(dict(ouro14t=("Ouro 1.4B Thinking (D4)", "#257de0"), ouro26t=("Ouro 2.6B Thinking (D4)", "#f47230"), huginn=("Huginn 3.5B (D32)", "#00b894")), "fig1_main", "How much of an injected state error is left")
fig(dict(dory=("Dory 1.0 4B (D4), coordinates 1239 and 1939 left out", "#257de0")), "fig1_dory", "Dory: how much of an injected state error is left")
