"""S2b -> S3. python scripts/lf_v10_select.py ties | final     (rules fixed before S2b was read)
Per model and axis the representative is the online, base-width arm P* / H* / K* of S2b with the lowest mean over the two panels of paired dNLL vs B (48 dev
documents); arms within .0005 of it form the tie set: lowest p50(B1) + p50(B8) at ctx 2048, times within 2% are equal; then smallest extra state,
then lowest mean. The alternative = the best remaining arm whose
operator family differs in the changed term (another string), by worst panel. Extra-lane arms (w*) are ranked separately. Declared controls are never eligible.
Combination bits P,H,KV: 0 = the frozen lf_v9 part, 1 = the new representative (x000 = B). c* = the representative shared by all three models (lf_v10_common),
k* = C1: the shared formula with its numeric coefficients (a, b, g, gk, gv, gm) chosen per model by the lowest two-panel mean of wave S2; o* = the shared
representative on top of the OFF state (its control is off, not B). t* = the other architecture's representative copied literally (Huginn -> both Ouro, Ouro 1.4B -> Huginn); both lists are frozen here, before validation."""
import glob, json, os, re, sys
import numpy as np
from loopfold.lf_v10_rig import Arm10
from lf_v10_jobs import AX, B, BM, M, body, refs
S = json.load(open("configs/lf_v10/s2b.json"))["models"]; A = json.load(open("analysis/lf_v10/s2b.json")); RAW = os.environ["LF_RAW"]
CTL = {"Pkv0", "Hla12n", "Hrn6", "w0", "wHsh"}; IX = {"P": 2, "H": 1, "K": 3}; D = dict(ouro14t=4, ouro26t=4, huginn=32); T = .0005; ties, pick = {}, {}
fld = lambda s, ax: s.split("|")[IX[ax]]  # noqa


def ms(m, tag="tie", need=5):
    """{arm: (sum over B1, B8 of the median p50 over >= 5 shuffled independent processes, state)}; a single process is not enough: identical graphs differed by up to 14%"""
    F = sorted(glob.glob(f"{RAW}/lf_v10/bench/{tag}_r*_{m}.json")); D, st = {}, {}
    for f in F:
        for r in json.load(open(f)):
            if "p50" in r and r["ctx"] == 2048 and r["B"] in (1, 8): D.setdefault(r["item"], {}).setdefault(r["B"], []).append(r["p50"]); st[r["item"]] = max(st.get(r["item"], 0), r.get("state_bytes", 0))
    if sys.argv[1] == "ties" or not F: assert sys.argv[1] == "ties", ("no timing", m); return {}
    assert all(set(v) == {1, 8} and min(map(len, v.values())) >= need for v in D.values()), ("incomplete timing", m, {n: {k: len(x) for k, x in v.items()} for n, v in D.items()})
    return {n: (float(sum(np.median(x) for x in v.values())), st[n]) for n, v in D.items()}


def pickt(tie, t, mean):      # p50 sums within 2% of the fastest count as equal time (the plan's equal-time width); then smallest state, then lowest mean
    q = [n for n in tie if t[n][0] <= 1.02 * min(t[k][0] for k in tie)]; return min(q, key=lambda n: (t[n][1], mean[n]))


for m in M:
    s = {n: [A[m][n][p]["vs"] for p in ("nat", "sol")] for n in S[m]["arms"] if n in A[m] and all("vs" in A[m][n].get(p, {}) for p in ("nat", "sol"))}; bad = [n for n in S[m]["arms"] if n not in s and n not in ("base",) and n not in A[m]]
    assert not bad, (m, bad); assert all(A[m][n][p]["docs"] == 48 for n in s for p in ("nat", "sol")); mean = {n: (v[0][0] + v[1][0]) / 2 for n, v in s.items()}; worst = {n: max(v[0][0], v[1][0]) for n, v in s.items()}
    on = lambda n: Arm10("x=" + S[m]["arms"][n], D[m]).online and n not in CTL  # noqa
    ties[m], pick[m], t = {}, {}, ms(m)
    for ax in "PHK":
        C = sorted((n for n in s if n[0] == ax and on(n)), key=mean.get); tie = [n for n in C if mean[n] < mean[C[0]] + T]; ties[m][ax] = tie
        r = pickt(tie, t, mean) if len(tie) > 1 and sys.argv[1] == "final" else tie[0]; alt = min((n for n in C if n != r and fld(S[m]["arms"][n], ax) != fld(S[m]["arms"][r], ax)), key=worst.get)
        pick[m][ax] = dict(rep=r, alt=alt, op=fld(S[m]["arms"][r], ax), alt_op=fld(S[m]["arms"][alt], ax), best_mean=C[0], best_worst=min(C, key=worst.get), cheapest=min(C, key=lambda n: t.get(n, (9e9,))) if t else None, tie=tie, scores={n: [round(v[0], 5) for v in s[n]] for n in C[:6]})
    W = sorted((n for n in s if n[0] == "w" and on(n)), key=lambda n: np.mean([v[0] for v in s[n]])); wb = lambda n: [A[m][n][p]["dnat"][0] - A[m]["base"][p]["dnat"][0] for p in ("nat", "sol")]  # noqa
    pick[m]["w"] = dict(order=W[:5], vs_base={n: [round(x, 5) for x in wb(n)] for n in W})
if sys.argv[1] == "ties":
    json.dump(dict(models={m: dict(arms={"seq_own": refs(m)["seq"], **{n + "_own": S[m]["arms"][n] for ax in "PHK" for n in ties[m][ax]}}) for m in M}), open("configs/lf_v10/tie.json", "w"), indent=1)
else:
    tpl = lambda q: re.sub(r"(?<=:)(a|b|g|gk|gv|gm)=-?[0-9.]+", r"\1=#", q)  # noqa
    def c1(m, ax, c0):  # noqa   same template as C0, every member was run in S2 on this model
        R = json.load(open(f"analysis/lf_v10/{ax}.json"))[m]; F = {n: q for n, (q, r, c) in AX[ax](m).items() if c == "c" and r != "R" and tpl(q) == tpl(c0) and n in R and len(R[n]) == 2}
        assert c0 in F.values(), (m, ax, c0); sc = {n: float(np.mean([v["vs"][0] for v in R[n].values()])) for n in F}; b = min(sc, key=sc.get); return F[b], {n: round(x, 5) for n, x in sorted(sc.items(), key=lambda t: t[1])}
    com = {k: v["op"] for k, v in json.load(open("analysis/lf_v10/common.json")).items() if k in IX}; out = {}
    for m in M:
        op = {ax: pick[m][ax]["op"] for ax in "PHK"}; alt = {ax: pick[m][ax]["alt_op"] for ax in "PHK"}; o = m[0] == "o"
        def arm(X=None, s_=None, **k):  # noqa   agreement and slots are read from the lf_v10 form of B's predictor (same numbers)
            if any("ag=1" in k.get(q, "") or "id=1" in k.get(q, "") for q in "HK") and "P" not in k: k["P"] = BM[m]
            return body(m, X=X, **k)
        R = {"base": body(m), **refs(m)}
        for b in range(1, 8): c = f"{b:03b}"; R["x" + c] = arm(**{ax: op[ax] for ax, q in zip("PHK", c) if q == "1"})
        for ax in "PHK": R["a" + ax] = arm(**{ax: alt[ax]}); R["c" + ax] = arm(**{ax: com[ax]})
        k1 = {ax: c1(m, ax, com[ax]) for ax in "PHK"}; OFF = dict(P="", H="", K="")
        for ax in "PHK": R["k" + ax] = arm(**{ax: k1[ax][0]}); R["o" + ax] = body(m, **{**OFF, ax: com[ax]})
        R["kPHK"] = arm(**{ax: k1[ax][0] for ax in "PHK"}); R["oPHK"] = body(m, **{ax: com[ax] for ax in "PHK"})
        src = "huginn" if o else "ouro14t"
        for ax in "PHK":
            q = pick[src][ax]["op"]
            if o: q = q.split("&")[-1]                      # Ouro has one window: the later-window part
            R["t" + ax] = arm(**{ax: q.replace("/d3", "")})
        R["cPHK"] = arm(P=com["P"], H=com["H"], K=com["K"]); w = pick[m]["w"]["order"]; R["w0"] = S[m]["arms"]["w0"]; R["wA"] = S[m]["arms"][w[0]]; R["wB"] = S[m]["arms"][w[1]]
        if o: R["wK"] = S[m]["arms"]["wK"]
        ok = {}
        for n, q in R.items():
            try: Arm10("x=" + q, D[m]); ok[n] = q
            except Exception as e: print("not expressible", m, n, q, repr(e)[:80])
        out[m] = dict(pick=pick[m], ops=op, alt=alt, common=com, c1={ax: dict(op=k1[ax][0], s2_mean=k1[ax][1]) for ax in "PHK"}, imported_from=src, arms=ok)
    json.dump(dict(stage="S3: validation split of lf_v10, 48 documents per panel, 256 tokens", rule=__doc__, models=out), open("configs/lf_v10/val.json", "w"), indent=1)
for m in M:
    for ax in "PHK": q = pick[m][ax]; print(m, ax, "rep", q["rep"], q["op"], "| alt", q["alt"], "| tie", q["tie"], "| worst-best", q["best_worst"], q["scores"])
    print(m, "w vs base", list(pick[m]["w"]["vs_base"].items())[:5])
