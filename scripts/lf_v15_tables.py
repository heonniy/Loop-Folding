"""markdown tables of lf_v15 from analysis/lf_v15/main.json (written by lf_v15_report.py). One table per task at B1, then the other batch sizes.
python scripts/lf_v15_tables.py ../analysis/lf_v15/main.json [main|side] [B,B] > tables.md   (main: Full, sequential, main candidate; side: the other arms)"""
import json, os, sys
D = json.load(open(sys.argv[1])); H = os.path.dirname(os.path.abspath(__file__)); Z = json.load(open(H + "/../configs/lf_v15/frozen.json")); N = {t: len(u) for t, u in json.load(open(H + "/../configs/lf_v15/tasks.json"))["test"].items()}
NM = dict(ouro14t="Ouro 1.4B", ouro26t="Ouro 2.6B", huginn="Huginn", dory="Dory"); TN = dict(math500="MATH-500", gpqa="GPQA Diamond", humaneval="HumanEval+"); SPEC = {"w0123", "w013", "v03a", "v013a"}


def role(m, n):
    s = Z["sequential"][m]["1"]; return "Full" if n == "full" else "주 후보" if n == Z["main"][m] else "순차" if n in s else "보조"


def verdict(r):
    """point estimates against the frozen margins; 'confirmed' only with Holm p < .05"""
    if "point" not in r: return ""
    p = r["point"]; bad = [w for w, k in (("시간", "time15"), ("정확도", "acc"), ("잘림", "trunc")) if not p[k]]
    if bad: return "미달: " + "·".join(bad)
    return ("20%" if p["time20"] else "15%") + (" 확증" if r.get("p_holm", 1) < .05 else " 점추정")


def table(rows, t):
    print("| 모델 | 구성 | 역할 | n/N | 정확도 | 출력 길이 | 잘림 | TTFT ms | TPOT ms | E2E s | Full 대비 절감 | 순차 대비 절감 [95%] | 정확도 차 [95%] | 잘림 차 | 판정 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        f, s = r.get("vs_full"), r.get("vs_seq"); w = max(s.items(), key=lambda x: x[1]["ratio"]) if s else None
        c = [NM[r["model"]], f"`{r['arm']}`" + ("†" if r["arm"] in SPEC else ""), role(r["model"], r["arm"]), f"{r['n']}/{N[t]}", f"{r['acc']:.1f}", f"{r['length']:.0f}", f"{r['trunc']:.1f}", f"{r['ttft']:.0f}", f"{r['tpot']:.2f}", f"{r['e2e']:.2f}", f"{100 * (1 - f['ratio']):.1f}%" if f else "",
             f"{100 * (1 - w[1]['ratio']):.1f}% [{100 * (1 - w[1]['ratio_ci'][1]):.1f}, {100 * (1 - w[1]['ratio_ci'][0]):.1f}] (`{w[0]}`)" if w else "", f"{f['dacc']:+.1f} [{f['dacc_ci'][0]:+.1f}, {f['dacc_ci'][1]:+.1f}]" if f else "", f"{f['dtrunc']:+.1f}" if f else "", verdict(r)]
        print("| " + " | ".join(c) + " |")
    print()


KIND = sys.argv[2] if len(sys.argv) > 2 else ""; BS = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else sorted({r["B"] for r in D["rows"]})
for B in BS:
    for t in TN:
        R = [r for r in D["rows"] if r["B"] == B and r["task"] == t and (not KIND or (role(r["model"], r["arm"]) == "보조") == (KIND == "side"))]
        if R: print(f"### {TN[t]}, 배치 {B}\n"); table(R, t)
if KIND != "side": print("† 틀린 초안을 되돌리는 방식(loop 안 speculative decoding).")
