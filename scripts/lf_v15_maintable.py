"""the main tables of lf_v15 in one file, written from analysis/lf_v15/{main,loopspec_full}.json
python scripts/lf_v15_maintable.py > results/lf_v15/MAIN_TABLE.md"""
import json, os
H = os.path.dirname(os.path.abspath(__file__)) + "/../"; R = json.load(open(H + "analysis/lf_v15/main.json"))["rows"]; LS = json.load(open(H + "analysis/lf_v15/loopspec_full.json")); Z = json.load(open(H + "configs/lf_v15/frozen.json")); N = {t: len(u) for t, u in json.load(open(H + "configs/lf_v15/tasks.json"))["test"].items()}
NM = dict(ouro14t="Ouro 1.4B", ouro26t="Ouro 2.6B", huginn="Huginn 3.5B", dory="Dory 1.0 4B"); TN = dict(math500="MATH-500", gpqa="GPQA Diamond", humaneval="HumanEval+"); X = {(r["model"], r["task"], r["B"], r["arm"]): r for r in R}; SPEC = {"w0123", "v03a"}
ci = lambda c, f=1: f"[{f * c[0]:+.1f}, {f * c[1]:+.1f}]"  # noqa: E731


def worst(r): return max(r["vs_seq"].items(), key=lambda x: x[1]["ratio"])


print("# LF V15 메인 표\n\n12월 30일 기준. 자세한 표와 해석은 `RESULTS_LF_V15.md`, 규칙은 `docs/LF_V15_RECOVERY_AWARE_MAIN_EVALUATION.md`, 동결한 구성은 `configs/lf_v15/frozen.json`에 있다. 이 파일은 `scripts/lf_v15_maintable.py`가 만든다.\n")
print("## 표 1. 배치 1, 전체 문항 (주 결과)\n\n시간은 요청 제출부터 마지막 출력까지의 문항 평균(E2E)이다. 절감은 총 시간 기준이다. 순차는 지정·선발한 순차 중 우리에게 가장 불리한 것이다.\n")
print("| 모델 | 과제 | 구성 | E2E s: Full · 순차 · 우리 | Full 대비 절감 | 순차 대비 절감 [95%] | 정확도: Full · 우리 | 정확도 차 %p [95%] | 잘림 차 %p [95%] | 판정 |\n|---|---|---|---|---|---|---|---|---|---|"); ok = 0
for m in NM:
    for t in TN:
        r = X[m, t, 1, Z["main"][m]]; F = X[m, t, 1, "full"]; s, v = worst(r); f, p = r["vs_full"], r["point"]; assert r["n"] == F["n"] == N[t]; bad = [w for w, k in (("시간", "time15"), ("정확도", "acc"), ("잘림", "trunc")) if not p[k]]; ok += not bad
        print(f"| {NM[m]} | {TN[t]} | `{r['arm']}`{'†' if r['arm'] in SPEC else ''} | {F['e2e']:.2f} · {X[m, t, 1, s]['e2e']:.2f} (`{s}`) · {r['e2e']:.2f} | {100 * (1 - f['ratio']):.1f}% | {100 * (1 - v['ratio']):.1f}% [{100 * (1 - v['ratio_ci'][1]):.1f}, {100 * (1 - v['ratio_ci'][0]):.1f}] | {F['acc']:.1f} · {r['acc']:.1f} | {f['dacc']:+.1f} {ci(f['dacc_ci'])} | {f['dtrunc']:+.1f} {ci(f['dtrunc_ci'])} | {'미달: ' + '·'.join(bad) if bad else '통과 (점추정)'} |")
ps = [X[m, t, 1, Z["main"][m]]["p_holm"] for m in NM for t in TN]
print(f"\n판정 기준은 시간 절감 15% 이상(Full과 순차 모두), 정확도 감소와 잘림 증가 각 1%p 이하다. Huginn GPQA는 −1.01%p로 기준을 근소하게 벗어났다. 점추정으로 12칸 중 {ok}칸이 통과했고, **Holm 보정 뒤 확증된 칸은 {sum(p < .05 for p in ps)}개다**(보정 p의 최솟값 {min(ps):.3f}).\n")
BS = (1, 2, 4, 8, 16)
for title, fn in (("## 표 2. 배치별 총 시간 절감 (가장 불리한 순차 대비)", lambda r: 100 * (1 - worst(r)[1]["ratio"])), ("## 표 3. 배치별 정확도 차 (Full 대비, %p)", lambda r: r["vs_full"]["dacc"])):
    print(title + "\n\n| 모델 | 과제 | " + " | ".join(f"배치 {b}" for b in BS) + " |\n|---|---|" + "---|" * 5)
    for m in NM:
        for t in TN:
            c = []
            for b in BS:
                r = X.get((m, t, b, Z["main"][m])); v = r and r.get("vs_seq") and fn(r); c.append("—" if not v and v != 0 else (f"{v:+.1f}" if "정확도" in title else f"{v:.1f}%") + ("*" if r["n"] == 60 else "" if r["n"] == N[t] else f" (n={r['n']})"))
            print(f"| {NM[m]} | {TN[t]} | " + " | ".join(c) + " |")
    print()
print("\\* 미리 고정한 60문항. 전체 문항은 측정 중이다. 표시가 없으면 전체 문항이다. n=197은 메모리 때문에 입력이 가장 긴 한 문항을 모든 구성에서 뺀 칸이고, \"—\"는 메모리 때문에 돌리지 않은 칸이다. Huginn의 60문항 총 시간은 답 길이 차이에 크게 흔들려 해석하지 않는다.\n")
print("## 표 4. LoopSpec `1:2`와 비교 (Ouro, 배치 1, 전체 문항)\n\n| 모델 | 과제 | ms/token: 우리 · LoopSpec | 총 시간 비, 우리/LoopSpec [95%] | 정확도: 우리 · LoopSpec | 정확도 차 %p [95%] |\n|---|---|---|---|---|---|")
for r in LS: print(f"| {NM[r['model']]} | {TN[r['task']]} | {r['ms']['w0123']:.2f} · {r['ms']['ls']:.2f} | {r['ratio']:.3f} [{r['ratio_ci'][0]:.3f}, {r['ratio_ci'][1]:.3f}] | {r['acc']['w0123']:.1f} · {r['acc']['ls']:.1f} | {r['dacc']:+.1f} {ci(r['dacc_ci'])} |")
print("\nLoopSpec은 공식 코드를 SGLang에서, 우리 방법은 자체 실행기에서 돌렸다. 엔진이 다르므로 방법 자체의 우열로 읽지 않는다.\n")
print("## 읽을 때 주의할 점\n\n- † `w0123`과 `v03a`는 틀린 초안을 되돌리는 loop 안 speculative decoding이다. 계획이 정의한, 되돌리지 않는 접기는 `RESULTS_LF_V15.md`의 보조 구성(`d013a`, `d03a`)에 있다.\n- 95% 구간은 문항 단위 paired bootstrap 10,000회다. 실행 간 변동은 60문항 2회 반복에서 총 시간 약 3% 이내였고 답 길이와 채점 결과는 모두 같았다.\n- 배치 1과 8을 함께 요구한 시스템 목표(입력 2048의 토큰당 시간)는 미달이다.")
