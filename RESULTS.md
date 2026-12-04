# RESULTS — Category 0 / Category 1 (H200 x8, henn)

브랜치 `exp/cat0-1-h200`. 모델: Ouro-1.4B-Thinking, Ouro-2.6B-Thinking (D=4), Huginn-0125 (D=32), Dory (D=4).
상세 증거와 반례: `findings/` (gate_c0, c1a, c1bcd, c1e). 실행 상태와 재현 명령: `RUN_STATUS.md`.
**Category 2는 시작하지 않았다 — 연구자 검토 대기.**

## 1. 핵심 결론 (7개)

| # | 결론 | 범위·근거 강도 | 반례·한계 | 판정 |
|---|---|---|---|---|
| 1 | **Ouro에서 깊이를 줄인 손해는 오답보다 "생성 길이"로 나타난다. 그래서 깊이 절감의 일부는 더 긴 출력으로 되돌아온다.** 고정 상한 8192에서의 D/2 손실: Ouro-1.4B held-out MATH500 +11.8pp [+7.8, +15.8], 5개 데이터셋 모두 양수(+6.5 ~ +23.3). Ouro-2.6B held-out MATH500 +9.8pp [+6.5, +13.3], 4개 데이터셋 모두 양수(+6.1 ~ +9.8). 손실 쌍(d4만 정답)의 **75–80%(1.4B 162/202, 2.6B 111/148)는 d2가 상한에 잘린 경우**다. 그중 절반은 반복 루프, 절반은 아직 진행 중인 추론이다. 상한을 16384로 늘리면 MATH500 손실이 +17.8 → **+6.9pp [−1.0, +14.9]**, MMLU-Pro는 +16.7 → +10.4로 줄어든다. d2는 토큰을 12–24% 더 쓰므로 loop-step 절감은 50%가 아니라 38–44%다. | Ouro 2종 held-out (1333 / 1240문항) + Ouro-1.4B discovery cap 재생성 82문항 | Huginn은 기제가 다르다. d8 손실 쌍의 86%가 **잘리지 않은 오답**이다(d8→d16 절벽, held-out GSM-P 4% vs d32 41%). Dory는 d1–d4에서 둔감하다. Huginn MATH500 "d16 > d32"는 held-out에서 **재현되지 않았다**(34.7 vs 36.8). | conditional (토큰 예산 고정 시) |
| 2 | **decode는 recurrent block이 지배하고(Ouro ≈1.0, Huginn 0.97, Dory 0.83), 작은 batch에서 W개 loop 평가를 묶는 것은 거의 공짜다.** B=1 c2048: W=4에서 3.0x(Ouro)/3.7x(Dory), Huginn W=8에서 5.5x. 커널 수천 개/step, 중앙값 1–2 µs → 커널 지연에 묶인 구간. | E0-2, oracle-ready-state 상한 | B16 c2048에서 Ouro W4 1.32x로 급감. HW 카운터(ncu, GPU-metrics) 권한 문제로 측정 불가 — 타임라인 근거만. end-to-end 가속이 아님. | conditional (small batch) |
| 3 | **predictor의 기본값은 constant(직전 상태)이고, 외삽은 해롭다.** 4개 모델 전부에서 linear/mean/second-order가 constant보다 나쁨(linear 오차 1.5–4.3배). 문제는 방향이 아니라 크기: Ouro linear 예측의 방향 cos 0.46이지만 update가 loop마다 ~0.5배로 줄어 overshoot. 크기를 줄이는 geom이 Ouro-2.6B·Dory에서 constant와 동률(p_better 0.45/0.74). | 4모델 × 200문항 × 8위치, cluster CI | exact history에서만 측정(근사 history 미측정). cross-token 재사용은 첫 step(같은 token id)에서만 이득. | supported |
| 4 | **오차는 크기보다 방향이 중요하다: 궤적 방향 오차는 잘 수축되고, 궤적 밖 오차는 모델에 따라 증폭된다.** Ouro 실제 predictor 오차 R_out 0.27–0.37 vs 같은 노름 무작위 0.92(1.4B)/**1.62(2.6B, 증폭)**. state(Jacobi) 형태가 drift 형태보다 안정(p(R_drift<R_out)≈0), window 안 누적 오차는 coherent하게 쌓임(누적형이 Jacobi보다 나은 비율 ≤4%). | 4모델, E1-9/10/12/13 (Jacobian과 probe 일치) | Huginn은 반대로 update 방향이 가장 느린 모드(0.75 vs 무작위 0.65)이지만 모두 <1. 국소 σ_max(J) Ouro 12–14, Huginn 5–6 → 전역 수축 아님. | supported (discovery) |
| 5 | **hidden 수렴과 출력 수렴은 분리되어 있고, 출력 위험은 low-margin 토큰에 몰린다(Ouro).** readout은 boundary 2에서 top-1 95–97% 확정, hidden은 여전히 12–17% 이동. hidden 오차↔최종 KL Spearman 0.02–0.75. Ouro에서 한 loop 생략 시 최종 불일치(1–2%)는 전부 reference-margin 하위 1/3에서 발생. | 4모델 | margin은 offline reference 기준 — 추론 중 관측 가능한 중간 readout margin과의 연결은 미검증. Ouro readout 기반 accept는 2–3% false-safe. | supported / 관측 신호는 unresolved |
| 6 | **window/stride 여유는 모델마다 다르다.** Huginn: 단일 오차가 0.65/loop로 소멸, a≥1 어디서 한 loop를 잘못 계산해도 최종 일치 ≥0.999. Dory: 1–2 loop 내 소멸. Ouro: 첫 step 생략은 치명적(최종 일치 0.64–0.72), step 2–3 생략은 98–99%. | 4모델 | 소멸은 "이후 loop가 정확할 때"의 성질 — 연속 근사(window 전체 근사)에서는 누적이 coherent하므로 같은 결론이 성립하지 않는다. | conditional |
| 7 | **측정상 주의: bf16 batched greedy는 batch 형상에 따라 궤적이 갈린다.** 같은 문항이라도 batch 크기/cache 길이가 다르면 첫 600자 일치 d2 2–5/12, d4 3–12/12 (같은 설정 재실행은 12/12 동일). | Ouro-1.4B 12문항 × 5 설정 | 크기는 소규모 측정. | supported |

## 2. Category 0 — 동기 (그림 2개)

- `figures/e01_depth_discovery.png`: **깊이가 필요한 워크로드.** Ouro(MATH500·MMLU-Pro·SmallMath)는 D/2에서 큰 손실,
  GSM은 천장 근처. Huginn은 d8 아래가 붕괴. Dory는 control(깊이 둔감).
  - Held-out 확인 (strict 정확도 %, 상한 8192 / Huginn 3584, `results/category0/e01_heldout.json`):

    | 모델 | 깊이 비교 | GSM-P | GSM-Sym | MATH500 | MMLU-Pro | SmallMath |
    |---|---|---|---|---|---|---|
    | Ouro-1.4B | d4 → d2 | 96.4 → 89.9 | 83.0 → 70.2 | 83.0 → 71.2 | 48.4 → 39.5 | 70.7 → 47.3 |
    | Ouro-2.6B | d4 → d2 | – | 87.5 → 81.4 | 85.7 → 75.9 | 60.5 → 51.6 | 49.8 → 41.3 |
    | Huginn | d32 → d16 → d8 | 41.1 → 38.7 → 4.2 | 15.1 → 10.9 → 0.6 | 36.8 → 34.7 → 6.3 | – | 44.0 → 36.0 → 9.3 |
    | Dory | d4 → d2 → d1 | 90.5 → 91.7 → 90.5 | 77.9 → 78.8 → 76.0 | – | – | – |

    Ouro의 D/2 손실은 두 모델, 모든 데이터셋에서 CI가 0을 배제한다. Huginn은 d8 절벽이 재현되고 d16 > d32는 재현되지 않는다.
    Dory는 깊이에 둔감하며, 예외는 GSM-Sym p2의 d1 손실(+10.6 [+1.9, +19.2])뿐이다.
    discovery보다 손실이 작아진 곳도 있다(Ouro-2.6B MATH500 +20.8 → +9.8). discovery 표본은 데이터셋당 약 100문항이었다.

  - **깊이와 길이의 교환 (cap sensitivity)**: Ouro-1.4B에서 d2/d4 중 하나라도 8192에 걸린 discovery 82문항을
    16384로 재생성했다. d2는 26/82(이전 6/82)를 회복했고, d4는 40/82(이전 37/82)였다. 그 결과 MATH500 D/2 손실이
    +17.8 → +6.9pp [−1.0, +14.9], MMLU-Pro가 +16.7 → +10.4pp [+1.0, +20.8]로 줄었다. 그래도 d2의 43/82는 16384에서도
    잘리고, 그 60%가 반복 루프다. **즉 Ouro의 얕은 깊이는 "덜 정확한 답"보다 "더 길거나 끝나지 않는 추론"을 만든다.**
    folding 평가에서 정확도만 보면 이 비용이 상한 설정에 따라 손실로 보이기도 하고 숨기도 한다.
  - 대상 영역: **Ouro × (MATH500, SmallMath L2–L4, MMLU-Pro)**가 품질 headroom이 있는 주 대상. Huginn은 "긴 D, 앞부분이 결정적" 사례.
    Dory는 깊이 축소 자체가 이득이 없어 folding 동기가 약함(no-go 후보, control로만 유지).
- `figures/e02_headroom.png`: **순차 병목과 여유.** loop 1회가 HBM roofline의 6–47%, graph 모드에서도 커널 지연 지배.
  B≤4·ctx≤2k에서 W=2–4 묶음이 1.7–3.7x 처리량 여유 → 단일 요청 지연을 줄이는 축은 depth 묶음뿐.
  B16·ctx2048 이상에서는 batch 축이 이미 GPU를 채움 → **대상은 저배치·지연 민감 영역**.

## 3. Category 1 — 연구 함의별 정리

그림: `figures/c1_key_claims.png` (A predictor, B 오차 방향, C 출력과 margin), `figures/c1a_geometry.png` (궤적 기하).

**(a) 무엇이 예측 가능하고 어디서 실패하는가?**
궤적은 "방향은 반쯤 정렬, 크기는 기하적으로 감소"하는 모양이다(Ouro lag-1 cos +0.41/+0.46, update 비율 ~0.5).
따라서 다음 상태의 최선 추정은 직전 상태이고, 이득은 감쇠 크기를 맞추는 데서만 나온다(geom). Huginn은 경로가 휘고
(straightness 0.21) update 방향이 진동해 외삽이 가장 크게 실패한다. 다른 토큰·다른 문항의 update는 첫 step 외에는
쓸모가 없다(rel ≥1.0). 저차원 공통 부분공간도 update 분산의 54–65%만 담는다(k=512).

**(b) state와 drift 중 무엇이 안정적이고, 누적되면 어떻게 되는가?**
state(Jacobi: 추정 상태에서 F를 다시 평가) 형태가 모든 모델에서 안정적이다. 실제 predictor 오차는 F가 강하게 감쇠시키는
방향에 놓여 있어(Ouro 0.27–0.37) 한 번의 정확한 평가로 대부분 보정된다. 반면 window 안에서 예측 update를 누적하면
오차가 거의 같은 방향으로 쌓여(coherence ≥0.9) 상쇄되지 않는다. → 누적형 corrector는 근거 없음.

**(c) 어떤 오차가 회복되고, 어떤 오차가 최종 출력을 해치는가?**
회복: Huginn·Dory의 모든 단일 오차, Ouro의 궤적 방향 오차. 해침: Ouro 첫 step 생략, Ouro-2.6B의 궤적 밖(무작위)
오차(30% 섭동 시 low-margin 토큰 일치 0.77), low-margin 토큰 전반. hidden 오차 크기는 출력 피해의 약한 예측자다.

**(d) 공통 vs 모델 고유, 쓸 만한 신호는?**
공통: constant > 외삽, state > drift, 누적 오차 coherent, hidden≠output. 고유: 수축 강도(Dory ≫ Huginn > Ouro-1.4B > Ouro-2.6B),
오차 방향 구조(Ouro는 update 방향이 빠른 모드, Huginn은 느린 모드), margin 의존성(Ouro만). 같은 Ouro 계열이라도 2.6B는
궤적 밖 오차를 증폭한다 — 체크포인트 간에 안정성 성질을 이전하면 안 된다. 신호 후보: 중간 readout margin, 연속 update
비율, 생성 초반 여부, 반복 루프 탐지. 난이도·정오답은 효과가 작고 사후 정보라 쓰지 않는다.

## 4. 다음 단계 설계 결정

| | 권장 (근거) | 하지 말 것 | 미해결 시 가장 가치 있는 후속 1개 |
|---|---|---|---|
| **Predictor** | constant 기본. 개선은 감쇠 크기 보정(geom/update 비율)에 한정. 첫 step만 같은 token id의 Δ_0 재사용 검토. (결론 3) | linear/second-order/mean 외삽, cross-token update 재사용(depth ≥1), 저차원 부분공간 projection | **근사 history**(이미 근사된 상태들로부터의 예측)에서 constant vs geom 비교 — 이번엔 exact history만 측정 |
| **Corrector** | state/Jacobi 형태(추정 상태에서 F 재평가). accept 판정은 readout 단독이 아니라 hidden 변화량 + margin 병행. Ouro에서 깊이 부족의 증상은 오답보다 길어진 생성과 반복 루프이므로, 이것을 corrector 실패의 1차 지표로 감시. (결론 1, 4, 5) | drift/update 누적형, hidden 거리 단독 수렴 판정, Ouro-2.6B에 궤적 밖 오차를 만드는 근사(저정밀 등) 결합 | 2–3회 Jacobi 반복에서 오차 감소율이 단일 step R_out(0.3–0.75)로 예측되는지 확인 |
| **Stride** | 후보 신호: 중간 readout top-1 margin, 연속 update 비율, 생성 초반 여부, 반복 루프 탐지. Ouro는 low-margin 토큰에서 보수적으로. (결론 5, E1-17) | 난이도·정오답 기반 정책, hidden 상대오차 단독 임계값 | **중간 readout margin(관측 가능)**이 offline reference margin과 최종 불일치 위험을 얼마나 대신하는지 측정 |
| **Window** | Huginn: a≳4 이후 넓은 window 여유(단일 오차 0.65/loop 소멸, E0-2 W8 5.5x). Ouro: step 1은 항상 정확, step 2–3만 묶는 W≤3. Dory: 기술적으로 가능하나 품질 동기 약함. 저배치에서만 의미. (결론 2, 6) | 모든 모델 공통 고정 W, B≥16·ctx≥2k에서의 depth 묶음 | window 전체를 근사한 뒤 한 번 보정할 때의 최종 일치 — 단일 오차 결과에서 외삽하지 말 것 |

**평가 규약 (Category 2 공통)**: folding은 토큰당 loop 작업을 줄이지만, 근사 오차가 출력을 길게 만들면 절감분이 사라진다.
Ouro-1.4B의 native d2는 토큰을 24% 더 써서 loop-step 절감이 38%에 그친다. 따라서 정확도와 함께 **생성 길이, 잘림률,
총 loop-step(토큰 × 실행 loop)**을 반드시 보고한다. 상한은 최소 두 가지(8192/16384)로 측정하거나, 총 loop-step을 맞춘
조건에서 비교한다. native 대비 token 일치율은 batch 형상 잡음 바닥(결론 7)과 함께 보고한다.

## 5. 한계와 미해결

- **Held-out**: E0-1은 held-out으로 확인했다(4개 모델 완료, 총 3,798문항). C1(B–E) 결과는 discovery 200문항에서만 측정 — held-out 재현은 미실시.
- **재현성 잡음**: batch 형상에 따른 bf16 잡음(결론 7)이 E0-1 문항별 결과에 섞여 있다. 집계 정확도 비교는 유효하다.
  하지만 문항 수준 해석은 제한된다. cap-sensitivity의 d2는 "같은 궤적을 더 길게 이은 것"이 아니라 다른 잡음 실현이다.
  따라서 분포 수준의 추정치(16384 상한에서 d2 정확도)로만 해석한다.
- **상한 의존성**: held-out을 포함한 E0-1 본 결과는 8192 상한이다. 16384 재생성은 Ouro-1.4B discovery의 MATH500/MMLU-Pro
  82문항에만 했고, Ouro-2.6B와 held-out에서는 하지 않았다. 따라서 결론 1의 "상한 확대 시 손실 축소" 크기는 Ouro-1.4B
  discovery 기준이다.
- **HW 카운터 없음**: ncu 미설치, nsys GPU-metrics 권한 부족(ERR_NVGPUCTRPERM) → SM/Tensor/DRAM 활용률 미측정.
- **Jacobian**: 30문항 × 4위치 국소 추정, 전역 bound 아님. Ouro-2.6B Jacobian tier는 실행하지 않음(probe의 방향 sweep으로 대체).
- **margin 신호**: offline reference margin 기준. 추론 중 관측 가능한 대리 신호와의 관계는 미검증.
- **massive activation**: Dory 두 좌표(에너지 96%)를 마스킹한 결과를 보고. 마스킹 방식이 결론에 미치는 영향은 Dory 한정.

## 부록 (상세 근거)

- Category 0: `findings/gate_c0.md`, `results/category0/` (e01_pilot, e01_heldout, e02_headroom, e02_nsys_*)
- C1-A 기하: `findings/c1a_geometry.md`, `results/category1/geometry/`
- C1-B/C/D: `findings/c1bcd_predict_perturb_output.md`, `results/category1/{probe,crosstoken,jacobian}_*.json`
- C1-E: `findings/c1e_synthesis.md`, `results/category1/strata_*.json`
- 분석 코드: `analysis/` (e01_summary, e02_report, c1a_geometry, c1_probe_report, c1b_crosstoken, c1_jacobian_report, c1e_strata, c1_key_figure)
- 수집 코드: `scripts/` (run_gen, e02_bench, c1_collect, c1_probe, c1_jacobian), 설정 `configs/`
