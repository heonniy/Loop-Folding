# LF V5 Q2 — Huginn late-loop correction: 필요성, 효과, 배치

상태: V5 dev split(48문서 × nat/sol, N=256, Huginn last map, BF16)에서 측정했다. fresh test 확인은 `RESULTS_LF_V5.md` §Test에 있다.
자료:
- `analysis/lf_v5/q4s_dev.json`, `analysis/lf_v5/s0_dev.json`, `analysis/lf_v5/q1_fit.json`
- 코드 `Rig5.run_sv`(`src/loopfold/lf_v5_rig.py`)

KL은 native full-depth 대비 다음 token 분포 KL의 평균이다. 괄호는 문서 bootstrap 95% CI다.

## 1. late corrector가 필요한가

필요하다. Q1에서 본 오차 전파 이득은 다음과 같다(FP32, fit split).

| 주입 깊이 | 8 | 16 | 24 | 28 | 31 |
|---|---|---|---|---|---|
| 최종까지 남는 비율 g_rel | 0.00 | 0.01 | 0.06 | 0.23 | 0.65 |

Huginn의 수축(loop당 약 0.73)은 깊이 24 이전의 오차를 거의 지운다. 그러나 마지막 약 4 loop에서 생긴 오차는 회복 기회가 없어서 그대로 남는다.
R round serial 실행(r8 = s24/1:1+)의 오차는 truncation 오차이고, 마지막 실제 round의 출력 상태에 그대로 실린다. 따라서 "마지막 round에 들어가는 입력"을 개선하는 것이 가장 직접적이다.
전파된 late 오차와 같은 크기의 무작위 오차는 최종 KL이 같다(d31 3.3e-4 vs 2.6e-4). 즉 방향을 고르는 corrector보다 크기를 줄이는 corrector가 맞다.

## 2. 같은 W/K/S에서 배치 비교 (late only / all / none / terminal)

모든 arm은 같은 round 수 R(직렬 backbone 호출 수)을 쓰고, 2개 lane(native start s0, 직전 token 최종 상태 pf)을 lane-Anderson(aaL)으로 결합한다.

배치별 정의:
- none: 동일한 두 lane(s0+s0). serial과 같아야 한다. r8 2.305e-2 vs 2.308e-2로 일치함을 확인했다.
- late only: R−1 round 뒤 한 번 결합하고, 결합된 상태로 마지막 실제 round를 실행한다.
- all (every k): k round마다 lane 0을 결합값으로 재시작한다.
- terminal: R round 뒤에 결합만 하고 결합 상태에서는 F를 평가하지 않는다(terminal correction 표기 대상).

| R / panel | none (=serial) | **late only** | every 4 | every 2 | terminal |
|---|---|---|---|---|---|
| 8 / nat | 2.31e-2 | **1.93e-2** (1.72–2.19) | 2.00e-2 | 2.16e-2 | 2.05e-2 |
| 8 / sol | 2.62e-2 | **1.94e-2** (1.62–2.25) | 2.01e-2 | 2.10e-2 | 2.27e-2 |
| 10 / nat | 9.94e-3 | **8.98e-3** | 9.52e-3 | 1.02e-2 | 9.33e-3 |
| 10 / sol | 1.16e-2 | **8.91e-3** | 9.39e-3 | 1.01e-2 | 9.75e-3 |

참고로 V4의 late secant corrector `pPC`(W8K2, `ps.pf.sec.fc`)는 R=8에서 1.95e-2 / 1.98e-2다. 같은 R의 late-only lane 결합과 같은 수준이다.

fresh test(동결 arm, 96문서)는 late-only 결합만 포함한다. l2q8 / r8 = 0.840 [0.810, 0.868](nat), 0.804 [0.749, 0.862](sol)이다. late-only 우위가 재현되었다. every-k와 terminal 변형은 dev에서 열등해서 동결하지 않았다.

## 3. 해석

1. late only가 가장 좋다. 결합 직후 실제 round가 한 번 더 돌면서 다음 두 가지가 함께 얻어진다.
   - 결합 오차를 수축률만큼 줄인다.
   - 마지막 bank K/V를 결합된(더 정확한) 입력에서 계산한다.
2. terminal 결합은 그 기회를 잃는다. 더 많은 lane 호출(live 16 vs 15)을 쓰고도 late only보다 6–17% 나쁘다.
3. 자주 결합하면(every 2) lane 다양성이 사라져서, 마지막 결합에서 쓸 독립 정보가 줄어든다. 결합 횟수가 늘수록 결과가 나빠지는 순서(late < every4 < every2)가 이를 뒷받침한다.
4. 다른 terminal 후보는 모두 실패했다(Q1/Q4a 진단).
   - 완화 반복 β=0.9: 1.10e-2 vs 1.08e-2(4문서 smoke). β=1.1: 1.50e-2.
   - Aitken 외삽: 오차 0.57(serial 0.13). 연속 update cos가 −0.3으로 진동하기 때문이다.
   - e-homotopy 외삽: 실패(Q1 문서 §3).

## 4. 해결된 문제와 남은 문제

해결된 문제:
- late correction이 필요한 깊이 범위를 정량화했다(마지막 약 4 loop).
- 같은 round에서 배치를 비교해 late only가 가장 좋다는 것을 확인했다.
- terminal correction이 F를 다시 실행하는 방식보다 열등하다는 것을 확인했다.

남은 문제:
- late only의 이득은 serial 한 round 추가보다 작다(R=8: lane 1.93e-2 vs r9 1.49e-2).
- 지연시간이 같을 때의 비교는 `findings/lf_v5_frontier.md`에 있다. lane 비용은 batch 크기에 따라 달라진다.
- Huginn에는 학습형 late corrector를 시도하지 않았다(full training 금지 범위).
