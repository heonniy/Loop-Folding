# RESULTS — LF V6: Robust Folding과 Direction-aware KV

상태: 최종(2026-12-22).
- 계획: `docs/LF_V6_ROBUST_FOLDING_DIRECTION_AWARE_KV.md`
- 실행 기록: `RUN_STATUS_LF_V6.md`
- 후보 동결: `configs/lf_v6/freeze.json`(58cba7a, test를 열기 전)
- 품질: 지시가 없으면 test role 96문서 × nat/sol, N=256, 처음 사용하는 문서이다. KL(native ‖ method)를 token 가중 평균하고, 문서 단위 paired bootstrap 95% CI를 붙였다.
- latency: exclusive H200 측정, Bsz 1–32.

## 1. 연구 질문과 목적

V1–V5에서 의미 있던 결과를 실제 Method로 만들 수 있는가.
- **Huginn**
  - V5 Predictor / Lane Corrector가 왜 작동하는가.
  - 더 좋은 시작점, lane 조합, 비용은 무엇인가.
  - Approximate KV 보정(lxe)을 어떻게 개선할 수 있는가.
  - 공격적인 stride와 어떻게 연결되는가.
- **Ouro**
  - 방향 선택적 self-recovery를 실제 Method로 쓸 수 있는가.
  - exact KV와 approximate KV에서 회복과 Corrector 효과는 어떻게 다른가.
  - V2 Corrector는 왜 성공했는가.
  - 2-round folding으로 4-loop 효과를 보존할 수 있는가.
- **원칙:** training-free를 먼저 시도한다. 학습은 §5 gate를 통과할 때만, backbone을 동결한 채로 한다. 강한 baseline(Serial+lxe, depth path)과 같은 latency에서 비교한다.

## 2. 결론 요약

| 모델 | V6 Method | test 근거 | 판정 |
|---|---|---|---|
| Huginn | **warm-start mix + lxe.** 단일 lane, 시작점 = mw(R)·s0 + (1−mw)·pf. 학습과 추가 비용이 없다. | serial+lxe 대비 KL: R6 nat 0.833 / sol 0.769, R8 0.854 / 0.853. CI가 1을 배제한다. 모든 B1–32 × ctx에서 같은 ms ratio 0.83–0.88(R8). | **채택**(R6–8 보장, R10 nat 경계, R≥12 serial과 동률) |
| Huginn | lane 방법(l2qx8, l2mx8) | mix8보다 KL이 2–7% 낮다. 같은 ms에서 B2–16은 이기고 B1은 진다. | 보조. B별 정책은 미동결. |
| Huginn | lxe 계수 조정, secant K/V 보정 | 어떤 gain도 ±2% 안이다. secx는 lxe와 같다. | 기각 |
| Ouro | **정확 loop subset + full KV**: path03 / path013 / fullt | 모든 B × ctx에서 Pareto이다. fullt는 seq(P3)보다 KL이 11–15배 낮고 latency는 같다. | **채택**(frontier 정책) |
| Ouro | V2 방향 corrector(ret, 3-round window) | 같은 schedule의 jac 대비 0.51–0.69로 재현된다. 그러나 path013과 KL이 같거나 6–22% 나쁘고 latency는 1.66배이다. | 메커니즘 확인, Method 기각 |
| Ouro | 2-round folding(c, o2, 학습 predictor) | path03과 비슷한 수준이다. 학습 gate의 사전 선언 실패 기준에 해당한다. | **기각.** 정보 장벽. |
| Dory | r3 | KL은 seq 대비 +1.5%, latency는 −20%이다. | frontier 기록(새 방법 없음) |

## 3. Huginn

### 3.1 실제 메커니즘 (`findings/lf_v6_huginn_predictor.md`, `lf_v6_huginn_corrector.md`)

- **V5 lane 이득은 앙상블이 아니라 시작점 보간이었다.**
  - 두 시작점 s0와 pf는 수렴점을 서로 다른 쪽에서 근사한다. 오차의 공통 에너지가 0.75이고, 나머지는 부분적으로 반대 부호이다.
  - recurrence의 수축률이 충분히 작지 않아서 시작점 오차가 최종 오차를 결정한다.
  - 그래서 "섞고 한 번 돌리기"(mix, 비용 R)가 "두 lane 돌리고 결합"(비용 2 lane)과 거의 같다(dev R8: 2.04e-2 vs 1.98e-2).
- lane 수명을 줄이거나 결합 규칙을 바꾸는 것(aaR / aaC / best)은 이득이 없다. 결합은 포화되어 있다. 오라클 결합 orc도 1.82e-2이다.
- **mix 가중치:** 최적 mw는 R과 함께 커진다. R이 크면 시작점 몫(ρ^R)이 줄고, pf의 이전 토큰 편향이 남기 때문이다. 동결 schedule은 0.5(R≤11), 0.6(R12–13), 0.8(R≥14)이다.

### 3.2 test 결과 (paired, `analysis/lf_v6/paired_test.json`)

| R | nat mix/ser [CI] | sol mix/ser [CI] |
|---|---|---|
| 6 | 0.833 [0.810, 0.857] | 0.769 [0.726, 0.829] |
| 8 | 0.854 [0.819, 0.891] | 0.853 [0.760, 0.964] |
| 10 | 0.935 [0.876, 0.999] | 1.036 [0.749, 1.503] |
| 12 | 1.010 [0.866, 1.260] | 0.997 [0.780, 1.181] |
| 14 | 0.965 [0.940, 0.987] | 0.982 [0.881, 1.056] |

- mix의 이득은 recurrent step 0.36개 수준이다(R8 nat). mix{R} vs serial{R+2}는 1.2–2.3이다.
- **aggressive stride와의 연결:** 상대 이득은 R이 작을수록 크다. R6에서 nat 17%, sol 23%이다. stride를 공격적으로 줄일수록 mix의 가치가 크다.

### 3.3 Approximate KV (`findings/lf_v6_huginn_kv.md`)

- dev R8, exact-KV oracle 분해:
  - lxe는 exact KV 이득의 29–36%만 회수한다.
  - 남은 이득의 70–76%는 V에 있고, 54–66%는 layer 0에 있다.
- lxe 계수에 K/V gain 0.75–2배를 곱해도 개선이 없다(±2%). lxe가 회수하지 못한 부분은 크기가 아니라 방향 오차이다. 스칼라 보정으로는 닫히지 않는다.
- 최종 hidden을 좋게 만드는 것(mix)이 lxe의 상한을 올리는 유일하게 확인된 경로였다.

## 4. Ouro

### 4.1 방향 선택적 회복 (`findings/lf_v6_ouro_direction_recovery.md`)

- 1.4B nat, exact history에서 오차 방향별 최종 gain(d=1):
  - 궤적 접선 방향 0.14, radial 0.28
  - random 0.70, dominant 1.08
- 2.6B에서는 random 방향이 1.39로 증폭된다.
- history를 근사해도 gain은 거의 같다. history가 없으면 gain이 1을 넘는다(최대 2.7). 회복은 history attention을 통해 일어나며, history가 정확할 필요는 없다.
- 회복에는 업데이트 뒤에 정확히 실행되는 loop가 하나 이상 남아 있어야 한다. 그래서 이 메커니즘은 3-round 이상에서만 쓸 수 있다.

### 4.2 V2 Corrector가 성공한 이유와 한계 (`findings/lf_v6_ouro_corrector.md`)

- ret은 3-round 안에서 오차를 회복 가능한 방향(접선)에 둔다.
  - test에서 같은 schedule의 Jacobi 대비 KL이 1.4B는 31–33%, 2.6B는 42–49% 줄었다.
- 그러나 window overlap이 live slot을 늘린다. 그래서 같은 3 loop를 정확히 실행하는 path013보다 1.66배 느리고, KL은 같거나 나쁘다.
- **방향 corrector는 실제로 작동하지만, 정확한 loop subset이라는 더 단순한 baseline을 넘지 못한다.**

### 4.3 2-round folding과 학습 gate (`findings/lf_v6_training_gate.md`)

- 2-round로 4-loop 효과를 보존할 수 없다.
  - 건너뛴 loop의 기여는 관측 가능한 방향과 직교한다.
  - 학습 predictor(5.8M 파라미터, 3 seed, 선형/MSE 대조군)는 사전 선언한 실패 기준 1과 2에 모두 해당했다.
  - 선형 대조군이 MLP와 같거나 더 나았다. 진단에서도 offline과 배포에서 똑같이 실패했다.
- 정보 장벽의 근거:
  - 방향을 맞히지 못하면 같은 크기의 보정도 이득이 거의 없다.
  - F를 한 번 더 평가하지 않고는 빠진 정보를 얻을 수 없다.

### 4.4 KV (`findings/lf_v6_ouro_kv.md`)

- P3 map(V 공유)은 회복 메커니즘을 깨지 않는다. 다만 KV 오차가 최종 KL에 직접 더해진다.
- oracle로 보면 V가 KV 이득의 49–81%를 설명한다. layer group별로는 40% 이하이다.
- test 결과:
  - fullt(full KV, 4-loop)는 seq(P3)와 latency가 같고 KL은 0.067–0.092배이다.
  - P3 map이 주는 것은 KV 메모리 25% 절감뿐이다.
- O4 path 선택:
  - loop 0과 마지막 loop는 필수이다(빼면 KL 10–40배).
  - 3-loop에서는 path013이 path023보다 test 4칸 모두에서 4–38% 낫다.

## 5. Frontier와 robustness (`findings/lf_v6_frontier_robustness.md`)

| 모델 | ctx2048 B1 (ms, KL nat) | ctx2048 B32 |
|---|---|---|
| Huginn native | 59.10 ms | OOM(B32 전 ctx, B16 ctx3328) |
| Huginn mix8 / r8lxe | 13.87 / 13.83 ms, 1.67e-2 / 1.96e-2 | 31.31 / 31.33 ms |
| Ouro 1.4B path03 / path013 / fullt / native | 8.01 / 11.94 / 15.92 / 25.80 ms, KL 0.140 / 2.52e-2 / 7.2e-4 / 0 | 16.25 / 24.35 / 32.45 / 119.88 ms |
| Ouro 2.6B path03 / path013 / fullt / native | 15.87 / 23.69 / 31.61 / 55.43 ms, KL 7.58e-2 / 1.81e-2 / 7.5e-4 / 0 | 32.28 / 48.60 / 64.48 / 239.46 ms |
| Dory r2 / r3 / seq / native | 19.16 / 25.26 / 31.38 / 36.76 ms, KL 5.86e-3 / 4.46e-3 / 4.39e-3 / 0 | 23.42 / 31.09 / 38.74 / 46.96 ms |

- mix8은 모든 B(1, 2, 4, 8, 16, 32) × ctx(512, 2048, 3328) × 패널에서 serial+lxe 보간선 대비 0.83–0.88이다. 36칸 중 34칸에서 측정 Pareto이다.
- lane 방법은 B에 따라 0.82–1.21로 흔들린다.
- Ouro의 Pareto 집합은 모든 칸에서 {path03, path013, fullt, native}이다.

## 6. 해석

1. **Huginn에서 "좋은 predictor"는 학습된 예측기가 아니다.** 이미 가진 두 근사(s0, pf)를 섞은 시작점이다. V5의 parallel lane 이득은 대부분 이 보간으로 설명되고, 단일 lane 비용으로 얻을 수 있다.
2. **Huginn KV 보정의 한계는 hidden 품질에 묶여 있다.** lxe를 키우거나 바꾸는 것보다 최종 hidden을 좋게 하는 쪽이 효과적이다.
3. **Ouro의 방향 회복은 실재하지만, Method로서의 가치는 schedule 비용에 막힌다.** 같은 latency에서 "정확히 실행한 loop 수"가 품질을 결정한다. 그래서 approximate loop나 overlap window는 지배된다.
4. **Ouro에서는 2-round로 4-loop 효과를 보존할 수 없다.** 이것은 학습으로도 넘지 못한 정보 한계이다. 이 구조에서는 Method가 아니라 depth 선택 정책(path03 / path013 / fullt)이 실제 답이다.

## 7. Method 함의 (동결 결론)

- **Huginn:** mix + lxe를 기본 실행기로 쓴다.
  - R6–10에서 serial을 대체한다. R≥12에서는 serial과 같다.
  - 동결 schedule: mw 0.5 / 0.6 / 0.8, lxe gain 1.
- **Ouro:** latency 예산에 따라 path03 → path013 → fullt를 고른다. 모두 full KV이고, P3 map은 메모리가 제약일 때만 쓴다. 2-round와 window corrector는 쓰지 않는다.
- **학습:** Ouro 2-round predictor 학습은 gate에서 실패했다. 추가 학습은 정당화되지 않는다. Huginn에는 학습이 필요 없었다.

## 8. 미해결 / 범위 밖

- Huginn의 B별 lane/mix 전환 정책: 측정만 했고 동결하지 않았다.
- Ouro split K/V map(V만 정확): engine 변경이 필요하며 구현하지 않았다.
- free-running AR과 task metric, main merge, final method lock: AGENTS에 따라 별도 승인이 필요해서 하지 않았다.
- long 패널은 dev만 있다.
