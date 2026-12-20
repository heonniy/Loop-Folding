# LF V5 Q4 — 진짜 병렬 folding: parallel lane 정보가 품질을 더하는가

상태: Huginn 결과는 V5 dev(48문서 × nat/sol, N=256), fresh test(96문서, 동결 후 1회), H200 독점 GPU timing이다. Ouro는 `findings/lf_v5_ouro_corrector_bridge.md`에 따로 정리했다.
코드:
- `Rig5.run_sv`(`src/loopfold/lf_v5_rig.py`)
- `scripts/lf_v5_q4a_offline.py`, `scripts/lf_v5_q4h_offline.py`
- `scripts/lf_v5_frontier.py`, `scripts/lf_v5_bench.py`

동결 기록: `configs/lf_v5/freeze.json`(code commit 9b0e01d).

## 1. 방법 (Huginn D32, last map, parameter-free)

R round 예산에서 M개 lane이 같은 last-map 반복 x ← G(x)를 R−1 round 동안 병렬로 실행한다. lane마다 하나의 grouped backbone call을 쓴다. 이후:

1. lane-Anderson으로 결합한다. 마지막 residual들의 affine 결합 노름을 최소화하는 가중치 c를 쓴다: c = argmin ‖Σ c_m (G(x_m) − x_m)‖, Σc = 1.
2. 결합된 상태에서 **실제 마지막 round**를 실행하고, 그 출력과 KV를 commit한다.

lane 시작점:
- `s0`: native noise.
- `s0b`: 독립된 native noise.
- `pf`: 직전 token의 최종 상태.

Corrector 정의와의 관계:
- 두 lane의 (x_m, G(x_m)) 쌍은 실제 backbone 응답이다. T(d) = G(x + d) − G(x)를 multisecant로 추정하는 것과 같다.
- 마지막 round의 실제 G가 결합 오차를 수축시킨다. 그래서 terminal correction이 아니다.
- predictor = 시작점 선택(pf), corrector = 실제 lane 응답을 이용한 secant 결합이다.

## 2. 같은 round 수에서의 효과와 정보 제거 ablation (dev)

| R=8 | 구성 | nat KL | sol KL | 해석 |
|---|---|---|---|---|
| serial (r8) | 1 lane | 2.31e-2 | 2.62e-2 | 기준 |
| l2s8 | s0+s0 (동일 lane) | 2.31e-2 | 2.64e-2 | 정보 없음 → serial과 같음(executor 검증) |
| l2x8 | s0 + **다른 token의** pf | 2.26e-2 | 2.53e-2 | 분포는 맞지만 이 token의 정보가 없음 → 거의 무효 |
| l2n8 | s0 + s0b | 2.09e-2 | 2.46e-2 | 독립 시작점만 → 약간 이득(−9% / −6%) |
| pf8 | pf 단독 (warm start) | 2.49e-2 | 2.35e-2 | 단독 warm start는 이득 없음 |
| **l2q8** | s0 + pf | **1.93e-2** | **1.94e-2** | **−16% / −26%** |
| **l3q8** | s0 + s0b + pf | **1.84e-2** | **1.88e-2** | −20% / −28% |
| l2qx8 | s0 + pf + last-KV 보정 | **1.76e-2** | **1.78e-2** | −24% / −32% |
| serial r9 | R+1 | 1.49e-2 | 1.68e-2 | 한 round 더 |

R=10 dev 결과:
- serial 9.94e-3 / 1.16e-2
- l2q10 8.98e-3 / 8.91e-3
- l3q10 8.24e-3 / 8.44e-3
- l2qx10 8.35e-3 / 7.99e-3
- r11 7.38e-3 / 7.86e-3

R=12 dev 결과:
- serial 5.92e-3 / 5.14e-3
- l3q12 4.70e-3 / 4.00e-3
- l2qx12 4.85e-3 / 3.78e-3
- r13 4.79e-3 / 3.42e-3

**정보 제거로 확인한 인과:**
- 이득은 "lane을 하나 더 돌렸다"에서 오지 않는다(l2s = serial).
- "아무 in-distribution 상태"에서 오지도 않는다(l2x ≈ serial).
- **이 token의 직전 최종 상태와 native 시작점의 조합**에서 온다.
- pf 단독은 이득이 없다. 두 시작점의 오차에 공통 성분이 크지만(cos 0.78–0.84, Q4a offline), 남은 독립 성분을 lane 결합이 상쇄한다.

## 3. 같은 지연시간에서의 비교 (dev 품질, H200 BF16 timing)

방법 (`scripts/lf_v5_frontier.py`):
- serial r8–r13의 측정 latency와 KL로 log-KL을 선형 보간한다.
- 각 lane 방법과 같은 latency의 serial KL을 계산하고, 그 KL을 lane 방법의 KL로 나눈다. 값이 1보다 크면 lane 방법이 depth reduction보다 좋다.

ctx 2048 결과:

| method | panel | B1 | B2 | B4 | B8 | B16 | B32 |
|---|---|---|---|---|---|---|---|
| l3q8 | nat | 0.95 | 1.16 | 1.13 | 1.09 | 1.11 | 0.89 |
| l3q8 | sol | 1.05 | 1.29 | 1.25 | 1.22 | 1.24 | 0.99 |
| l3q12 | nat | 1.04 | 1.18 | 1.15 | 1.27 | 1.14 | 1.05 |
| l2q8 | nat | 0.92 | 1.15 | 1.08 | 1.04 | 1.17 | 1.09 |
| l2q8 | sol | 1.03 | 1.30 | 1.22 | 1.18 | 1.32 | 1.22 |
| l2qx10 | sol | 0.97 | 1.24 | 1.18 | 1.15 | 1.26 | 1.20 |

latency 예시(ctx 2048, ms/token):

| B | r8 | l2q8 | l3q8 | r9 |
|---|---|---|---|---|
| 1 | 13.41 | 14.28 | 14.32 | 14.84 |
| 8 | 18.38 | 18.99 | 18.99 | 20.36 |
| 32 | 30.85 | 31.37 | 32.66 | 33.17 |

lane 하나를 추가하는 비용은 B1에서 serial 한 round의 약 60%, B8에서 약 30%다.
- B1에서는 결합 오버헤드(작은 solve와 launch) 때문에 거의 비긴다(0.92–1.05).
- B2–B16에서는 같은 latency에서 serial보다 KL이 5–32% 낮다.
- B32에서는 lane 3개가 compute-bound가 되어 이득이 줄거나 역전된다(l3q8 0.89–0.99). 2-lane은 B32에서도 1.09–1.22다.

## 4. 시도했으나 실패한 lane 정보 (같은 round, 실제 lane 상태만 사용)

- **e-homotopy lane** (e × 1.25 – 3 lane에서 α=1로 외삽): R=8 serial 0.137 → 선형 0.16–0.27, 2차 0.155. 모든 lane의 oracle span도 0.133(serial R+1 0.104)이다. 실패.
- **lane 평균(avg)**: aaL보다 항상 나쁘다(l2a8 1.97e-2 vs l2q8 1.93e-2).
- **시간 방향 Anderson / Aitken**: offline 오차 0.57(serial 0.13). 진동 수렴(update cos −0.3) 때문이다. 실패.
- **Ouro 2-round skip predictor / terminal readout**: bridge 문서 참고. 실패.

## 5. Fresh test 확인 (동결 후 1회, 96문서 × panel, 문서 paired bootstrap 2000회)

ratio = 방법 KL ÷ 기준 KL이다. 괄호는 95% CI다.

| 비교 | nat | sol |
|---|---|---|
| l2s8 / r8 (동일 lane, executor 검증) | 1.001 [0.999, 1.003] | 1.001 [1.000, 1.003] |
| l2x8 / r8 (다른 token pf) | 0.968 [0.947, 0.988] | 0.911 [0.866, 0.958] |
| l2n8 / r8 (native 시작점 2개) | 0.927 [0.913, 0.942] | 0.955 [0.925, 0.987] |
| **l2q8 / r8** | **0.840 [0.810, 0.868]** | **0.804 [0.749, 0.862]** |
| **l2q8 / l2x8 (올바른 pf의 정보)** | **0.868 [0.841, 0.898]** | **0.882 [0.830, 0.938]** |
| l3q8 / r8 | 0.811 [0.783, 0.840] | 0.796 [0.730, 0.870] |
| **l2qx8 / r8 (lane + last-KV)** | **0.758 [0.731, 0.784]** | **0.730 [0.672, 0.790]** |
| l2qx10 / r10 | 0.830 [0.788, 0.873] | 0.786 [0.691, 0.931] |
| l2qx12 / r12 | 0.892 [0.824, 0.983] | 0.855 [0.710, 1.098] |
| l2q8 / r9 (serial 한 round 추가) | 1.297 [1.228, 1.368] | 1.270 [1.160, 1.380] |
| l2qx10 / r11 | 1.119 [1.062, 1.187] | 1.134 [1.007, 1.342] |

test KL(nat / sol):
- R8: r8 2.55e-2 / 2.14e-2, l2q8 2.14e-2 / 1.72e-2, l2qx8 1.93e-2 / 1.56e-2, r9 1.65e-2 / 1.36e-2
- R10: r10 1.13e-2 / 8.81e-3, l2qx10 9.41e-3 / 6.93e-3, r11 8.41e-3 / 6.11e-3

dev 결론이 모두 재현되었다.
- 같은 round 기준 −16 ~ −27%다.
- 이득의 인과 원천은 이 token의 pf 정보다(l2q / l2x = 0.87–0.88).
- serial R+1보다는 나쁘다.

test 품질로 다시 계산한 같은 지연시간 비교(ctx 2048, 1보다 크면 lane이 우세):

| method | panel | B1 | B2 | B4 | B8 | B16 | B32 |
|---|---|---|---|---|---|---|---|
| l2q8 | nat | 0.92 | 1.14 | 1.08 | 1.04 | 1.16 | 1.08 |
| l2q8 | sol | 0.94 | 1.19 | 1.12 | 1.08 | 1.21 | 1.12 |
| l2qx8 | nat | 0.90 | 1.13 | 1.07 | 1.04 | 1.18 | 1.02 |
| l3q8 | sol | 0.94 | 1.16 | 1.13 | 1.09 | 1.11 | 0.88 |
| l2qx10 | nat | 0.89 | 1.07 | 1.03 | 1.01 | 1.08 | 1.04 |
| l2qx12 | nat | — | 1.01 | 0.99 | 0.96 | 1.04 | 0.98 |

같은 지연시간 기준 우위는 공격적인 stride(R8)의 B2–B32에서 4–22%다. R10에서는 0–15%, R12에서는 거의 없다. B1에서는 6–11% 손해다.
주의: B2에서는 serial 측정값이 상대적으로 느리다(r8 B1→B2 +1.38 ms, l2q8 +0.66 ms). 그래서 B2 이득은 kernel 선택 효과가 섞였을 수 있다.

## 6. 해결된 문제와 남은 문제

해결된 문제:
- **Huginn D32에서 실제로 정보를 주는 parallel lane 방법**(pf + native start, 실제 lane 응답 secant 결합 + 실제 마지막 round)을 만들었다. 정보 제거 ablation으로 인과를 확인했다.
- 같은 round 기준 −16 ~ −32%다.
- 같은 latency 기준 B2–B16에서 serial depth reduction보다 좋다.

남은 문제:
- B1과 B32에서는 이득이 작거나 없다.
- 같은 round 기준으로는 여전히 serial R+1이 더 좋다. lane의 정보량은 "round 하나의 약 절반"이다.
- lane 수를 3개보다 늘리는 것과 학습형 결합은 시도하지 않았다.
- lane 결합 가중치(aaL)의 B1 오버헤드를 줄이는 구현 최적화(closed form)가 남아 있다.
