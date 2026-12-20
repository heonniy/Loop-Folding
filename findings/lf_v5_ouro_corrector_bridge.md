# LF V5 — Ouro corrector bridge: Full KV → First2+Last(P3) → 2-round

상태: 품질은 V5 dev(48문서 × nat/sol, N=256)이고, fresh test(96문서)는 `RESULTS_LF_V5.md` §Test에 있다. 지연시간은 H200 BF16, 독점 GPU에서 측정했다(`results/lf_v5/bench/bench_ouro*.json`).
V2 corrector는 수정 없이 재사용했고 fitted 상태다.
- `ret`: in-round A-form. corrop v3 prior `$LF_RAW/corrop/v3/profiles/{m}_a.pt`.
- `h2`: commit-time hidden correction. `$LF_RAW/lf_v2/profx2/{m}_s13_12.pt`.

## 1. 단계별 품질 (KL vs native 4-loop)

| 단계 | executor | 14t nat | 14t sol | 26t nat | 26t sol |
|---|---|---|---|---|---|
| 기준: full map 4 loop | fullt | 7.3e-4 | 4.8e-4 | 7.4e-4 | 3.8e-4 |
| 기준: P3 map 4 loop | seq | 1.03e-2 | 6.5e-3 | 1.03e-2 | 3.9e-3 |
| **Full KV** 3-round `1:1/3:2` | jac | 2.15e-2 | 6.6e-3 | 1.63e-2 | 5.1e-3 |
| | ret | **1.69e-2** | 5.1e-3 | **1.18e-2** | **3.0e-3** |
| | h2 | **1.69e-2** | **4.9e-3** | 1.20e-2 | 3.2e-3 |
| **P3** 3-round `1:1/3:2` | jac | 3.83e-2 | 1.48e-2 | 3.25e-2 | 1.22e-2 |
| | ret | 2.59e-2 | 9.8e-3 | 1.86e-2 | 6.1e-3 |
| | h2 | 2.70e-2 | 1.07e-2 | 2.25e-2 | 7.9e-3 |
| P3 3-loop depth reduction | path013 | 2.66e-2 | 9.6e-3 | 1.76e-2 | 5.5e-3 |
| **2-round** `1:1/3:1` (P3) | jac | 0.144 | 3.61e-2 | 7.40e-2 | 2.28e-2 |
| | h2 | 0.147 | 3.62e-2 | 7.41e-2 | 2.28e-2 |
| P3 2-loop depth reduction | path03 | 0.146 | 3.98e-2 | 7.67e-2 | 2.43e-2 |

V2 corrector가 재현되었다. Full KV 3-round에서 ret/h2는 jac 대비 ×0.72–0.79(nat), ×0.59–0.77(sol)이다. V2 test에서 보고된 ×0.68–0.70과 같은 범위다.

### 1.1 Fresh test 확인 (96문서, 문서 paired bootstrap)

| 비교 | 14t nat | 14t sol | 26t nat | 26t sol |
|---|---|---|---|---|
| Full KV: ret / jac | 0.799 [0.780, 0.818] | 0.731 [0.686, 0.775] | 0.737 [0.709, 0.764] | 0.569 [0.533, 0.606] |
| P3: ret / path013 | 1.009 [0.968, 1.048] | 1.042 [0.945, 1.164] | **1.168 [1.087, 1.281]** | **1.268 [1.190, 1.347]** |
| 2-round: h2 / path03 | 1.004 [0.997, 1.009] | 0.959 [0.938, 0.979] | 0.971 [0.954, 0.985] | 0.932 [0.914, 0.949] |

test KL:
- 14t nat: fullt 7.8e-4, seq 1.22e-2, Full KV ret 1.77e-2, P3 ret 2.79e-2, path013 2.77e-2, 2-round 0.155–0.159.
- 26t nat: Full KV ret 1.23e-2, P3 ret 2.22e-2, path013 1.90e-2, 2-round 8.2e-2.

2-round에서 h2가 path03보다 3–7% 좋은 것(sol, 26t)은 corrector 효과가 아니다. 같은 executor의 jac와 h2가 같고(예: 14t sol 3.47e-2 vs 3.46e-2), 차이는 KV map(0_1_3_3 vs 0_3_3_3)에서 온다.

## 2. 지연시간 (ouro14t, ctx 2048, ms/token; 모든 baseline을 같은 phys executor로 맞춤)

| executor | B1 | B8 | B32 | B32 peak memory |
|---|---|---|---|---|
| fullt (full map 4 loop) | 15.86 | 21.32 | 32.46 | 66.0G |
| seq (P3 4 loop) | 15.85 | 21.33 | 32.40 | 49.9G |
| Full KV 3-round h2 | 14.95 | 21.49 | 39.17 | 66.0G |
| P3 3-round jac / h2 | 14.02 / 14.23 | 19.03 / 19.24 | 31.85 / 32.11 | 49.9G |
| path013 | 11.93 | 16.03 | 24.37 | 49.9G |
| 2-round (s13_11 phys = D4 `c`) | 9.05 | 12.26 | 20.10 | 49.9G |
| HF native 4 loop (참고, 구현 비교용) | 27.68 | 46.89 | 119.93 | 66.6G |

공정성 수정: V4 bench의 P3 3-round(`pruned` 경로)는 19.76 ms(B1)였다. 같은 schedule을 phys 경로로 돌리면 14.02 ms다. 이후 비교는 모두 phys 경로 기준이다.

## 3. 해석

1. **Full KV:** V2 corrector는 동작한다(jac 대비 −21 ~ −42%). 그러나 3-round(B1 14.95 ms)는 4-loop full map(15.86 ms, KL 7.3e-4)보다 6%만 빠르고 KL은 23배 나쁘다. 지연시간 이득이 거의 없다. 결합 3-lane round가 serial round보다 비싸기 때문이고, B32에서는 오히려 느려진다(39.2 vs 32.5 ms).
2. **P3:** KV map 자체의 바닥이 1.0e-2(×14)다(Q3). 3-round corrector(ret 2.59e-2)는 같은 P3에서 depth reduction(path013 2.66e-2)과 같은 품질인데 지연시간은 path013이 19% 짧다(11.93 vs 14.23 ms). **P3에서 V2 corrector는 depth reduction에 지배당한다.** 26t는 path013이 더 좋다(1.76e-2 vs 1.86e-2).
3. **2-round:** 모든 deployable 방법이 depth reduction(path03)과 같은 수준이다. V4 결론("2-round 실패는 KV sharing이 아니라 hidden 근사 자체")을 그대로 확인했다. V5 진단이 그 구조를 더 분해한다(아래 §4).

## 4. D4: 2 round로 4-loop 효과를 보존할 수 있는가 — V5 진단

executor는 `Rig5.run_d4`다.
- R1: F0(h0) → h1.
- R2: lane F1(h1), F2(p2), F3(p3)를 grouped call 하나로 실행한다.
- 보정 사슬: z3 = y3 + A2(h2 − p2), final = y4 + A3(z3 − p3).
- 동치 확인: `none:none`은 V4 `1:1/3:1`과 같은 KL을 준다(0.161, fit 4문서).

| 진단 (ouro14t nat, fit 4문서 N48 또는 dev 8문서 N64) | KL | 의미 |
|---|---|---|
| 보정 없음 (p = h1) | 0.161 / 0.100 | V4 2-round와 같다 |
| hidden을 정확한 seq로 대체 (oracle), bank3 KV는 lane | 4.47e-2 (FP32 4.13e-2) | hidden이 완벽해도 stale KV 비용으로 seq의 약 3배가 남는다 |
| 1차 응답 A = 정확한 J·d (유한차분 oracle) | 2.78 (FP32 central 0.74–) | 2-loop 변위에서는 국소 선형화가 무보정보다 훨씬 나쁘다 |
| 마지막 단계만 1차 oracle + radial retraction | 0.42–0.51 | retraction으로도 구할 수 없다 |
| fitted skip predictor p_k(h0, h1) (ridge, held-out 상대오차 h3 0.68 → 0.56) | 0.27–0.37 | L2로 더 가까워도 off-manifold 입력이라 F3(p)가 나빠진다 |
| 같은 predictor + 정확한 hidden | 7.2e-2 | lane KV가 off-manifold 입력에서 나와 더 나쁘다 |
| fitted terminal readout: {h1, h2, F3(h1)} 또는 R1에 lane F1(h0), F3(h0) 추가 | 상대오차 0.222 → 0.212 (held-out) | 추가 lane에 h4에 대한 선형 정보가 거의 없다 |
| last-bank K/V 보정 (`@lv0` / `@lv=1`) | 0.0995 / 0.361 | 깊은 layer 비선형이 지배한다 |

결론:
- Ouro는 loop마다 상태가 상대 0.57–0.69씩 바뀌고 자기회복 수축이 없다.
- 그래서 R2의 lane이 받을 수 있는 입력(h0, h1, 또는 그 선형 조합)으로는 F3(h3)에 해당하는 응답을 만들 수 없다.
- **두 번의 순차 backbone 실행으로 4-loop 효과를 보존한다는 목표는 이번 범위(경량 calibration, 학습 없음)에서 달성되지 않았다.** 달성 가능한 2-round 품질은 depth reduction 수준(0.144 / 3.6e-2, 14t)이다.

## 5. 해결된 문제와 남은 문제

해결된 문제:
- V2 corrector가 V5 데이터에서 재현됨을 확인했다(Full KV).
- P3에서 corrector가 depth reduction과 동률이고 더 느리다는 것을 보였다.
- 2-round의 오차를 세 가지로 분리했다: hidden 근사, stale bank-3 KV(약 3배), 비선형성(1차 A 실패).
- baseline 구현을 공정하게 맞췄다(P3 3-round 19.8 → 14.0 ms).

남은 문제:
- 2-round로 4-loop를 보존하려면 상태를 크게 옮기는 비선형 predictor가 필요해 보인다. 예를 들면 작은 학습형 skip 모듈이다. 학습 금지 범위 밖이라 시도하지 않았다.
- Ouro에서 hidden 근사와 무관하게 KV sharing 바닥(1.0e-2)을 낮추는 방법은 아직 없다.
