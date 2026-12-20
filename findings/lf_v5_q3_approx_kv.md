# LF V5 Q3 — KV sharing와 근사 hidden에서 만든 KV

상태: V5 dev split(48문서 × nat/sol, N=256) 결과다. Ouro D4 진단은 fit 4문서 또는 dev 8문서 smoke다. fresh test 확인은 `RESULTS_LF_V5.md`에 있다.
자료:
- `analysis/lf_v5/s0_dev.json`, `analysis/lf_v5/q4s_dev.json`
- `Rig5.commit`(`@lv` arm), `Rig4.commit`(`lxe`)

## 1. Huginn Last KV (`lxe`: last bank K/V를 최종 상태 projection으로 보정)

V4의 last-KV 보정을 재측정했다. 두 가지를 함께 본다.
- 근사 hidden(serial truncation)에서 만든 KV를 보정하는 효과.
- hidden 보정(병렬 lane 결합)과의 관계.

| R | panel | serial jac | serial + lxe | lane l2q | lane + lxe (l2qx) |
|---|---|---|---|---|---|
| 8 | nat | 2.31e-2 | 2.07e-2 (−10%) | 1.93e-2 (−16%) | **1.76e-2 (−24%)** |
| 8 | sol | 2.62e-2 | 2.33e-2 (−11%) | 1.94e-2 (−26%) | **1.78e-2 (−32%)** |
| 10 | nat | 9.94e-3 | 9.37e-3 (−6%) | 8.98e-3 (−10%) | **8.35e-3 (−16%)** |
| 10 | sol | 1.16e-2 | 1.07e-2 (−8%) | 8.91e-3 (−23%) | **7.99e-3 (−31%)** |
| 12 | nat | 5.92e-3 | 5.54e-3 (−6%) | 5.18e-3 (−12%) | **4.85e-3 (−18%)** |
| 12 | sol | 5.14e-3 | 4.51e-3 (−12%) | 4.05e-3 (−21%) | **3.78e-3 (−26%)** |
| 16 | nat | 3.07e-3 | 3.02e-3 (−2%) | — | — |
| 32(seq) | sol | 1.04e-3 | 8.3e-4 (−20%) | — | — |

fresh test(96문서, paired):
- lxe / serial: R8 0.889 / 0.894, R10 0.919 / 0.929, R12 0.919 / 0.905 (nat / sol, 모두 CI가 1 미만).
- lane + lxe / serial: R8 0.758 / 0.730, R10 0.830 / 0.786.

해석:
- KV 보정과 hidden 보정은 거의 **곱셈적으로(독립적으로) 더해진다**. 예: R8 nat에서 0.90 × 0.84 ≈ 0.75, 실측 0.76.
- lane 결합은 마지막 실제 round의 입력을 개선하고, 그 round가 KV를 만든다. 따라서 lane 결합 자체가 "근사 hidden에서 만든 KV"의 품질도 올린다. lxe는 남은 마지막-loop 입력과 최종 상태 사이의 불일치를 projection으로 메운다.
- R이 커질수록 lxe 이득은 줄어든다(R16: −2%). 자기회복(Q1)이 last-loop 입력과 최종 상태의 차이를 이미 줄이기 때문이다.

## 2. Ouro Last V (bank 3)와 KV sharing 비용

### 2.1 KV sharing(P3 = First2+Last map) 자체의 비용

4-loop serial 실행에서 KV map만 바꾸면 비용이 크다.

| 모델 / panel | full map KV (fullt) | P3 map (seq, 4 loop serial) | 배수 |
|---|---|---|---|
| ouro14t nat | 7.3e-4 | 1.03e-2 | ×14 |
| ouro14t sol | 4.8e-4 | 6.5e-3 | ×13 |
| ouro26t nat | 7.4e-4 | 1.03e-2 | ×14 |
| ouro26t sol | 3.8e-4 | 3.9e-3 | ×10 |

3-round V2 corrector(`ret`)에서 KV 비용(Full KV → P3)을 따로 보면 다음과 같다.

| 모델 / panel | Full KV | P3 | 배수 |
|---|---|---|---|
| 14t nat | 1.69e-2 | 2.59e-2 | ×1.5 |
| 14t sol | 5.1e-3 | 9.8e-3 | ×1.9 |
| 26t nat | 1.18e-2 | 1.86e-2 | ×1.6 |
| 26t sol | 3.0e-3 | 6.1e-3 | ×2.0 |

해석: Ouro에서는 hidden 근사보다 **KV sharing(P3) 자체가 seq 기준 오차의 대부분**을 만든다. 4-loop를 정확히 돌려도 1.0e-2가 남는다. hidden corrector는 이 바닥을 낮출 수 없다.

### 2.2 2-round에서 stale bank-3 KV의 비용 (oracle 진단, deployable 아님)

D4 2-round executor에서 진단 oracle로 hidden을 정확한 seq 상태로 바꿔도 KL은 4.47e-2(BF16), 4.13e-2(FP32)다. 이때 bank 3의 KV는 여전히 lane F3(h1)에서 온다. seq는 1.30e-2다(fit 4문서, ouro14t nat).
즉 2-round에서는 hidden을 완벽히 맞춰도 **KV만으로 seq 대비 약 3배의 오차**가 남는다.

### 2.3 Last-bank K/V 보정 시도 (`@lv`, parameter-free, backbone 호출 없음)

보정식은 committed K/V += g·(proj_l(xc[D−1]) − proj_l(evin[D−1]))다. 여기서 proj_l은 layer l의 norm + K/V projection이다. layer 0에서는 정확하고, 그보다 깊은 layer에서는 1차 근사다.

| executor (ouro14t nat dev 8문서, N=64) | 보정 없음 | layer 0만 (정확) | 전 layer g=1 |
|---|---|---|---|
| 3-round `1:1/3:2` jac (입력 변화 0.21) | 3.12e-2 | 3.13e-2 | 3.82e-2 (악화) |
| 2-round D4 `c` (입력 변화 1.05) | 0.100 | 0.0995 | 0.361 (악화) |

해석:
- layer 0의 K/V를 정확히 다시 계산해도 효과가 없다. 따라서 bank-3 KV 오차는 **깊은 layer의 비선형 경로**에서 생긴다.
- residual-stream 1차 proxy는 오히려 해롭다.
- Huginn에서 lxe가 효과적인 이유는 adapter와 core 입력이 같고, last-loop 입력과 최종 상태의 차이가 작아서 선형 영역에 있기 때문이다(R8에서 상대 약 0.17). Ouro 2-round에서는 그 차이가 상대 1.0 수준으로, 선형 영역을 벗어난다.

## 3. hidden 보정 및 자기회복과의 관계

- **Huginn:** 자기회복이 강하다(수축 0.73/loop). 그래서 KV 오차의 대부분은 last bank의 마지막 입력 불일치에서 오고, 이것은 작고 선형적이라 보정할 수 있다. hidden 보정과 KV 보정은 독립적으로 더해진다.
- **Ouro:** loop마다 상태가 상대 0.57–0.69씩 바뀐다(Q4b trace). 자기회복 수축이 없고 KV sharing 비용이 지배적이다. 그래서 hidden 보정(ret/h2)은 Full KV에서 ×0.79의 효과를 내지만 P3에서는 depth reduction(path013)과 같은 수준에 머문다(2.59e-2 vs 2.66e-2).

## 4. 해결된 문제와 남은 문제

해결된 문제:
- Huginn에서 KV 보정과 hidden 보정이 더해진다는 것을 정량화했다(같은 round에서 −24 ~ −32%).
- Ouro에서 KV sharing 비용(×10–14)과 2-round stale KV 비용(×3, oracle hidden 상태)을 분리했다.
- Ouro 1차 KV 보정이 실패한다는 것을 확인했다.

남은 문제:
- 깊은 layer K/V의 근사 방법은 아직 없다. layer별 fitted gain, 또는 lane 응답에서 K/V를 직접 다시 쓰는 방법이 후보다.
- full backbone refresh 없이 Ouro bank-3 KV를 개선하는 deployable 방법은 찾지 못했다.
