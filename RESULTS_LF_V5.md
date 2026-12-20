# RESULTS — LF V5: Recovery-guided parallel folding

- 계획: `docs/LF_V5_RECOVERY_GUIDED_PARALLEL_FOLDING.md` (2cf5f26)
- 브랜치: `exp/cat1f-error-profiling-h200`
- 동결: `configs/lf_v5/freeze.json` (code 9b0e01d, test 실행 전 commit 28483ff)
- 데이터: V5 split(roles_sha256 `dccd8ff2…`, 이전 V1–V4의 모든 문서와 family 제외). nat/sol 각각 fit 48 / dev 48 / test 96, long 24.
- 지표: native full-depth 대비 다음 token KL(평균). 신뢰구간은 문서 bootstrap, 비교는 같은 문서에 대한 paired bootstrap(2000회)이다.
- 지연시간: H200 BF16, 독점 GPU, whole-token decode, B 1–32.

방법 성격 표기:
- **parameter-free:** lane 결합(aaL), `@lv`.
- **fitted:** lx_uni gain(lf_v2), Ouro ret/h2 profile(lf_v2 / corrop v3), Ouro skip predictor와 terminal readout(V5 fit split).

진단 전용(deployable 아님): oracle hidden, 유한차분 Jacobian, terminal readout.

세부 내용은 findings 파일에 있다.
- `findings/lf_v5_q1_injection_geometry.md`
- `findings/lf_v5_q2_late_correction.md`
- `findings/lf_v5_q3_approx_kv.md`
- `findings/lf_v5_q4_parallel_information.md`
- `findings/lf_v5_ouro_corrector_bridge.md`
- `findings/lf_v5_frontier.md`

## 확립된 사실 (fresh test 또는 정량 진단으로 확인)

### Q1. Huginn 자기회복 (FP32 진단, fit split)

- **e의 크기 → 수축률.** loop당 수축률은 e×1에서 0.73, e×2에서 0.52, e×0.5에서 0.90이다. e×0이면 수렴하지 않는다.
- **e의 방향 → attractor.** norm을 맞춘 다른 방향 e도 같은 속도(0.72–0.76)로 수렴하지만, drift 1.2–1.34만큼 떨어진 다른 attractor로 가고 KL은 5–7이다.
- update와 W_e e의 cos은 첫 loop에서 0.29이고 이후 무작위 기준선 수준이다. adapter가 변환한 e 방향은 회복 방향이 아니다. 회복은 W_h h와 −h 쪽 국소 수축이다.
- 깊이 16 이전의 오차는 ≤1%만 남는다. 깊이 28과 31의 오차는 0.23, 0.65배로 남는다. late 오차는 방향과 무관하다(전파 오차 KL ≈ 같은 크기 무작위 오차 KL).

### Q2. Huginn late correction (dev, test 재현)

- 같은 round에서 lane 결합 위치를 비교했다. late only(마지막 실제 round 직전)가 every-4, every-2, terminal보다 좋다.
  - R8 nat: 1.93e-2 vs 2.00 / 2.16 / 2.05e-2. serial은 2.31e-2.
- test: late-only l2q8 / r8 = 0.84 [0.81, 0.87](nat), 0.80 [0.75, 0.86](sol).
- terminal 후보는 모두 실패했다: 완화 반복, Aitken, e-homotopy.

### Q3. 근사 KV

- Huginn last-KV 보정(lxe)과 hidden 보정(lane)은 독립적으로 곱해진다(test).
  - lxe / r8 = 0.89.
  - lane / r8 = 0.80–0.84.
  - lane + lxe / r8 = **0.76 [0.73, 0.78] (nat), 0.73 [0.67, 0.79] (sol)**.
- Ouro:
  - P3 KV sharing 자체가 4-loop serial에 ×10–16의 KL을 만든다(test: 14t nat 7.8e-4 → 1.22e-2).
  - 2-round에서 hidden을 oracle로 완벽히 맞춰도 stale bank-3 KV 때문에 seq의 약 3배가 남는다(4.1–4.5e-2 vs 1.3e-2).
  - last-bank K/V를 1차로 보정하는 방법은 실패한다(layer 0 정확 보정: 무효, 전 layer: 악화).

### Q4. 병렬 lane 정보 (Huginn D32, test, paired)

| 비교 | nat | sol |
|---|---|---|
| 동일 lane 2개 / serial (executor 검증) | 1.001 | 1.001 |
| 다른 token pf / serial | 0.968 | 0.911 |
| native 시작점 2개 / serial | 0.927 | 0.955 |
| **s0 + pf (l2q8) / serial r8** | **0.840 [0.810, 0.868]** | **0.804 [0.749, 0.862]** |
| **올바른 pf / 다른 token pf** | **0.868 [0.841, 0.898]** | **0.882 [0.830, 0.938]** |
| l2qx8 / r8 | 0.758 | 0.730 |
| l2qx10 / r10 | 0.830 | 0.786 |
| l2qx12 / r12 | 0.892 | 0.855 (CI가 1을 포함) |
| l2q8 / serial r9 | 1.297 | 1.270 |

- 정보 제거 ablation으로 이득의 원천이 **그 token의 직전 최종 상태(pf)와 native 시작점의 lane 결합**임을 확인했다.
- 같은 round 기준 −16 ~ −27%다. 그러나 serial 한 round 추가보다는 약하다.
- **같은 지연시간 기준(test 품질 × 측정 latency, ctx 2048):**
  - l2q8 / l2qx8은 B2–B32에서 serial frontier보다 KL이 4–22% 낮다.
  - B1에서는 6–11% 높다.
  - R10에서는 0–15%, R12에서는 거의 0이다.

### Ouro bridge (test, paired)

- **Full KV:** V2 corrector가 재현되었다. ret / jac = 0.57–0.80(4개 조건 모두 유의)이다.
  - 그러나 3-round(14.95 ms)는 4-loop full map(15.86 ms, KL 7.8e-4)보다 6%만 빠르고 KL은 23배다.
- **P3:** ret / path013 = 1.01(14t nat), 1.04(14t sol), **1.17, 1.27(26t, 유의하게 나쁨)**이다. path013이 19% 빠르다(11.93 vs 14.23 ms). P3에서 corrector는 depth reduction에 지배당한다.
- **2-round:** 모든 deployable 방법이 depth reduction과 같다(h2 = jac).
- **D4 목표(2 round로 4-loop 효과 보존)는 달성하지 못했다.** 2-round 품질은 0.155(14t nat), 3.5e-2(sol)로 seq(1.22e-2, 5.1e-3)와 크게 떨어져 있다.

## 가설 (근거는 있지만 직접 검증하지 않음)

- Huginn 수축률을 e 크기가 정하는 기제는 post-norm sandwich에서의 normalization operating point일 것이다. 층별 Jacobian 스펙트럼은 측정하지 않았다.
- s0+pf lane 결합이 작동하는 이유: 두 시작점의 truncation 오차가 공통 성분(cos 0.78–0.84)과 독립 성분으로 나뉘고, Anderson 결합이 독립 성분을 상쇄한다. offline span 분석이 이 해석과 일치한다.
- Ouro 2-round 실패의 근본 원인은 loop당 상태 변화가 크고(상대 0.57–0.69) 자기회복 수축이 없는 데 있다. 그래서 2 round 안에서 쓸 수 있는 입력(h0, h1)으로부터 h3를 선형 예측할 수 없다. ridge predictor의 held-out 상대오차가 0.68에서 0.56으로만 줄었다.

## 해결되지 않은 문제

1. Ouro D4를 2 round로 실행해 4-loop를 보존하려면 비선형 skip predictor가 필요하다(학습 금지 범위 밖). KV sharing 바닥(1.0e-2)을 낮추는 방법도 없다.
2. Huginn lane 방법의 B1 열세(결합 오버헤드)와 R≥12에서 이득이 사라지는 문제.
3. 깊은 layer K/V의 근사 방법. Ouro last-V는 미해결이다.
4. Dory에는 V5 신규 방법을 적용하지 않았다(Stage 0 / test control만 측정).
5. lane 수 4 이상과 fitted 결합 가중치는 시도하지 않았다.

## Test (fresh, 96문서 × panel, 동결 후 1회)

Huginn KL(nat / sol):

| R | serial | serial + lxe | l2q | l3q | l2qx | serial R+1 |
|---|---|---|---|---|---|---|
| 8 | 2.55e-2 / 2.14e-2 | 2.27e-2 / 1.92e-2 | 2.14e-2 / 1.72e-2 | 2.07e-2 / 1.71e-2 | 1.93e-2 / 1.56e-2 | 1.65e-2 / 1.36e-2 |
| 10 | 1.13e-2 / 8.81e-3 | 1.04e-2 / 8.19e-3 | 1.03e-2 / 7.47e-3 | 9.92e-3 / 7.44e-3 | 9.41e-3 / 6.93e-3 | 8.41e-3 / 6.11e-3 |
| 12 | 6.46e-3 / 4.29e-3 | 5.93e-3 / 3.88e-3 | — | 5.90e-3 / 3.93e-3 | 5.76e-3 / 3.67e-3 | 5.15e-3 / 3.06e-3 |

나머지 Huginn: r16 3.99e-3 / 1.56e-3, seq(32) 3.29e-3 / 7.2e-4.

Ouro KL(nat / sol):

| 모델 | fullt | seq(P3) | Full KV jac / ret / h2 | P3 jac / ret / h2 | path013 | 2-round jac / h2 | path03 |
|---|---|---|---|---|---|---|---|
| 14t | 7.8e-4 / 4.3e-4 | 1.22e-2 / 5.1e-3 | 2.22e-2 / 1.77e-2 / 1.78e-2 ; 6.4e-3 / 4.6e-3 / 4.6e-3 | 4.10e-2 / 2.79e-2 / 2.92e-2 ; 1.35e-2 / 8.6e-3 / 9.5e-3 | 2.77e-2 / 8.2e-3 | 0.155 / 0.159 ; 3.47e-2 / 3.46e-2 | 0.158 / 3.61e-2 |
| 26t | 7.6e-4 / 3.5e-4 | 1.25e-2 / 3.5e-3 | 1.67e-2 / 1.23e-2 / 1.26e-2 ; 4.9e-3 / 2.8e-3 / 3.0e-3 | 3.84e-2 / 2.22e-2 / 2.65e-2 ; 1.19e-2 / 6.0e-3 / 7.5e-3 | 1.90e-2 / 4.7e-3 | 8.19e-2 / 8.20e-2 ; 2.08e-2 / 2.07e-2 | 8.44e-2 / 2.23e-2 |

Dory KL(nat / sol): fullt 2.1e-3 / 8.1e-4, seq 4.5e-3 / 6.9e-3, r2 5.7e-3 / 9.4e-3, nat2 7.4e-3 / 1.64e-2.

## 지연시간 요약 (ctx 2048, ms/token, B1 / B8 / B32)

**Huginn:**

| method | B1 | B8 | B32 |
|---|---|---|---|
| seq | 47.8 | 65.2 | 104.4 |
| r12 | 19.1 | 26.2 | 43.3 |
| r10 | 16.2 | 22.3 | 37.1 |
| r9 | 14.8 | 20.4 | 33.2 |
| r8 | 13.4 | 18.4 | 30.9 |
| l2q8 | 14.3 | 19.0 | 31.4 |
| l2qx8 | 14.7 | 19.5 | 32.2 |
| l2qx10 | 17.7 | 23.5 | 38.6 |

native HF와 full map은 B32에서 OOM이다. last map 방법의 메모리는 모두 B32에서 15.0G다.

**Ouro14t:**

| method | B1 | B8 | B32 |
|---|---|---|---|
| fullt | 15.9 | 21.3 | 32.5 |
| P3 seq | 15.9 | 21.3 | 32.4 |
| Full KV 3-round h2 | 15.0 | 21.5 | 39.2 |
| P3 3-round | 14.2 | 19.2 | 32.1 |
| path013 | 11.9 | 16.0 | 24.4 |
| 2-round | 9.05 | 12.3 | 20.1 |

공정성 수정: V4 bench의 P3 3-round pruned 경로는 19.8 ms(B1)였다. 같은 schedule을 phys 경로로 돌리면 14.0 ms다.

## 시스템과 구현 수정

- Huginn coda K/V commit 누락(htrace v1)을 고쳤다. Q1 rerun에서 orig KL이 0.16에서 1.1e-3으로 바로잡혔다.
- bench의 Huginn ctx 한계(4096)에 맞춰 long context를 3328로 바꿨다.
- Ouro D4 bench parsing을 고쳤다.
- lane 결합에 solve_ex를 써서 CUDA graph 안에서 host sync가 일어나지 않게 했다.
- Ouro 3-round 기준선을 phys 경로로 공정화했다.
- OOM으로 실패한 test job 9개를 job 하나씩 다시 큐에 넣어 모두 완료했다.

## 자원

- 물리 GPU 0–5만 사용했다. queue job-hours는 68.8이다(GPU 공유, 15 wave). 동시 실행 기준 wall time은 약 5.1시간(2026-12-20 17:18–22:25 KST)이고, 6 GPU 할당은 약 31 GPU-hour다.
- bench는 별도로 독점 GPU 4장에서 약 1.5시간(약 6 GPU-hour)을 썼다.
- 무효화한 실행: q1_codabug_v1(10.7 job-hour, coda 버그).
- 학습, 자유 AR 생성, main merge, 최종 방법 확정은 하지 않았다.
