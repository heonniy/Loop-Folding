# corrop-v4 A2/B3 — 모델별 correction operator 선택

## 공통 프로토콜

**operator 형태.** v3 AFormV3 의미론을 그대로 쓴다:

- d_{j+1} = r_{j+1} + λ·A_{a+j}(x_j, d_j)
- 고정 F / KV에서 undamped이면 r_new = T − A가 정확히 성립한다.

**적합.** 실제 paired (d, T)에 per-pair normalized ridge로 적합하고, 2-fold problem-group heldout으로 평가한다.

**선택 규칙.** 같은 W/K/S에서 rollout KL을 비교한다. 실질 동등 (ΔKL ≤ max(.001, 10%), ΔMM ≤ 0.5pp)이면 Jacobi로 fallback하고, 그 경우 operator overhead는 0이다.

## Huginn (D=32) — **Jacobi fallback**

후보: B1에서 유일하게 의미 있는 새 신호인 adapter 선형 작용 W_h d를 쓰는 `WhdOp` (`src/loopfold/corrop_v4.py`).

```
A_i(d) = c0[i, mbin] · d + c1[i, mbin] · W_h d   (+ Pu 변형)
```

- m bin 경계는 0.1, depth pool은 ±2.
- 적합 데이터: dev probe 25k pairs. 평균 계수는 m < 0.1에서 [0.006, 1.50], m ≥ 0.1에서 [−0.13, 1.93].
- 벡터 heldout 오차: all 0.798, late small-m 0.761. v3 lin_urxp는 0.943.

**A2 exact-prefix screen** (`results/corrop_v4/A/a2_screen_dev.json`)

- 범위: v3 policy split의 dev 구간 (problems 33–64 중 7 problems × 3 positions = 21 pos).
- schedule 10개: w8K1/2/3, w16K2/4, w32K2/4/8, E1, P24.
- method 8개: jac, v3 rw_lin_urxp, whd, whdu, whd~q2, whd~l0.5, whd~x0.75, whd0.

결과:

- WhdOp는 모든 schedule에서 Jacobi보다 1.1–245배 나쁘다 (평균 KL 기준; w32K2 1.14×, P24 1.5×, E1 23×, w8K3 245×).
- 가장 약한 변형 (λ = 0.5)도 Jacobi 대비 비율 0.88–2.30이다.
  - 유의하게 나쁜 곳: w8K1 1.41 [1.07, 1.87], w8K2 1.27 [1.03, 1.77], w16K2 1.40 [1.02, 1.95].
  - 유의하게 좋은 곳은 없다 (최선 P24 0.88 [0.62, 1.17]).
- v3 rw_lin_urxp는 0.76–1.29로, 모두 CI가 1을 포함하거나 1보다 크다 (w16K4 1.29 [1.08, 1.55]).
- 7 problems 시점에서 방향이 명확해 screen을 **조기 중단**했다.
  - 계획: 32 problems.
  - 중단 근거: 모든 변형이 단조롭게 "operator가 강할수록 나쁨"이었다.

**실패 원인 (on-policy 진단, anchor 16, W8, K4).**

- 실제 Jacobi 궤적에 operator를 적용하면 T 예측 오차가 0.84–0.97이다 (probe 분포에서는 0.75).
- d가 W_h 상위 singular 방향으로 쏠린다 (σ_max 0.686 × c1 ≈ 1.3).
- 보정이 줄지 않는다: m은 0.09로 Jacobi의 0.04보다 크다.
- 오차가 32-lane 전파 위에 누적된다.
- 상세는 `findings/corrop_v4_architecture.md` §4.

**미실시 (근거와 함께 기록).**

- WhdOp의 on-policy (DAgger) 재적합은 하지 않았다. 이유:
  - oracle 상한 자체가 late 오차 0.70 (energy 0.50)이다.
  - on-policy 오차가 0.84–0.97이라 한 round 이득이 작다.
  - A2에서 감쇠 / 축소 변형 모두 Jacobi를 넘지 못했다.
- v4 fit split의 B1 probe (`b1_fit`)는 WhdOp 재적합 데이터로 계획했다. 위 결과로 재적합 / cal 선택 / test 확정은 하지 않았다. 대신 같은 데이터로 B1 관측을 독립 재현했다.

**결정.** Huginn operator = Jacobi (A = 0, overhead 0).
Huginn의 실제 품질-비용 개선은 cache 정책 + suffix path / protected tail에서 나온다 (`findings/corrop_v4_cache.md`).

## Ouro14t / Ouro26t (D=4) — v3 `ret_a_lin_urxp` 유지, operator 이득은 유지되나 cache gate는 실패

v3에서 선택된 retracted anchor-linear operator (`v3:ret_a_lin_urxp`, profile ouro14t_dagb / ouro26t_b)를 재적합 없이 그대로 썼다.

**operator 이득은 approximate own-cache에서도 유지된다** (v4 test, 512 tokens, full KV; 같은 schedule에서 Jacobi 대비):

- s13_12에서 0.67 [0.64, 0.70] (14t) / 0.47 [0.43, 0.50] (26t). ΔMM −0.55 pp (14t).
- s112에서는 0.96 (14t)로 작다.

따라서 계획의 "Ouro maintain old advantage"는 operator 측면에서 성립한다.

**그러나 계획의 C3 cache gate는 통과하지 못했다** (`findings/corrop_v4_cache.md` §4.2):

- 주원인: approximate / exact-prefix 비율 1.59 (> 1.5), 14t KL .00612 (> .006).
- 계획에 따라 gate 실패 시 추가 탐색을 했다. 변경 대상은 operator가 아니라 cache 경로다:
  - `^K` (마지막 loop KV를 확정된 x_{D−1}로 다시 계산)는 drift를 0으로 만든다.
  - 품질 gate는 모두 통과한다 (cal 14t KL 3.3e-3, mm 1.5%).
  - 그러나 현재 순차 실행기에서는 추가 F 호출 1회로 native보다 느리다 (B1 0.87×).
- operator 재적합 (approximate-cache on-policy)은 하지 않았다.
  - 이유: drift가 operator가 아니라 depth-3 KV bank에서 온다. `^K`로 KV를 exact로 바꾸면 같은 operator가 exact-prefix 품질을 그대로 낸다 (ratio 1.00).

## Dory (D=4) — zero operator

v3에서 Dory는 ‖T‖/‖d‖ ≈ 0.01–0.1이었다. Jacobi가 이미 거의 정확하다.
v4에서는 operator를 만들지 않고 2-round 경로의 sanity만 판정했다.

- 결과: test p23 KL 1.64e-3, mm 0.80%로 계획 기준 (≤ .002, ≤ 1%)을 통과했다.
- s31 / t1 (Jacobi)은 p23과 token 단위로 같다. operator를 둘 자리 자체가 없다.

## 공통 protocol 적용 결과 요약

| model | 선택 | 근거 |
|---|---|---|
| Huginn | Jacobi (A = 0) | WhdOp 전 schedule 열위 (A2), on-policy 오차 0.84–0.97 |
| Ouro14t / 26t | v3 ret_a_lin_urxp (유지) | own-cache test에서도 Jacobi 대비 0.67 / 0.47. cache gate는 실패 (cache 경로 문제) |
| Dory | zero (A = 0) | 2-loop path로 기준 충족, Jacobi window = path |

같은 선택 규칙 (실질 동등이면 Jacobi fallback)을 세 모델에 똑같이 적용했다. 모든 모델이 이기는 operator는 없다.
