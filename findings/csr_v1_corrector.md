# CSR V1 — Corrector (CSR1): local accuracy → window → own-cache rollout

> 세 단계로 같은 operator 를 평가했다.
> (1) **local**: 한 round 의 응답 변화 예측 잔차 Σ‖T−Ad‖²/Σ‖T‖² (Jacobi = 1), fit/dev/test pair.
> (2) **window (CSR2)**: native anchor 에서 K round 실행 후 commit, 같은 위치·같은 S 에서 Jacobi 와 짝 비교 (FP32).
> (3) **rollout (CSR4)**: own committed cache 로 128 token teacher-forced, 상대 PPL (BF16, full per-loop KV).
> arm 정의·선택 규칙: [csr_v1_architecture.md](csr_v1_architecture.md) §1, `configs/csr_v1/finalists.json`. prior = 이전 연구에서 동결된 최선 operator (Huginn: V5 adapter `v4:w5it1_off_T_c0.75~l0.25`, Ouro: `v3:ret_a_lin_urxp`, Dory: `v3:rw_lin_urxp`). 수치 전부: `results/csr_v1/tables.md` T1/T2/T5.

## 1. Local accuracy (T1)

| model | scalar A1 | random R1 | common | structural | combined | 구조 계수의 family 간 이전(LOFO S1) |
|---|---|---|---|---|---|---|
| Huginn | 0.997 | 0.997 | 0.872 (C16) | **0.699** (S1) | **0.627** (CS) | 0.988 (효과 소멸) |
| Ouro-1.4B | 0.911 | 0.911 | **0.695** (C16) | 0.862 (S1) | **0.692** (CS) | 2.54 (발산) |
| Ouro-2.6B | 0.984 | 0.984 | **0.785** (C16) | 0.927 (S1) | **0.766** (CS) | 4.93 (발산) |
| Dory | 1.001 | 1.001 | 0.973 (C1) | 0.999 (Sx) | 0.981 (CS) | 1.27 |

(test 값. 선택은 dev 값으로 했다 — T1 의 dev/test 열.)
- **rank-matched random 방향(R1)은 scalar 와 완전히 같다** → 구조/공통 방향의 이득은 "자유도가 하나 더 있어서"가 아니라 방향 정보 때문이다.
- Huginn 에서는 구조 방향(skip-path Jacobian) 하나가 잔차를 30 % 줄이고, 공통 16-basis(13 %)보다 2 배 이상 효과적이다. 결합하면 37 %.
- Ouro 에서는 반대로 공통 basis 가 주도(22–31 %)하고, 구조 방향의 추가 이득은 0.3–2 %p.
- Dory 는 어떤 방향으로도 3 % 이하.
- **계수는 family 사이에 이전되지 않는다**(LOFO). 방향 "형태"는 원리적으로 공통이어도 계수는 모델별 fit 이 필수.

## 2. Window (CSR2, T2 / T2b / T2c; D=4 모델은 a=0 W=4 window)
- Ouro: common/combined 는 K=3 최대 lane 오차를 Jacobi 0.56 → 0.11 (1.4B), 0.25 → 0.10 (2.6B) 로 줄여 prior(0.16 / 0.12)와 비슷하거나 낫다. K=2 에서는 prior 가 가장 좋다(0.34 vs common 0.60 / 0.36). safe stride(τ=1e-3, K=2)는 Jacobi 2.05 → common 2.31, combined_ret 2.39 (prior 2.46). structural 은 Jacobi 와 같다(2.06).
- "corrected@K vs Jacobi@K+1": 모든 arm 이 대부분 진다 → **corrector 는 round 하나를 대체하지 못한다.** safe stride 이득도 +0.25–0.4 lane 으로, round 하나(+1 lane)에 못 미친다.
- Dory: 모든 arm 의 S_max, lane 오차가 Jacobi 와 구별되지 않는다.
- Huginn: 아래 §4.

## 3. Own-cache rollout PPL (CSR4, T5)

| model | schedule (rounds/token) | Jacobi | prior | common | structural | combined | combined~ret (탐색적) |
|---|---|---|---|---|---|---|---|
| Huginn | w8K3 (12) | 1.003 | 1.003 | **4.1e3** | **3.36** | **1.1e3** | – |
| Huginn | w8K2 (8) | 1.062 | 1.059 | 264 | 2.36 | 9.6e3 | – |
| Huginn | w4K2 (16) | 1.002 | 1.002 | 16.0 | 3.96 | 36.7 | – |
| Ouro-1.4B | s13_12 (3) | 1.000 | 1.002 | 1.000 | 1.002 | 1.000 | 1.001 |
| Ouro-1.4B | s13_11 (2) | 1.076 | 1.088 | 1.083 | 1.077 | 1.084 | – |
| Ouro-1.4B | w4K2 (2) | **9.70** | **1.13** | 2.69 | 7.63 | 2.58 | 2.31 |
| Ouro-2.6B | s13_12 (3) | 0.999 | 0.999 | 0.998 | 1.000 | 0.999 | 1.001 |
| Ouro-2.6B | s13_11 (2) | 1.027 | 1.029 | 1.026 | 1.025 | 1.025 | – |
| Ouro-2.6B | w4K2 (2) | **2.96** | **1.19** | 2.35 | 3.25 | 2.08 | 2.10 |
| Dory | w4K2 (2) | 0.997 | 0.997 | 0.997 | 0.996 | 0.995 | – |
| Dory | w4K1 (1) | 1.068 | 1.068 | 1.068 | 1.067 | 1.067 | – |
| Dory | s13_11 (2) | 0.997 | 0.997 | 0.997 | 0.997 | 0.998 | – |

(상대 PPL; Huginn·Ouro·Dory 31–32 문서, ~ret 16 문서. 95 % CI 는 T5.)
- **Policy V1 기본값(s13_12)에서는 corrector 가 무관**하다: 이 schedule 은 commit 입력이 모두 정확하고 최종 출력과 bank 3 만 근사이다(KV 보고서 §4 예시 A).
- 공격적 schedule(w4K2)에서 **local 잔차가 비슷하거나 더 좋은 csr arm 들이 prior 보다 2 배 나쁘다.** retraction(~ret)을 붙여도 2.3/2.1 로 prior(1.13/1.19)에 못 미친다.
  - 해석: csr arm 은 *native anchor 에서의 한 round 응답*으로 fit 되었고, prior 는 이전 연구에서 *closed-loop / rollout 성능*으로 선택되었다. rollout 에서는 앞 token 들의 근사 KV 때문에 상태가 native 분포를 벗어나고, 거기서 one-step 선형 예측은 과교정한다. **local accuracy → rollout 이 단조롭게 이어지지 않는다.**

## 4. Huginn — local 이득이 가장 컸던 모델에서 rollout 이 가장 크게 무너진다
- **local**: structural 0.70, combined 0.63 (§1) — 이번 실험에서 가장 큰 local 이득.
- **window (matched windows, T2c)**: W=8 에서 lane 오차 개선은 ≤ 10 % (최선: structural~l0.5, a=0 K=4 0.42 → 0.38; a=16 0.036 → 0.030). **W=16 window 에서는 공통 basis 가 들어간 arm(common, combined)이 발산**(lane 오차 55–134). commit KL 은 모든 arm 이 Jacobi 와 구별되지 않는다(paired 중앙값 Δ = 0): 남은 loop 의 자기회복이 window 오차를 지운다(CSR3).
- **rollout (CSR4, own cache)**: 같은 rounds/token 에서
  - w8K3 (12 rounds): Jacobi 1.003, prior(V5 adapter, λ=0.25) 1.003, **structural 3.4, combined 1.1e3, common 4.1e3 (붕괴)**. w8K2·w4K2 에서도 같은 순서.
  - 감쇠(탐색적, wave6, 16 문서; 같은 문서의 Jacobi 1.006): structural~l0.25 1.007 (= Jacobi), ~l0.5 1.039, scalar A1 1.023, random R1 1.022 (둘 다 CI 가 1 을 제외).
  - 무결성 확인: 계수 0 의 FeatOp 는 replay 에서 Jacobi 와 **정확히** 같고, FP32/BF16 모두 같은 붕괴, 이전 연구의 단순 operator `v3:s0.5` 도 같은 방식으로 붕괴(KL 8.3) → 구현 결함이 아니라 **lane 간 교정 전파가 window·token 을 거치며 누적되는 rollout 동역학**이다(RUN_STATUS).
- 해석: Huginn 은 32 loop 의 강한 자기회복 덕분에 Jacobi 만으로 이미 native PPL(w8K3, 12 rounds/token)에 도달한다. 교정이 줄 수 있는 이득은 없고, A-form 이 오차를 다음 lane 으로 **증폭 전파**할 위험만 있다. 이전 연구의 V5 adapter 가 안전했던 이유는 강한 감쇠(λ=0.25) 때문이다.

## 5. 판단
- Technique 1 (corrector) 의 실제 가치는 **schedule 이 corrector 가 작용할 자리를 남겨 둘 때만** 나타난다. Policy V1 의 권장 schedule 들(Ouro s13_12, Dory w4K2)에서는 어떤 corrector 도 PPL 을 바꾸지 않는다.
- 공격적 schedule 에서는 corrector 가 Jacobi 대비 큰 차이(Ouro-1.4B w4K2: 9.7 → 1.13)를 만들지만, 그 차이를 만드는 것은 **rollout 기준으로 선택된 operator** 이고, 이번에 local 로 fit 한 arm 들은 초과 NLL 의 33–58 % 만 회복한다(prior 84–95 %).
- Huginn 에서는 local 로 가장 정확한 arm 이 rollout 에서 가장 크게 무너진다. **local 잔차는 corrector 선택 기준으로 부적합**하며, 선택은 own-cache rollout(또는 그 근사) 기준이어야 한다.
