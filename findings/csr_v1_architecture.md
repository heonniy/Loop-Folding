# CSR V1 — Architecture-aware Corrector (CSR1-A)

> 질문: 모든 모델에 같은 **교정 원리**(이전 round 의 상태 변화 d 로부터 다음 round 의 응답 변화 T 를 선형 예측)를 쓰되, **방향 신호(direction feature)를 모델 구조에서 유도**하면 공통(state-basis) 방향보다 나은가? 그리고 그 이득이 local accuracy → iterative stability → safe stride → 필요한 round 수 → 실제 비용/PPL 까지 이어지는가?
> 데이터: CSR1 fit = policy-v1 fit 문서, level 선택 = policy-v1 dev 문서(local residual 만), 평가 = csr-v1 fresh test 문서. 선택 규칙과 동결 시점은 `configs/csr_v1/finalists.json`.

## 1. 공통 교정 원리 (모든 모델 동일)

Loop Folding window 의 round k 에서 lane j 는 Y_j = F_{a+j}(X_j) 를 계산한다. A-form corrector 는

```
X_{j+1}^{(k+1)} = Y_j^{(k)} + λ · A_{a+j}( d_j ),     d_j = X_j^{(k)} − X_j^{(k−1)}   (입력이 직전 round 에 얼마나 바뀌었나)
```

Jacobi 는 A = 0. 이상적인 A 는 다음 round 의 실제 응답 변화 T_j = Y_j^{(k+1)} − Y_j^{(k)} ≈ J_{F}(X_j) d_j 를 맞히는 것이다. 즉 **A 는 F 의 Jacobian 의 저차원 근사**다. 우리는 A 를 소수의 방향 feature 의 선형결합으로 둔다.

```
A_i(d) = Σ_m c[i, m] · f_m(d)        (c 는 depth i 마다(L2) 또는 전 depth 공통(L1) 으로 fit)
```

fit 은 실제 window 실행에서 얻은 (d, T) 쌍 수만~수십만 개의 Gram 통계로 per-pair 정규화 최소제곱. 평가 지표: local residual = Σ‖T − A d‖² / Σ‖T‖² (Jacobi = 1).

| arm | feature | 의미 |
|---|---|---|
| A1 | [d] | 스칼라 (Jacobian ≈ c·I) |
| R1 | [d, R d] | R = 고정 random sign-permutation — **rank-matched 무작위 방향 대조군** |
| C1 / C16 | [d, cu] / [d, b16] | **공통(model-agnostic) 방향**: 상태 u 축 투영, CORROP-V3 의 16-term state basis |
| S1 / Sx | [d, S d] / [S d] | **구조적 방향**: S = J_skip, 각 모델의 skip(잔차) 경로 Jacobian (아래 §2) |
| H1 | [d, W_h d] | Huginn 전용: adapter 의 hidden 부분 W_h 만 |
| CS | [d, S d, b16] | 구조 + 공통 결합 |

## 2. 모델별 구조 분석 → 구조적 방향 S = J_skip 유도

공통 아이디어: core block F 는 "skip 경로 + branch(attention/MLP) 경로" 로 나뉜다. branch 출력은 context 에 크게 의존하지만, **skip 경로의 Jacobian 은 정규화 layer 의 입력 통계만으로 정확히 계산**된다(추가 forward 호출 없음; pre-hook 으로 norm 입력을 관찰). branch 를 고정(detach)했을 때의 Jacobian 이 J_skip 이다.

정규화 Jacobian (H = hidden 크기):
- RMSNorm: `J_rms(z; g) v = g ⊙ (v − n (n·v)/H) / r`, r = rms(z), n = z/r
- L2Norm (Dory, 평균이 아닌 합): `J_L2(z) v = (v − m (m·v)) / s`, s = ‖z‖, m = z/s

### 2.1 Huginn (D = 32): adapter + sandwich block
```
x_in = adapter( cat[x, e] ) = W_h x + W_e e         (W_h = adapter.weight[:, :H])
4 × sandwich block:   h ← norm_2( h + attn(norm_1 h) ) ;  h ← norm_4( h + mlp(norm_3 h) )   (잔차 합 "뒤"에 RMSNorm)
```
→ skip 경로 = adapter 의 W_h 를 지나, 각 block 의 출력 쪽 RMSNorm(norm_2, norm_4)들을 연속으로 통과:
```
J_skip d = Π_l J_rms(n4_l) J_rms(n2_l) · W_h d
```
**해석**: Huginn 은 잔차 합 뒤에 RMSNorm 이 있어, 입력 변화의 상당 부분이 "크기 재정규화 + adapter 선형변환"으로 그대로 전달된다. smoke/test 검증에서 cos(J_skip v, J v) ≈ 0.73, 크기비 ≈ 0.88 — **실제 Jacobian 의 주성분이 skip 경로에 있다.**

### 2.2 Ouro (D = 4, 1.4B/2.6B thinking): sandwich norm on branch outputs + final RMSNorm
```
h ← h + n_post( attn( n_pre h ) ) ;   h ← h + n_post'( mlp( n_pre' h ) )     (branch 출력만 정규화 → skip 은 항등)
loop 출력 = model.norm(h)  (final RMSNorm, loop 사이에 적용)
```
→ skip 경로 = 항등 + final RMSNorm: `J_skip d = J_rms(z_final; g) d`.
**해석**: 수식상 skip 은 거의 "정규화된 항등"이지만, 실측에서 cos(J_skip v, J v) ≈ 0.03, ‖J_skip v‖/‖J v‖ ≈ 2.4–2.7: **branch 들이 skip 경로를 상쇄**한다(branch 출력 정규화로 각 branch 가 O(1) 크기의 기여를 하고, 그것이 skip 의 항등 응답을 대부분 지운다). 따라서 Ouro 에서 S 는 정보가 적고, 실제 응답 방향은 상태 의존 basis(C16)에 더 가깝다.

### 2.3 Dory (D = 4, nGPT 단위구 recurrent 40 layer)
```
h1 = L2(h);  h2 = h1 + λ1 ⊙ (attn − h1);  out = L2(h2) + λ2 ⊙ (mlp − L2(h2))      (λ = |λ_raw · 0.05/0.0177|, 채널별)
loop 진입: F(h) = layers( L2(h) + e )
```
→ skip 경로 = 매 layer 의 (1−λ) 보간 + L2 정규화 Jacobian 의 곱:
```
J_skip d = Π_l diag(1−λ2) J_L2(ff_l) diag(1−λ1) J_L2(in_l) · J_L2(x) d
```
**해석**: nGPT 의 단위구 보간은 강하게 수축적이다. 실측 true gain ‖J v‖/‖v‖ ≈ 0.10, cos(J_skip v, J v) ≈ 0.19 (fit 쌍에서 cos(T, J_skip d) 0.23). 즉 방향 정보는 약하고, **응답 자체가 작아서 교정할 것이 거의 없다** → Jacobi 가 이미 거의 최적.

### 2.4 검증 (real model, autograd)
`scripts/csr_v1_window.py --validate`: branch 를 detach 한 F 의 autograd Jacobian-vector product 와 J_skip d 를 비교 (FP32, math SDPA).

| model | n probes | max rel err (J_skip vs autograd, branch detached) | median cos(J_skip v, J v) | median ‖J_skip v‖/‖J v‖ | true gain ‖Jv‖/‖v‖ |
|---|---|---|---|---|---|
| Huginn | 48 | 5e-6 | **0.73** | 0.88 | 0.70 |
| Ouro-1.4B | 24 | 2e-4 | 0.03 | 2.66 | 0.85 |
| Ouro-2.6B | 24 | 1e-4 | −0.01 | 1.98 | 1.43 |
| Dory | 24 | 2e-6 | 0.19 | 0.22 | 0.10 |

→ 구현된 J_skip 은 정의(branch 고정 Jacobian)와 수치적으로 일치한다(FP32 오차 수준). 그것이 **실제 Jacobian 을 얼마나 설명하는가**는 모델에 따라 극단적으로 다르다: Huginn 에서만 주성분.

## 3. 다섯 가지 지표로 본 비교 (공통 / 구조 / 결합)

| 지표 | Huginn | Ouro-1.4B | Ouro-2.6B | Dory |
|---|---|---|---|---|
| (1) local 잔차 (test, Jacobi = 1) | common 0.87 · **structural 0.70** · **combined 0.63** | **common 0.70** · structural 0.86 · combined 0.69 | **common 0.79** · structural 0.93 · combined 0.77 | common 0.97 · structural 1.00 · combined 0.98 |
| (2) iterative stability (a=0 W=4 window, K=2 / K=3 최대 lane 오차; Jacobi →) | §4 | 0.85 / 0.56 → common 0.60 / 0.11 · structural 0.81 / 0.43 · combined 0.57 / 0.11 (prior 0.34 / 0.16) | 0.52 / 0.25 → common 0.36 / 0.10 · structural 0.64 / 0.41 · combined 0.35 / 0.10 (prior 0.34 / 0.12) | 0.003 / 3e-4 → 모두 동일 |
| (3) safe stride (a=0 W=4, K=2, τ=1e-3; Jacobi →) | §4 | 2.05 → common 2.31 · structural 2.06 · combined 2.30 (~ret 2.39; prior 2.46) | 2.25 → 2.41 · 2.22 · 2.40 (~ret 2.45; prior 2.58) | 3.86 → 모두 3.86–3.88 |
| (4) 필요한 round (corrected@K vs Jacobi@K+1) | §4 | 모든 arm 이 Jacobi@K+1 에 진다 | 동일 | 동일 |
| (5) 실제 비용: own-cache relPPL, 같은 rounds/token (32 문서) | w8K3: Jacobi 1.003 · common **4.1e3** · structural **3.4** · combined **1.1e3** (prior 1.003) | s13_12: 모두 1.000–1.002 · s13_11: Jacobi 1.076, 모든 arm 1.077–1.088 · w4K2: Jacobi 9.7, common 2.7, structural 7.6, combined 2.6 (prior 1.13) | s13_12: 모두 0.998–1.000 · w4K2: Jacobi 3.0, common 2.35, structural 3.2, combined 2.1 (prior 1.19) | w4K2: 모두 0.995–0.997 · w4K1: 모두 1.067–1.068 |

## 4. Huginn 상세 — 구조 신호가 가장 정확했던 모델
| 지표 | Jacobi | common (C16) | structural (S1) | combined (CS) | structural~l0.5 / ~l0.25 (탐색적) | prior (V5 adapter) |
|---|---|---|---|---|---|---|
| (1) local 잔차 (test) | 1 | 0.87 | **0.70** | **0.63** | – | – |
| (2) lane 오차 a=0 W=8, K=1/4 | 1.09 / 0.42 | 0.92 / 0.57 | 1.05 / 0.43 | 0.89 / 0.51 | 1.03 / **0.38** | 1.07 / 0.40 |
| (2') lane 오차 a=0 **W=16**, K=4 | 0.49 | **8.4 (발산)** | 0.60 | **13.8 (발산)** | 0.47 | 0.47 |
| (3) safe stride (K=1, τ=1e-3, a=0/16) | 8.0 / 7.98 | 8.0 / 7.98 | 8.0 / 7.99 | 8.0 / 7.99 | 8.0 / 8.0 | 8.0 / 8.0 |
| (4) commit KL vs Jacobi (paired 중앙값) | – | 0 (W=16: +0.2–0.35 dex) | 0 | 0 (W=16: +0.16–0.37 dex) | 0 | 0 |
| (5) own-cache relPPL w8K3 (12 rounds/token; 32 문서, 감쇠 arm 은 16 문서) | 1.003 (감쇠 run: 1.006) | **4.1e3** | **3.4** | **1.1e3** | 1.039 / 1.007 | 1.003 |

- 구조적 방향은 local 에서 정확했지만(실제 Jacobian 과 cos 0.73), **Huginn 에서는 교정 자체가 필요 없다**: 강한 자기회복 때문에 window 오차는 commit KL 에 나타나지 않고, Jacobi w8K3 가 이미 native PPL 이다.
- 반면 A-form 의 교정 전파는 32 loop × 연속 token 의 own-cache 에서 누적되어, 감쇠하지 않으면 붕괴한다. 감쇠를 0.25 로 주면 Jacobi 와 같아진다(1.007 vs 1.006). 스칼라(A1)·무작위(R1) 대조군도 Jacobi 보다 약간 나쁘다(1.023, CI 가 1 을 제외) — **이득 0, 위험만 존재**.
- 같은 붕괴가 KV 에서도 보인다: 감쇠 없는 structural arm 은 뒤쪽 loop bank 의 K 오차를 0.04 → 0.5 로 키운다([csr_v1_kv_mechanism.md](csr_v1_kv_mechanism.md) §5.5).

## 5. 판단: architecture-aware corrector 의 실제 가치
- **원리는 공통, 방향은 모델별** 이라는 설계 자체는 측정으로 정당화된다: 같은 skip-path 선형화 원리가 Huginn 에서는 실제 Jacobian 의 주성분(cos 0.73)을 잡고, Ouro 에서는 branch 가 skip 을 상쇄해 정보가 없으며(cos ≈ 0), Dory 에서는 응답 자체가 작다. 어떤 신호가 유효한지는 **구조 분석으로 사전에 예측 가능**했고, local fit 이 그 예측과 정확히 일치했다.
- 그러나 **local 이득이 rollout 비용으로 이어지는 정도는 작다.**
  - Ouro: 구조 방향은 local 에서도 무의미하다. 공통/결합 방향은 local·window 에서 prior 수준이지만, rollout(w4K2)에서는 Jacobi 대비 초과 NLL 을 33–58 % 줄이는 데 그친다(prior ret_a 는 84–95 %). 권장 schedule(s13_12, s13_11)에서는 corrector 가 무관하다.
  - Dory: 교정할 것이 없다.
  - Huginn: 구조 신호가 가장 정확했지만 교정이 필요 없는 모델. 감쇠 없는 arm 은 rollout 에서 붕괴하고, 감쇠하면 Jacobi 와 같다.
- 계수는 family 간 이전되지 않는다(LOFO): "common corrector 하나로 모든 모델"은 성립하지 않는다. 공통인 것은 **방향 feature 를 만드는 원리**이지 operator 가 아니다.
