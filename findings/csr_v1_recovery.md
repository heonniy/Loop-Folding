# CSR V1 — Self-recovery (CSR3): 모델마다 commit 오차가 어떻게 회복되는가

> 측정: csr-v1 fresh test, 정확한(native) anchor 에서 시작한 window 를 실행하고, depth b 에 근사 상태를 commit 한 뒤 **남은 depth 를 native 순차로 계속** 계산하며 E_{b+l} = ‖x̂_{b+l} − x_{b+l}‖/‖x_{b+l}‖ 를 추적(FP32). 대조군: 같은 크기의 오차를 방향만 바꿔 넣은 matched-norm control(act = 실제 commit 오차 방향, neg = 반대, rand = 무작위, step/nstep = 직전 갱신 방향), 그리고 고정 크기 주입(ε = 1/3/10 %). 전체 수치: `results/csr_v1/tables.md` T3/T3b, 그림 `results/csr_v1/figs/fig5_csr3_recovery.png`.
> 이 측정은 **현재 token 의 hidden 경로**만 본다. 같은 오차가 KV 에 남기는 흔적은 [csr_v1_kv_mechanism.md](csr_v1_kv_mechanism.md).

## 1. 결론 요약

| 모델 | 남은 depth 당 축소율 (실제 commit, 중앙값) | 최종 상태 오차 / commit 오차 | 방향 의존성 | 한 줄 해석 |
|---|---|---|---|---|
| Huginn (D=32) | l=1: 0.75, l=4: 0.31, l=8: 0.10, l=16: 0.010, l=24: 0.001 | ≈ 0.017 | 거의 없음 (rand 0.64 ~ act 0.75 / l=1) | **강한 지수적 자기회복** — 앞쪽 depth 에서의 오차는 남은 loop 가 거의 지운다 |
| Ouro-1.4B (D=4) | l=1: 0.73, l=2: 0.61 | ≈ 0.65 | **강함**: step 방향 0.49/0.24, rand 0.82/0.77 | 남은 loop 가 1–3개뿐이고, 오차 방향에 따라 회복이 크게 다르다 |
| Ouro-2.6B (D=4) | l=1: 0.53, l=2: 0.33 | ≈ 0.51 | **매우 강함**: rand 는 오히려 증폭(1.28/1.17), step 은 0.43/0.24 | 실제 commit 오차는 회복 가능한 방향이지만, 임의 방향 섭동은 커진다 |
| Dory (D=4) | l=1: 0.13, l=2: 0.018 | ≈ 0.10 | 거의 없음 | nGPT 단위구 보간의 **강한 수축** — 1 loop 만 지나도 오차가 1/8 |

고정 크기 주입(ε=10 %, 무작위 방향)의 최종 KL 중앙값: Huginn 1.7e-7 (정밀도 floor ≈ 3e-7 이하), Dory 2.4e-6, Ouro-1.4B 8.5e-4, Ouro-2.6B 3e-3. 같은 ε 를 step 방향으로 넣으면 Ouro 는 1e-4 수준(10 배 이상 작음).

## 2. 모델별 해석

### Huginn — "깊이가 회복을 산다"
- 32 loop 중 앞부분에서 생긴 오차는 남은 loop 수만큼 ρ≈0.74 의 거듭제곱으로 줄어든다. 24 loop 뒤 1e-3.
- 실제 commit 오차(act)와 무작위 방향(rand)의 회복률 차이가 작다: Huginn 의 core 는 **방향에 무관하게 수축적**이다(CSR1 의 true gain ≈ 0.75 와 일치).
- 결과: CSR2 에서 정확한 anchor 의 a=0, a=16 window 는 K=1 로도 window 전체(S=8)를 KL ≤ 1e-3 으로 commit 할 수 있다(T2b). 남은 loop 가 가장 적은 마지막 window(a=24)만 S_max 가 7.7 로 줄어든다.
- 그러나 **hidden 이 회복되어도 그 사이 기록된 KV 는 회복되지 않는다** — Huginn 의 실제 비용(PPL)은 KV 경로가 지배한다(KV 보고서 §5).

### Ouro — "남은 depth 가 적고, 회복은 방향에 달렸다"
- D=4 라 window 가 끝나면 회복할 loop 가 1–3 개뿐이다. 최종 상태 오차가 commit 오차의 50–65 % 로 남는다.
- step 방향(Jacobi 갱신 방향) 오차는 잘 줄지만 무작위 방향은 거의 줄지 않거나(1.4B) **증폭**된다(2.6B; CSR1 측정 local gain 1.43). 실제 commit 오차는 그 중간(act ≈ 실제 commit).
- 그래서 Ouro 에서는 corrector 가 **오차의 크기**보다 **방향**을 회복 가능한 쪽으로 바꾸는 것이 중요하다: prior frozen(ret_a: 가중 구면 retraction + urxp)으로 commit 하면 회복률이 0.39/0.18 (1.4B), 0.35/0.16 (2.6B) 로 Jacobi(0.73/0.61, 0.53/0.33)보다 훨씬 좋아진다. KL/E_b² 도 0.15 → 0.02 로 줄어 **같은 크기의 오차가 출력에 덜 해롭다.**

### Dory — "이미 회복되어 있다"
- 층당 축소 0.13, 2 loop 뒤 0.018. 주입 ε=10 % 도 KL 1e-6 수준.
- CSR2: K=1 에서 이미 W=4 중 평균 3.4 depth 를 KL ≤ 1e-3 으로 commit 가능, K=2 면 거의 전부.
- 교정할 오차 자체가 작아 corrector 의 이득 여지가 없다(CSR1 local residual 0.96–1.0).

## 3. Round·stride 와의 연결
- 회복이 강한 모델(Huginn, Dory)에서는 **stride S 를 K 보다 크게** 잡아도 안전하다(T2b: frac S_max > K ≈ 1). 남은 loop 가 commit 오차를 지운다.
- 회복이 약하고 방향 의존적인 모델(Ouro)에서는 S ≈ K 가 한계다(K=2, τ=1e-3 에서 frac S_max > K = 0.07 (1.4B) / 0.14 (2.6B); top-1 기준이면 0.81 / 0.88 — 즉 토큰 선택은 대부분 맞지만 분포는 틀어진다). corrector(prior ret_a)는 이 비율을 0.32 / 0.36 으로 올린다.
- "non-prefix" (S_max 보다 작은 S 가 오히려 불가능한 경우) 비율은 ≤ 5 % — feasibility 는 거의 prefix 단조이다.
