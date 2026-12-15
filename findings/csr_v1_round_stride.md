# CSR V1 — Round K × Stride S (CSR2)

> 측정: csr-v1 fresh test, native anchor(정확한 window 입력)에서 cold 상수 초기화로 window (a, W) 를 K = 1..4 round 실행하고, **모든 S = 1..W** 에 대해 "S 개 depth 를 commit → 나머지를 native 순차로 계산" 했을 때의 최종 KL/top-1/ΔNLL(FP32). 같은 위치에서 driver(앞 window 를 근사 실행한 anchor)도 측정(`c2_drv`). 표: `results/csr_v1/tables.md` T2/T2b/T2c, 그림 Fig3(K×S 곡면), Fig4(safe stride).
> 정의: **safe stride** S_max(τ) = KL ≤ τ 를 만족하는 최대 S. prefix-safe = 1..S 가 모두 만족하는 최대 S. τ ∈ {1e-4, 1e-3, top-1 일치}.

## 1. 핵심 관찰

1. **S > K 는 모델에 따라 "공짜"이거나 "불가능"하다.**
   - Huginn (W=8): a=0, a=16 window 에서 K=1 이어도 S_max(1e-3) = 8.0 / 7.98 (전체 window). 마지막 window(a=24)만 7.71 (K=1) → 7.95 (K=4). → round 수가 아니라 **남은 loop 수가 안전성을 결정**한다.
   - Dory (W=4, a=0): K=1 에서 S_max(1e-3) = 3.31, K=2 에서 3.86, K=3 에서 3.97.
   - Ouro (W=4, a=0): S_max(1e-3) ≈ K + 0.05~0.27 (1.4B: 1.05/2.05/3.05/4.0; 2.6B: 1.27/2.25/3.17/4.0). top-1 기준이면 2.96/3.48/3.76 — **토큰은 맞히지만 분포가 틀어진다.**
2. **Jacobi 의 "K round = 앞 K lane 정확" 성질** 때문에 Ouro 의 S_max ≈ K 는 거의 구조적이다: K round 후 정확한 lane 이 K 개, 그 이상을 commit 하면 회복할 loop 가 부족하다(CSR3).
3. **feasibility 는 거의 prefix 단조**: S_max 와 prefix-safe S 가 다른 경우 ≤ 5 %. 즉 "S 를 키우면 어느 순간부터 안 된다"는 단순 구조이며, 비단조 schedule 탐색의 여지는 작다.
4. **lane 오차의 round 별 감소 (T2c, matched window, 최대 lane 오차 중앙값, K=1→4)**:
   - Huginn a=0 W=8: 1.09 → 0.82 → 0.59 → 0.42; a=16 W=8: 0.085 → 0.063 → 0.047 → 0.036. 매 round 한 lane 씩만 정확해지는 Jacobi 의 선형 수렴이며, 깊은 window 일수록 오차 자체가 작다.
   - Ouro-1.4B a=0 W=4: 0.96 → 0.85 → 0.56 → 0 (K=4 = W 에서 정확). prior ret_a: 0.72 → 0.34 → 0.16.
   - Ouro-2.6B: 0.87 → 0.52 → 0.25 → 0. prior: 0.72 → 0.34 → 0.12.
   - Dory: 0.016 → 0.003 → 4e-4 → 0. 이미 K=1 에서 작다.

## 2. Corrector 가 round 를 줄이는가 (paired, 같은 anchor/S)
- "corrected@K vs Jacobi@K" 와 "corrected@K vs Jacobi@K+1" 를 같은 위치·같은 S 에서 짝지어 비교(Δlog10 KL 중앙값, 이긴 비율).
- Ouro: prior ret_a 는 K=1 에서 Jacobi@1 보다 Δlog10 KL ≈ −0.28 (1.4B), 이긴 비율 0.47; 하지만 Jacobi@K+1 과 비교하면 거의 항상 진다(K=1: +1.7 dex). → **corrector 는 round 하나의 일부를 대신할 뿐, round 하나를 대체하지 못한다.**
- Huginn/Dory: 모든 frozen corrector 의 Δlog10 KL 중앙값 ≈ 0 (±0.002). 교정의 여지가 없거나(Dory), window 이득이 남은 loop 회복에 묻힌다(Huginn).
- csr-v1 신규 arm(구조/공통/결합)의 같은 비교는 [csr_v1_corrector.md](csr_v1_corrector.md).

## 3. 해석: 무엇이 비용을 정하는가
- 병렬 window 에서 round 1 회 = W lane 의 병렬 호출 1 회. Huginn 처럼 회복이 강하면 window 당 K=1 로 S=W 를 commit 할 수 있어 hidden 경로만 보면 극적인 절감이 가능하다(32 → 32/W·K round).
- 그러나 CSR4 own-cache PPL 은 hidden 경로만이 아니라 **KV 경로(근사 상태로 기록된 per-loop K/V)** 를 포함한다. Huginn 8:3+ 의 own-cache 비용은 대부분 KV-only 성분(KV 보고서 §5)이며, 이는 CSR2 의 window-local safe stride 로는 보이지 않는다.
- 따라서 **"safe stride" 는 hidden 경로에 대한 상한**이고, 실제 schedule 선택은 KV 오차 누적(특히 lane 0..K−1 밖의 bank 들)을 함께 봐야 한다.
