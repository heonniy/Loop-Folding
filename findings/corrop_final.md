# corrop-v2 — Final gate: heldout 확인, 실측 latency, 신규성 점검, 결론 (C6)

**이 문서는 방법론 확정이 아니다.** 최종 알고리즘 lock과 free-running AR은 별도 검토 후 진행 (AGENTS.md). 모든 결과는 teacher-forced, exact prefix KV.
shortlist는 cal(C1–C3)·policy(C5) 근거만으로 2026-12-08 03:00 KST에 동결 (`configs/corrop_shortlist.json`), 이후 test split을 처음 실행.

## 1. Frozen shortlist → test split (C6)

설정: test split (Ouro 200문제 × 8위치 = 1600; Huginn 100 × 4 = 397 유효; Dory 200 × 8), teacher-forced, FP32, exact prefix KV.
operator profile은 cal fit(C2)에서 동결. paired cluster bootstrap 2000 (problem group). 원자료 `results/corrop/C6/{win,stride}_test_*.json`.

### 1a. 단일 window (Ouro, a0w4 = 첫 loop step 포함 전체 4깊이)

| model | method | a0w4 rt1e-3 | a0w4 K1 / K2 / K3 KL | K3 mismatch | a1w3 rt1e-3 | a2w2 rt1e-3 |
|---|---|---|---|---|---|---|
| Ouro14t | jac | 3.77 | 2.5 / 1.5 / 1.7 | 35.6% | 1.35 | 0.76 |
| Ouro14t | binned4_geom (offline) | **2.44** | 0.48 / 0.12 / 9.2e-3 | 1.9% | 1.36 | 0.78 |
| Ouro14t | anchor_binned4_geom (offline) | 2.47 | 0.49 / 0.14 / 1.2e-2 | 2.5% | **1.27** | **0.74** |
| Ouro14t | subsec_prof=b4g (hybrid) | 2.47 | 0.48 / 0.36 / 2.0e-2 | 3.3% | 1.36 | 0.78 |
| Ouro14t | subsec_I (online secant) | 2.67 | 1.6 / 0.30 / 6.1e-2 | 5.5% | 1.47 | 0.83 |
| Ouro14t | anchor_magscalar | 3.16 | 2.0 / 0.33 / 1.3e-2 | 3.4% | 1.30 | 0.74 |
| Ouro26t | jac | 3.26 | 1.8 / 1.4 / 1.8 | 32.0% | 1.26 | 0.66 |
| Ouro26t | binned4_geom (offline) | **2.42** | 0.60 / 8.8e-2 / 7.2e-3 | 2.2% | 1.23 | 0.68 |
| Ouro26t | anchor_binned4_geom (offline) | 2.43 | 0.53 / 7.2e-2 / 6.7e-3 | 2.1% | **1.13** | **0.61** |
| Ouro26t | subsec_prof=b4g (hybrid) | 2.52 | 0.60 / 0.17 / 4.2e-2 | 4.5% | 1.23 | 0.68 |
| Ouro26t | subsec_I (online secant) | 2.54 | 2.1 / 0.25 / 4.4e-2 | 5.8% | 1.35 | 0.72 |
| Ouro26t | anchor_magscalar | 2.80 | 1.9 / 0.38 / 1.5e-2 | 2.9% | 1.17 | 0.65 |

- a0w4 K=3 paired (op − jac): Ouro14t b4g ΔKL −1.65 [−1.85, −1.47], Δmismatch −33.7pp; Ouro26t anchor_b4g ΔKL −1.83 [−2.07, −1.60], Δmismatch −29.9pp [−33.2, −26.7].
- ctx별 a0w4 rounds→1e-3 (b4g / jac): Ouro14t <512 2.67 / 3.65, 512–2047 2.49 / 3.78, ≥2048 2.13 / 3.89; Ouro26t 2.50 / 3.12, 2.53 / 3.33, 2.15 / 3.31 — **operator 이득은 긴 context에서 더 크다**.
- 작은 보정 regime (a1w3 K=1): 비-anchor op는 여전히 해롭고 (Ouro26t b4g ΔKL +6.3e-2 [+5.1e-2, +7.5e-2]), anchor 전문가는 해악을 줄이지만 없애지는 못함 (+1.7e-2 [+1.2e-2, +2.2e-2]); K=2부터는 anchor가 유의하게 낫다 (−2.0e-3 [−2.4e-3, −1.6e-3]).
- online secant (subsec_I)는 K=1에서 Jacobi보다 나쁠 수 있음 (Ouro26t +0.24 [+0.04, +0.45]) — K=1에는 secant history가 없어 초기값 A0=I(Picard형)만 적용됨.
cal에서 관측한 순위(b4g ≈ anchor_b4g ≈ subsec_prof < subsec_I < jac)가 test에서 그대로 재현.

### 1b. stride (sequential rounds = latency proxy; Ouro native 4)

| model | rounds | schedule · method | KL | mismatch | Δ vs 같은 스케줄 jac (95% CI) |
|---|---|---|---|---|---|
| Ouro14t | 2 | s13_11 · jac | 1.84e-2 | 3.5% | (최선; operator는 모두 악화) |
| Ouro14t | 3 | s13_12 · gate0.3=b4g | 2.26e-3 | 0.7% | ΔKL −1.14e-3 [−1.48e-3, −8.1e-4], ΔMM −0.75pp [−1.53, −0.06] |
| Ouro14t | 3 | s13_12 · anchor_b4g | — | — | ΔKL −6.6e-4 [−1.21e-3, −3e-5] |
| Ouro14t | 3 | s112 · anchor_b4g | — | — | ΔKL −2.8e-4 [−7.7e-4, +3.0e-4] **(n.s. — policy split에서의 유의 결과가 test에서 재현 안 됨)** |
| Ouro14t | 3 | s112 · b4g (비-anchor) | — | — | ΔKL +8.4e-3 [+4.7e-3, +1.3e-2] (악화) |
| Ouro26t | 2 | s13_11 · jac | 1.16e-2 | 2.3% | (최선; anchor +1.7e-2, b4g +6.3e-2 악화) |
| Ouro26t | 3 | s13_12 · anchor_b4g | **1.43e-3** | **0.7%** | ΔKL −2.0e-3 [−2.4e-3, −1.6e-3], ΔMM −0.75pp [−1.38, −0.13] |
| Ouro26t | 3 | s112 · anchor_b4g | 1.44e-3 | 0.8% | ΔKL −6.6e-4 [−8.3e-4, −5.1e-4] vs s112 jac 2.10e-3; ΔMM n.s. |
| Ouro26t | 3 | w4_K3 · jac → anchor_b4g | 1.84 → 6.7e-3 | 32% → 2.1% | 공격적 스케줄 구제 (그래도 보수적 스케줄보다 열세) |

### 1c. Huginn stride (native 32; operator 없음, Jacobi)

| rounds | schedule | evals | KL | mismatch | Δ vs E1 (95% CI) |
|---|---|---|---|---|---|
| 6 | P28 | 60 | 3.28e-2 | 6.5% | ΔKL +2.3e-2 [+1.2e-2, +3.7e-2] |
| 7 | E4 | 68 | 1.94e-2 | 3.5% | ΔKL +9.9e-3 [+3.1e-3, +1.9e-2] |
| 8 | **E1 (16:1/8:2/4:2/4:3)** | **52** | 9.59e-3 | 2.3% | — |
| 8 | full_K8 | 256 | 9.53e-3 | 2.3% | ΔKL −6e-5 [−2.6e-4, +8e-5], ΔMM 0 → **E1 = full_K8 품질, eval 1/4.9 (재현)** |
| 8 | R (aggressive late) | 52 | 2.87e-2 | 4.0% | ΔKL +1.9e-2 [+8.5e-3, +3.5e-2], ΔMM +1.8pp [+0.25, +3.4] (**재현**) |
| 10 | P24 | 56 | 4.33e-3 | 1.8% | ΔKL −5.3e-3 [−1.0e-2, −1.5e-3] |
| 12 | u8_K3 | 96 | 1.28e-3 | 0.8% | |
| 16 | u4_K2 | 64 | 3.42e-4 | 0.5% | |
| 16 | u4_K2 + newton_fd (순차 진단) | 92 | 1.9e-5 | 0.3% | 진단 전용 |

Huginn 단일 window (test, 397 위치; rounds→KL≤1e-3, cap 8):

| method | a0w32 rt | a0w32 K4 / K8 KL | Δ K8 KL vs jac (95% CI) | a16w16 rt | a24w8 rt |
|---|---|---|---|---|---|
| jac | 5.42 | 9.6e-2 / 9.5e-3 | — | 0.91 | 0.19 |
| bro_msec_0_m4 (online) | 5.42 | 9.7e-2 / 7.8e-3 | −1.7e-3 [−4.0e-3, −9e-5] (소폭 유의) | 0.91 | 0.18 |
| magscalar (offline) | 5.41 | 9.9e-2 / 1.2e-2 | +2.6e-3 [+1e-4, +6.0e-3] | 0.91 | 0.20 |
| aa2 (online) | 5.72 | 0.12 / 1.8e-2 | +8.1e-3 [+2.1e-3, +1.8e-2] | 0.98 | 0.21 |
| binned4_geom (offline) | 7.51 | 0.35 / 9.9e-2 | +8.9e-2 [+6.7e-2, +0.115] | 1.56 | 0.25 |
| newton_fd_g0.3 (순차 진단) | 4.96 | 9.6e-2 / 4.8e-3 | 진단 전용 | **0.29** | **0.10** |

cal의 부정적 결과 재현: 벡터 적합 최선 operator가 rollout 최악. online Broyden만 K8에서 작은 유의 이득 (rounds 지표는 동일).

### 1d. Dory
Dory stride test (1600 위치, Jacobi; native 4; Δ는 w4_K2 대비 paired):

| rounds | schedule | evals | KL | mismatch | Δ vs w4_K2 |
|---|---|---|---|---|---|
| 1 | w4_K1 | 4 | 4.7e-3 | 1.9% | ΔKL +4.6e-3 [+3.8e-3, +5.4e-3], ΔMM +1.8pp [+1.1, +2.6] |
| 2 | **s31_11 (3:1/1:1) = w4_K2** | 4 / 8 | 1.7e-4 | 0.1% | 동일 (공격적 early가 안전) |
| 2 | s13_11 (보수적 early) | 4 | 5.3e-4 | 0.4% | ΔKL +3.6e-4 [+2.1e-4, +5.5e-4], ΔMM +0.3pp [+0.06, +0.7] |
| 2.69 | A4 adaptive (tol 1e-2) | 10.8 | 1.8e-5 | 0.0% | ΔKL −1.5e-4 [−2.3e-4, −9.2e-5] |
| 3 | s112 | 4 | 5.1e-5 | 0.2% | ΔKL −1.2e-4 [−1.9e-4, −6.4e-5] |

Ouro와 반대로 Dory는 **공격적 early가 보수적 early보다 낫다** (수축형 recurrence). residual adaptive가 실제로 라운드를 줄이는 유일한 모델 (policy 결과 재현).
Dory 단일 window (test 1600; fitted operator는 cal에서 무의미해 shortlist 제외):

| method | a0w4 K1 / K2 KL | a0w4 rt1e-3 | a1w3 rt | a2w2 rt |
|---|---|---|---|---|
| jac | 4.7e-3 / 1.7e-4 | 1.40 | 0.60 | 0.27 |
| aa2 | 4.7e-3 / 1.7e-4 | 1.40 | 0.60 | 0.27 |
| subsec_I_m4 (A0=I) | **10** / 4.1e-2 | 2.57 | 1.12 | 0.46 |

수축 map에서는 A≈0 (Jacobi)이 최적이고 A0=I 계열은 K=1에서 붕괴 (cal 결과 재현).

## 2. rollout-level LODO (profile을 target 데이터셋 없이 재적합 → target에서 평가)

C6 벡터 LODO (`results/corrop/C6/lodofit_*.json`, `lodo_*`): geom/binned4_geom lodo−in ≤ .005 (세 모델 5개 데이터셋), 공유 low-rank는 +.007…+.106 (mmlupro 최대).
rollout LODO: predeclared `lodo[ds].test_target` 40문제 × 8위치, 같은 위치에서 in-distribution profile과 paired (`results/corrop/C6/lodo_roll_*.json`).

| model | target | 비교 | LODO | in-dist | Δ (95% CI) |
|---|---|---|---|---|---|
| Ouro14t | math500 | a0w4 K3 anchor_b4g | 6.72e-3 | 6.91e-3 | −1.9e-4 [−3.6e-4, −4.6e-5] |
| Ouro14t | math500 | s112 anchor_b4g | 1.66e-3 | 1.71e-3 | −5.6e-5 [−1.6e-4, −2e-6] |
| Ouro14t | math500 | s13_12 anchor_b4g | 1.38e-3 | 1.37e-3 | n.s. (jac 2.22e-3) |
| Ouro14t | mmlupro | a0w4 K1 anchor_b4g | 0.817 | 0.809 | +7.7e-3 [+5.2e-3, +1.0e-2] (≈1%) |
| Ouro14t | mmlupro | a0w4 K3 anchor_b4g | 1.75e-2 | 1.78e-2 | −2.8e-4 [−4.5e-4, −1.2e-4] |
| Ouro14t | mmlupro | s13_12 anchor_b4g | 3.96e-3 | 3.85e-3 | +1.2e-4 [+7.5e-5, +1.6e-4] (jac 5.20e-3) |
| Ouro14t | mmlupro | s112 anchor_b4g | 5.70e-3 | 5.40e-3 | +2.9e-4 [+4.8e-5, +6.6e-4] |
| Ouro26t | math500 | a0w4 K3 anchor_b4g | 4.81e-3 | 4.90e-3 | −8.6e-5 [−1.6e-4, −2.7e-5] |
| Ouro26t | math500 | s13_12 anchor_b4g | 9.45e-4 | 9.94e-4 | −4.9e-5 [−1.2e-4, −6e-6] (jac 2.64e-3) |
| Ouro26t | math500 | s112 anchor_b4g | 9.79e-4 | 9.69e-4 | +9.7e-6 [+2.9e-6, +1.7e-5] (jac 1.75e-3) |
| Ouro26t | mmlupro | a0w4 K1 anchor_b4g | 0.861 | 0.819 | +4.2e-2 [+2.7e-2, +5.6e-2] (≈5%) |
| Ouro26t | mmlupro | a0w4 K3 anchor_b4g | 1.38e-2 | 1.37e-2 | n.s. |
| Ouro26t | mmlupro | s13_12 anchor_b4g | 2.27e-3 | 2.21e-3 | +5.8e-5 [+4e-6, +1.2e-4] (jac 5.41e-3) |
| Ouro26t | mmlupro | s112 anchor_b4g | 2.83e-3 | 2.81e-3 | n.s. (jac 4.11e-3) |

→ 데이터셋을 빼고 적합해도 rollout KL 차이는 in-dist 대비 ±5% 이내이고 Jacobi 대비 이득은 유지. operator는 데이터셋 특이적이지 않다.

## 3. BF16 parity (`results/corrop/C6/win_test_{bf16,fp32}chk.json`, test 20문제 × 4위치, 각 dtype 내 native-vs-native)

- method 순위는 BF16과 FP32에서 동일; K=1–2 KL은 ~5% 이내.
- BF16에서는 수렴 KL floor가 ~1e-4 (Ouro; FP32 1e-8) / 2–4e-4 (Huginn late, Dory). 따라서 rounds→1e-3가 +0.1–0.3 증가 (Huginn a24w8 .23→.53, Dory a1w3 .62→.90). Ouro14t a0w4: anchor_b4g 2.36 (bf16) / 2.26 (fp32), jac 3.88 / 3.65.
- 함의: BF16 배포에서는 1e-3 기준이 floor에 가까워 Huginn late/Dory의 "rounds-to-1e-3" 지표는 해석에 주의.

## 4. 실측 H200 timing
원자료 `results/corrop/C6/bench_{ouro14t,ouro26t,huginn,dory}.json` (`scripts/corrop_benchmark.py`, `configs/corrop_jobs/c6_bench.jobs`, 다른 job 없이 단독 실행).
조건: H200 1장, **bf16**, decode 1 token의 recurrent-core만 (pre/readout/coda 제외·미기록), per-loop static KV, B ∈ {1,4,16} × ctx ∈ {512,2048}, CUDA graph와 eager 각각 median.
sched = 세그먼트별 K 라운드 × [W 깊이를 한 번에 처리하는 grouped core 호출 + batched 보정 커널]. 커널 파라미터는 random(지연은 값과 무관); bench의 `geom` 커널은 `binned4_geom`/anchor 전문가 비용의 proxy (bin 선택 비용은 별도 측정 안 함).
grouped-vs-serial 첫 라운드 최대 상대차 6.8e-3 (Huginn) – 3.8e-2 (Ouro26t a0w4): bf16 연산 순서 차이로 해석했으나 FP32 grouped 확인은 미실시.

**같은 품질 축에서 본 speedup** (test 품질은 §1; speedup = sequential graph median / schedule graph median; 마지막 열은 6개 (B,ctx) 조건의 graph 범위)

| model (seq ms) | schedule (method) | 라운드 / eval | test KL / mismatch | B1·512 | B16·2048 | 범위 |
|---|---|---|---|---|---|---|
| Ouro14t (18.4–60.2) | s13_11 (jac) | 2 / 4 | 1.8e-2 / 3.5% | 1.84× | 1.19× | 1.19–1.84× |
| | s112 (anchor_b4g) | 3 / 4 | 3.2e-3 / 0.9% | 1.26× | 1.08× | 1.08–1.27× |
| | s13_12 (gate0.3=b4g) | 3 / 7 | 2.3e-3 / 0.75% | 1.16× | 0.70× | 0.70–1.16× |
| | w4_K3 (b4g) | 3 / 12 | 9.2e-3 / 1.9% | 1.04× | 0.44× | 0.44–1.04× |
| Ouro26t (36.8–120.5) | s13_11 (jac) | 2 / 4 | 1.2e-2 / 2.3% | 1.84× | 1.19× | 1.19–1.84× |
| | s112 (anchor_b4g) | 3 / 4 | 1.4e-3 / 0.8% | 1.27× | 1.09× | 1.09–1.27× |
| | s13_12 (anchor_b4g) | 3 / 7 | 1.4e-3 / 0.75% | 1.18× | 0.70× | 0.70–1.18× |
| | w4_K3 (anchor_b4g) | 3 / 12 | 6.7e-3 / 2.1% | 1.07× | 0.44× | 0.44–1.07× |
| Huginn (44.6–106.2) | full_K8 (jac) | 8 / 256 | 9.5e-3 / 2.3% | 2.15× | 0.25× | 0.25–2.15× |
| | **E1** (jac) | 8 / 52 | 9.6e-3 / 2.3% | **3.17×** | **1.10×** | 1.10–3.17× |
| | E4 (jac) | 7 / 68 | 1.9e-2 / 3.5% | 3.45× | 0.87× | 0.87–3.45× |
| | P24 (jac) | 10 / 56 | 4.3e-3 / 1.8% | 2.70× | 0.97× | 0.97–2.70× |
| | u4_K2 (jac) | 16 / 64 | 3.4e-4 / 0.5% | 1.69× | 0.82× | 0.82–1.72× |
| Dory (24.9–37.1) | w4_K1 (jac) | 1 / 4 | 4.7e-3 / 1.9% | 3.72× | 3.53× | 3.53–3.78× |
| | w4_K2 (jac) | 2 / 8 | 1.7e-4 / 0.1% | 1.86× | 1.77× | 1.77–1.89× |
| | s31_11 (jac) | 2 / 4 | 1.7e-4 / 0.1% | 1.94× | 1.91× | 1.91–1.95× |

eager speedup 범위도 같은 경향 (예: Huginn E1 1.16–3.89×, Ouro s112 1.10–1.33×, Dory s31 1.90–2.03×). 전체 행(커널별, 6조건별)은 JSON.

관찰:
- **B=1·짧은 ctx에서는 라운드 수 ≈ 지연**: W 깊이 grouped 호출 1회가 순차 1깊이와 비슷한 비용 (Dory w4_K1 3.7× ≈ 4/1, Ouro s13_11 1.84× ≈ 4/2).
- **B·ctx가 커지면 eval 수가 지연을 결정**: grouped 호출이 memory/compute bound로 바뀌어 eval이 많은 스케줄은 무너진다 — Huginn full_K8 2.15× → 0.25×, Ouro w4_K3 1.04× → 0.44×. eval이 적은 스케줄(Huginn E1 52, Ouro s112 4)만 B16·ctx2048에서도 ≥1.08×를 유지. Dory는 모델이 작아 전 조건에서 거의 일정.
- **Ouro 실제 이득은 작다**: 품질 0.8–0.9% mismatch 수준의 최선은 s112 + anchor 1.08–1.27× (상한 4/3=1.33×). Ouro26t에서는 s112(eval 4)가 s13_12(eval 7)와 품질이 같으면서 (1.44e-3 vs 1.43e-3) 모든 조건에서 빠르다; Ouro14t는 s13_12가 KL이 조금 낮지만(2.3e-3 vs 3.2e-3) B4·ctx2048과 B16에서 1 미만. 전체 window K3는 latency 이득이 없다.
- **Huginn에서 E1은 full_K8과 같은 품질로 1.5–4.4× 더 빠름** (2.15→3.17×, 0.25→1.10×). eval 절감이 throughput 조건에서 결정적.
- **보정 커널 비용**: geom proxy ≤4%, lowrank64 ≤1%, aa2 ≤8% (Huginn); bro4는 Huginn에서 큼 (E1 3.17→2.42×, full_K8 2.15→1.03×) — 이득 없는 online secant을 Huginn에 쓸 이유가 더 줄어듦.
- 한계: 기존 engine 구현 그대로 측정했고 커널 최적화(fused 보정 커널 등)는 하지 않음; readout 제외라 end-to-end 비율은 이보다 희석됨; AR(근사 KV) 지연은 미측정.

## 신규성 점검 (mandatory; `docs/CORRECTION_OPERATOR_LITERATURE.md`)

| 선행 | 이미 있는 수학 요소 | 이번 실험과의 관계 | 우리 결과의 위치 |
|---|---|---|---|
| LoopFold Eq.3 (Song et al. 2026) | 공동학습된 공유 선형 discrepancy 전파 | frozen 모델에 사후 적합한 공유 low-rank `lr{r}` = 그 offline 대응물 | 공유 선형은 벡터 .68–.73, rollout에서 구조적 op보다 열세 (C2/C3 cal); 벡터 LODO에서 분포 의존 (+.007…+.106) vs 구조 op ≤ .005, rollout LODO ±5%. **우리의 차이는 "공유 행렬"이 아니라 상태-정렬 저자유도 사상** |
| DEER / DeepPCR (2023) | 블록 Newton + scan / 병렬 cyclic reduction | `newton_fd`가 DEER식 국소 Newton의 (순차 FD) 헤드룸 진단 | Ouro는 lin_err ≫ 1이라 Newton 헤드룸 작음; Huginn late에서만 3× — 병렬 저비용 회수는 못 함 |
| Quasi-DEER / ELK (2024) | 대각 Jacobian, LM/Kalman 감쇠 | `diag`, `block`, `lm_*` | diag ≈ scalar (.79–.87); lm 은 Jacobi 이하; lm_prof는 실패 (err 192/192) |
| LDS unification (2025/TMLR 2026) | Jacobi/Picard/Newton/quasi-Newton = A 선택 | 전체 실험이 이 틀(`d = β(r + A d)`) 안에 있음 | **새 수학 아님**; 새로운 것은 A의 경험적 형태 |
| Parallel Broyden (Tanoh & Linderman, 2026-11) | DPLR trajectory secant, compressed scan | `bro_msec_*`, `subsec_*`, hybrid `bro_msec_prof=` | online secant은 Ouro a0w4에서 Jacobi 대비 −1.2 라운드지만 offline 구조 op보다 0.1–0.2 라운드 열세, Huginn에서는 rounds 지표 ≈ Jacobi (test K8 KL만 소폭 유의 −1.7e-3); offline op 위의 secant 갱신(hybrid)은 이득 없음 |
| Anderson / TAA (ParaTAA 2024) | 혼합/삼각 Anderson | `aa*`, `taa*` | 전 모델에서 Jacobi 이하 또는 동등 |
| Parareal / MGRIT / PFASST | coarse-fine defect correction | `coarse8–32` (coarse operator); 깊이 구간 stride | coarse op .70–.79; MGRIT 다층/PFASST는 **미실시** |
| OpInf / ROM / balanced truncation, DWR | 저차원 사영 operator, goal-oriented 가중 | low-rank family, C4 goal-weighted fit | goal 가중 재적합 기각 (이득 없음/과적합) |
| MPE/RRE/vector-ε | 반복열 외삽 | — | **미실시** (예산 우선순위; 기록) |

정직한 위치: 개별 수학 요소(선형 A, secant, Newton, scan, coarse, goal 가중)는 모두 선행 연구에 있다. 이번 결과에서 새롭다고 말할 수 있는 것은 **경험적 사실 3가지**뿐이다:
(1) pretrained looped LLM에서 실제 보정 전파 `T`의 지배 성분이 native update 방향 `y−x`(d에 직교화)에 놓이고 그 계수가 세 모델에서 ≈ −0.53으로 거의 같다 (step-크기 조절 구조);
(2) 이 4–16 계수짜리 frozen operator(+anchor 전문가)가 D=4 모델에서 공유 선형(LoopFold식)·online secant(Broyden식)보다 rollout에서 낫고 데이터셋 비의존적이다;
(3) 같은 operator가 D=32 Huginn에서는 벡터 정확도(cos .93)에도 불구하고 rollout에서 실패하며, Huginn의 실제 이득은 operator가 아니라 출력 민감도에 맞춘 depth-aware stride (aggressive early)에서 나온다.
(2)(3)은 teacher-forced 품질·라운드 지표이며 실제 latency 이득은 아래 timing 절의 범위로 한정된다.

## 어디서 깨지는가 (실패 원인 분해)

| 단계 | Ouro14t/26t | Huginn | Dory |
|---|---|---|---|
| 예측 가능성 (벡터) | 중간 (.36–.49) | 높음 (.25–.33, cos .93) | 예측할 신호 없음 (T/c ≈ .01) |
| 국소 선형성 | 깨짐 (lin_err ≫ 1) | early 깨짐 / late 성립 | 성립하나 무의미 |
| rollout 전이 | 성립 (a0w4 −1.3 라운드) / 작은 보정 regime에서 해악 → anchor로 완화 | **깨짐** (compounding, off-policy) | — |
| stride 이득 | D=4라 상한 1–2 라운드 | 크다 (eval 5×, 라운드 2–4×) | 거의 공짜 |
| 실제 latency (bf16, core) | s112+anchor 1.08–1.27× (상한 1.33×); eval 많은 스케줄은 B16에서 <1 | E1 1.10–3.17× (full_K8 0.25–2.15×) | 2 라운드 1.8–1.95× |

## 다음 최소 판별 실험 (권고, 미실행)
1. **Huginn on-policy profile**: operator 적용 궤적에서 다시 수집한 pair로 재적합(DAgger식 1–2회) → compounding/off-policy 가설 직접 검정. 비용: C1 trace 1회분.
2. **step-방향 operator의 해석적 형태**: `T ≈ α d + γ‖d‖ q_step`을 정규화 층의 Jacobian 구조(RMSNorm 이후 step 크기 조절)로 유도해 계수 −0.53의 기원 확인 — 학습 없는 operator 가능성.
3. **Huginn late-depth 병렬 Newton 근사**: late 선형 regime에서 FD-Newton 헤드룸(3×)을 step-방향 rank-1 Jacobian 근사로 회수 가능한지 (병렬, extra call 0).
4. AR/approximate-KV 실측은 별도 승인 필요 (미실시).
