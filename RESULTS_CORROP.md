# RESULTS — Correction Operator Discovery (corrop-v2, H200×8, 2026-12-08)

계획 `docs/CORRECTION_OPERATOR_SEARCH_H200.md`. 모든 수치는 **teacher-forced, exact prefix KV**(free-running AR 아님), FP32 (BF16 parity는 §5).
상세/음성 결과: `findings/corrop_mechanism.md`, `findings/corrop_operators.md`, `findings/corrop_stride.md`, `findings/corrop_final.md`; 상태·예산·실패: `RUN_STATUS_CORROP.md`.
**이 문서는 방법론 확정이 아니다** (최종 lock과 AR은 별도 검토).

## 핵심 결론 (5)

1. **보정 전파의 구조**: 상류 보정 d가 하류에 만드는 변화 `T = F(x+d) − F(x)`는 약 90%가 d에 수직이고 고정 저차원 subspace에 있지 않다 (공유 low-rank .68–.73에서 정체). 대신 **native update 방향 `y−x`** 한 개로 대부분 설명된다: `T ≈ α d − 0.53‖d‖ q_step` (q_step = d에 직교화한 y−x), 계수 −0.50…−0.59가 Ouro-1.4B/2.6B·Huginn 전 깊이에서 거의 같다 (cal energy .49/.44/.33 vs Jacobi 1, scalar .80–.87).
2. **D=4 (Ouro)에서는 offline 구조 operator가 최선**: 4–16계수/깊이 operator(`binned4_geom`, anchor 전문가)가 Jacobi 대비 전체 window 수렴을 test에서 3.77 → 2.44 라운드로 줄이고 (K=3 KL 1.7 → 9e‑3, mismatch 36% → 2%), online secant(Broyden/subspace)·hybrid·공유 선형(LoopFold식)보다 낫다. 데이터셋을 빼고 적합해도 rollout 차이 ≤5% (LODO).
3. **D=32 (Huginn)에서는 operator가 실패**하고 이득은 **depth-aware stride**에서 나온다: 벡터 정확도 최고(cos .93)인데도 32-깊이 연쇄에서 Jacobi보다 나쁨. 대신 aggressive-early/conservative-late 정적 스케줄 `E1`이 full-window Jacobi K8과 같은 품질을 **eval 52 vs 256**으로 달성 (test ΔKL −6e‑5 [−2.6e‑4, 8e‑5]), H200 bf16에서 full K8 대비 1.5–4.4× 빠름 (B1 3.17× vs 2.15×); 반대 순서(aggressive late)는 유의하게 나쁨.
4. **Ouro stride 상한은 작다**: 보수적 early(첫 loop step은 정확히) + anchor operator가 3 라운드(native 4)에서 KL 1.4–3.2e‑3, mismatch 0.75–0.9% (s13_12에서 Jacobi 대비 ΔKL −1.1e‑3/−2.0e‑3, 유의). 2 라운드에서는 operator 이득 없음 (Jacobi 1.2–1.8e‑2, mismatch 2–4%). 실측 H200 bf16 core 지연 이득은 eval이 적은 s112에서 1.08–1.27×뿐 (상한 1.33×).
5. **Dory는 강수축** (‖T‖/‖c‖ ≈ 0.01): 보정 operator 불필요, 2 라운드 Jacobi로 mismatch 0.2%.

## 모델별 K 표 (test split; 전체 window a0w{D}, 고정 exact anchor; KL vs native / top-1 mismatch)

K = 병렬 보정 라운드 (K=0: constant 초기 예측만). 셀 = 평균 KL / top-1 mismatch. 마지막 열 rt = KL≤1e‑3 & top-1 일치까지 평균 라운드 (낮을수록 좋음). 원자료 `results/corrop/C6/win_test_*.json`.

**Ouro-1.4B-T** (D=4, window (0,4), 1600 위치)

| method | 종류 | K0 | K1 | K2 | K3 | rt |
|---|---|---|---|---|---|---|
| Jacobi | baseline | 10 / 99% | 2.5 / 50% | 1.5 / 35% | 1.7 / 36% | 3.77 |
| subsec_I (online secant) | online | 10 / 99% | 1.6 / 23% | 0.30 / 15% | 6.1e‑2 / 5.5% | 2.67 |
| subsec_prof=b4g | hybrid | 10 / 99% | 0.48 / 14% | 0.36 / 11% | 2.0e‑2 / 3.3% | 2.47 |
| binned4_geom | offline | 10 / 99% | 0.48 / 14% | 0.12 / 7.4% | **9.2e‑3 / 1.9%** | **2.44** |
| anchor_binned4_geom | offline | 10 / 99% | 0.49 / 14% | 0.14 / 8.1% | 1.2e‑2 / 2.5% | 2.47 |

**Ouro-2.6B-T** (D=4, window (0,4), 1600 위치)

| method | 종류 | K0 | K1 | K2 | K3 | rt |
|---|---|---|---|---|---|---|
| Jacobi | baseline | 11 / 100% | 1.8 / 35% | 1.4 / 28% | 1.8 / 32% | 3.26 |
| subsec_I | online | 11 / 100% | 2.1 / 23% | 0.25 / 12% | 4.4e‑2 / 5.8% | 2.54 |
| subsec_prof=b4g | hybrid | 11 / 100% | 0.60 / 21% | 0.17 / 8.7% | 4.2e‑2 / 4.5% | 2.52 |
| binned4_geom | offline | 11 / 100% | 0.60 / 21% | 8.8e‑2 / 5.8% | 7.2e‑3 / 2.2% | **2.42** |
| anchor_binned4_geom | offline | 11 / 100% | 0.53 / 18% | 7.2e‑2 / 5.8% | **6.7e‑3 / 2.1%** | 2.43 |

**Huginn-3.5B** (D=32, window (0,32), 397 위치)

| method | 종류 | K0 | K1 | K2 | K3 | K8 | rt (cap 8) |
|---|---|---|---|---|---|---|---|
| Jacobi | baseline | 7.0 / 97% | 1.0 / 30% | 0.38 / 17% | 0.19 / 10% | 9.5e‑3 / 2.3% | 5.42 |
| bro_msec_0 (Broyden) | online | 7.0 / 97% | 1.0 / 30% | 0.39 / 17% | 0.18 / 11% | 7.8e‑3 / 1.8% | 5.42 |
| aa2 (Anderson) | online | 7.0 / 97% | 1.0 / 30% | 0.45 / 17% | 0.24 / 14% | 1.8e‑2 / 3.0% | 5.72 |
| binned4_geom | offline | 7.0 / 97% | 1.2 / 36% | 0.72 / 25% | 0.50 / 18% | 9.9e‑2 / 7.8% | 7.51 |
| newton_fd (순차 진단) | diag | 7.0 / 97% | 1.0 / 30% | 0.38 / 17% | 0.19 / 10% | 4.8e‑3 / 1.5% | 4.96 |

**Dory** (D=4, window (0,4), 1600 위치)

| method | 종류 | K0 | K1 | K2 | K3 | rt |
|---|---|---|---|---|---|---|
| Jacobi | baseline | 10 / 98% | 4.7e‑3 / 1.9% | 1.7e‑4 / 0.1% | 1.0e‑4 / 0.0% | 1.40 |
| aa2 | online | 10 / 98% | 4.7e‑3 / 1.9% | 1.7e‑4 / 0.1% | 4.2e‑5 / 0.0% | 1.40 |
| subsec_I (A0=I) | online | 10 / 98% | **10 / 91%** | 4.1e‑2 / 3.2% | 3.8e‑4 / 0.3% | 2.57 |

stride(실제 sliding commit) 최선: Ouro14t 3 라운드 s13_12+gate0.3=b4g KL 2.3e‑3 / 0.7%, Ouro26t s13_12+anchor_b4g 1.4e‑3 / 0.7%, Huginn E1 8 라운드 9.6e‑3 / 2.3% (52 eval), Dory s31_11 2 라운드 1.7e‑4 / 0.1%.

## Headroom (oracle/진단, deploy 아님)

| model | 진단 | 결과 |
|---|---|---|
| Ouro | 국소 선형화 오차 ‖T−J(x)c‖/‖T‖ | 1.2–78 (강비선형) → Newton/DEER식 헤드룸 작음; 순차 FD-Newton은 a1w3에서만 1.30→1.00 라운드 |
| Huginn | 같은 지표 (late) | 0.07–0.09 (선형) → 순차 FD-Newton (16,16) 0.39 vs Jacobi 1.18 라운드, stride u4_K2에서 KL 3.4e‑4 → 1.9e‑5. **병렬 저비용 회수 방법은 못 찾음** |
| Huginn | readout-Fisher tr(Q_i) | depth 8–24 ≈ 0, 31–32 6e‑3–1e‑2 → early 오차는 출력에서 소멸 (stride 근거) |
| 전 모델 | goal-가중 재적합 | 이득 없음/과적합 → 기각 |

## 최선 / 실패 변형

| | Ouro14t/26t | Huginn | Dory |
|---|---|---|---|
| 최선 (window) | `binned4_geom` / `anchor_binned4_geom` (offline) | Jacobi | Jacobi |
| 최선 (stride) | s13_12 (1:1/3:2) + anchor_b4g, 3 라운드 | E1 (16:1/8:2/4:2/4:3) Jacobi, 8 라운드·52 eval | 4:2 / 3:1+1:1, 2 라운드 |
| 실패 | 비-anchor op를 보수적 스케줄에 적용 (s13_11 KL 10×), magnitude gating, 감쇠, lag 커널, hybrid secant, goal 가중 | 모든 offline op (geom/binned/lr/hybrid; 일부 발산), lm_prof (192/192 오류), residual-tolerance adaptive (절감 0) | fitted op 전부 무의미, low-rank 과적합 |

## 실측 H200 timing
bf16, decode 1 token recurrent-core만 (readout 제외), CUDA graph median, B∈{1,4,16}×ctx∈{512,2048}; 전체 표 `findings/corrop_final.md` §4.

| model | 같은 품질의 최선 스케줄 | 라운드/eval | speedup (B1·512 → B16·2048) |
|---|---|---|---|
| Ouro14t/26t | s112 + anchor_b4g (mismatch 0.8–0.9%) | 3/4 | 1.26–1.27× → 1.08–1.09× (상한 1.33×) |
| Ouro14t/26t | s13_12 + op (0.75%) | 3/7 | 1.16–1.18× → 0.70× |
| Huginn | E1 (2.3%, = full_K8 품질) | 8/52 | 3.17× → 1.10× (full_K8: 2.15× → 0.25×) |
| Dory | s31_11 (0.1%) | 2/4 | 1.94× → 1.91× |

B=1에서는 라운드 수가, 큰 B·ctx에서는 eval 수가 지연을 결정한다. 보정 커널 비용은 geom/lowrank/aa ≤8%, Broyden(bro4)은 Huginn에서 최대 −52%.

## 함의 (다음 방법론 검토용, 확정 아님)
- **Corrector**: D4 루프 모델에는 `y−x` 방향 기반 저자유도 operator가 공유 행렬·online secant보다 근거가 있다. 같은 operator를 깊은 루프(D32)에 바로 쓰면 안 된다 (연쇄 누적) — on-policy 재수집 재적합이 최소 판별 실험.
- **Stride/Window**: Huginn류 깊은 루프는 출력 민감도에 맞춘 aggressive-early/conservative-late 정적 스케줄이 1순위. residual-only adaptive tolerance는 Ouro/Huginn에서 절감 0. 실측 지연은 B=1에서는 라운드 수, 큰 B·ctx에서는 eval 수가 결정하므로 스케줄 선택 기준에 둘 다 넣어야 한다 (Ouro26t: s112가 s13_12와 같은 품질에 eval 4 vs 7).
- **Predictor**: 모든 결과는 constant 초기 예측기 기준 (linear/charged seed 비교 미실시).
- `T ≈ α d − 0.53‖d‖ q_step`의 해석적 기원(정규화 층 Jacobian) 확인 시 학습 없는 operator 가능.

## 신규성 비교 (요약; 전체 표는 `findings/corrop_final.md`)
선형 A-form(LDS unification), 공유 선형(LoopFold Eq.3), Newton/scan(DEER/DeepPCR), 대각/감쇠(Quasi-DEER/ELK), trajectory secant(Parallel Broyden), Anderson은 모두 선행 연구에 있다. 새로 말할 수 있는 것은 **경험적 사실**뿐이다: (1) 실측 보정 전파가 `y−x` 방향 −0.53 계수로 세 모델에서 공통, (2) 이 저자유도 operator가 D4에서 공유 선형·online secant보다 rollout에서 낫고 데이터셋 비의존, (3) D32에서는 실패하고 stride가 이득의 원천.

## 예산
wall 4.96 h / 10 h, 물리 busy **28.5 GPU-h** / 80 (allocation 39.7 GPU-h; co-location으로 job-hours 합은 60.3). C6만 stage cap 10을 0.16 GPU-h 초과 (reserve 충당). 실패 job 13개 (C2 9, C4 2, C6 2)와 원인·조치는 `RUN_STATUS_CORROP.md`.
