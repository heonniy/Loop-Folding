# CORROP-v5 → Policy 단계 인계 (frozen corrector / cache contract)

2026-12-09. corrop-v5 실험 결과 (`RESULTS_CORROP_V5.md`) 이후에 작성했다. **Policy 실험은 시작하지 않았다.** 이 문서는 다음 단계가 W/K/S와 runtime 결정을 탐색할 때 고정해서 쓸 operator, cache, fallback, 그리고 측정된 비용표를 정리한다. 연구자 검토 전에는 main merge와 최종 method lock을 하지 않는다.

## 1. 모델별 frozen contract

### 1.1 Ouro-1.4B-Thinking / Ouro-2.6B-Thinking (D=4)

| 항목 | 값 |
|---|---|
| Corrector | `v3:ret_a_lin_urxp` (`src/loopfold/corrop_v3.py` `RetractOp` ∘ `LinBasisOp`, slots u,r,x,p) |
| 계수 profile | v3 frozen (`$LF_RAW/corrop/v3/profiles/ouro14t_dagb.pt` sha256 82a57677…, `ouro26t_b.pt` sha256 3c949320…). v5에서 변경하지 않았다 |
| 적합 데이터 / 목적 | v3 DAgger 궤적, vector ridge (v3 문서). v5 no-refresh own-cache 재적합은 하지 않았다 |
| 전파 | window 전체, λ=1, q 없음 |
| 기준 schedule | `s13_12 = 1:1/3:2` (첫 loop 순차 보호, 3 round / 7 F eval). 대안 `s112 = 1:1/1:1/2:1` (3 round / 4 eval, 품질 낮음) |
| KV | **full** (loop별 bank 4개). 메모리 대안: `f2l` [0,1,3,3] (논리 3/4, KL ~1.3–1.8×), `fl` [0,3,3,3] (논리 1/2, KL ~2–3.4×) |
| terminal bank | **stale**: 마지막 eval의 K/V 그대로, 추가 backbone 호출 0. 해석적 · 학습형 terminal 보정은 모두 기각 |
| quality control | `^K` (terminal KV refresh, 4 round / 8 eval). 배포 경로가 아니다 |
| fallback | same-schedule `jac` (A=0) |

### 1.2 Huginn-0125 (D=32)

| 항목 | 값 |
|---|---|
| Corrector (기본) | **Jacobi, A=0** (operator 호출 없음) |
| KV | `last` (prompt full, decode 토큰은 last loop bank 공유; v4 결정 유지) |
| 조건부 operator (선택 사항) | `v4:w5it1_off_T_c0.75~l0.25`: A(d)=λ·(c0·d + c1·W_h·d), λ=0.25. 계수는 m-bin (cut 0.1) × depth pool ±2 별이고, spectral cap 0.75 (power-iteration 근사; rigorous 상한 ≤0.91) 를 적용한다. profile `$LF_RAW/corrop/v5/profiles/huginn_w5it1.pt` sha256 3ab973fd…, fit 데이터 = fit split 문제 0–31 × 4 position의 Jacobi 궤적 pair (46k). 근거: test (100×4) 에서 K/W ≥0.5 window (w4K2, w8K4) KL −18~19% (CI<1), 그 window의 MM 변화 없음, 그 외 window 0.92–0.99 (E1 MM +0.8pp 경계). 단 절대 Δ ~4.6e-4 (동등성 범위 안) 이고 B1 step latency +12–25% |
| 대안 (DAgger 2차) | `v4:w5it2_on_T_c0.5~l0.25` (profile `huginn_w5it2.pt` sha256 97ee9472…): test 0.88\*/0.88\*, 모든 window ≤1.00, MM 변화 없음 |
| 기각 | v4 whd (원형, 폭주), whd~l0.5 (불안정), Anderson aa2/aa4/taa2, v2 prof, v3 rw/s0.5, Picard; Broyden `bro_msec_0_m4` (test CI 1 포함, BF16 비용 미측정) |
| fallback | jac |

### 1.3 Dory (D=4)

| 항목 | 값 |
|---|---|
| Corrector | Jacobi (A=0). v3 rw는 KL 0.90× 이지만 절대 Δ ≪ 0.001 → 동등성 규칙 |
| KV | full |

## 2. Policy 단계에 주는 interface

### 2.1 허용 action (각 토큰 / 블록)

- schedule body: `W:K[:S]` 단계열 (`/`로 연결), 첫 loop 보호 `1:1/…`, exact anchor `@a…`. 문법은 `src/loopfold/corrop_v4.py` / `corrop_v5.py` 를 따른다.
- 모델별 제약:
  - Ouro: D=4. 첫 loop를 보호하지 않는 window (`w4K2`, `w4K3`) 는 KL 1e-2 ~ 1e-1로 열위다.
  - Huginn: D=32, W ∈ {4,8,16,32}, K ∈ {1..8}, exact anchor ∈ {0,8,16,24}.
- operator는 고정한다 (§1). policy는 operator 계수를 바꾸지 않는다. Huginn 조건부 operator를 쓸지 말지는 policy action으로 둘 수 있다 (on/off 2값).
- KV 정책은 고정한다 (Ouro full, Huginn last). Ouro `f2l` / `fl` 은 메모리 제약 시 별도 실험 조건이다 (물리 압축 미구현).

### 2.2 online으로 관측 가능한 feature (배포 가능; oracle 아님)

- 각 lane의 residual r = Y − X (현재 round 출력과 입력 차이), 적용 correction d, ‖d‖/‖x‖ (= m, Huginn bin cut 0.1), round index, depth index, r의 round 간 감소율.
- 금지 (offline oracle): native 정답 state, exact KV, 미래 state, `Kterm` 등 oracle 오차 지표.

### 2.3 측정 비용표 (H200 BF16, 격리 GPU, CUDA graph, median ms / decode step; `results/corrop_v5/V5/bench_*.json`)

| 모델 | B | ctx | native | 기본 schedule | 대안 |
|---|---|---|---|---|---|
| Ouro-1.4B-T | 1 | 512 / 2048 / 4096 | 18.5 / 25.8 / 36.0 | s13_12 full no-refresh 16.2 / 23.3 / 32.6 | s112 14.8 / 20.7 / 28.8; `^K` 20.7 / 29.7 / 41.6 |
| Ouro-1.4B-T | 4 | 512 / 2048 / 4096 | 22.3 / 34.1 / 49.4 | 20.1 / 35.3 / 55.4 | s112 17.6 / 27.7 / 40.9 |
| Ouro-1.4B-T | 16 | 512 / 2048 / 4096 | 30.4 / 60.3 / 100.1 | 34.5 / 86.7 / 156.2 | s112 25.9 / 55.7 / 95.5 |
| Ouro-2.6B-T | 1 | 512 / 2048 / 4096 | 36.8 / 51.6 / 71.7 | 31.5 / 45.9 / 64.6 | s112 29.1 / 41.2 / 57.4; `^K` 40.7 / 58.7 / 82.5 |
| Ouro-2.6B-T | 4 | 512 / 2048 / 4096 | 44.4 / 68.1 / 98.7 | 39.5 / 69.9 / 110.3 | s112 34.8 / 55.1 / 81.5 |
| Ouro-2.6B-T | 16 | 512 / 2048 / 4096 | 60.8 / 120.5 / 200.2 | 67.9 / 172.4 / 311.2 | s112 51.3 / 111.0 / 190.5 |
| Huginn | 1 | 512 / 2048 / 4032 | 49.1 / 57.6 / 67.5 | w8K4 jac 31.3 / 42.5 / 56.2; E1 jac 15.9 / 20.5 / 26.3 | 조건부 adapter: w8K4 39.3 / 50.5 / 64.0; E1 19.1 / 23.8 / 29.4; w4K2 jac 28.3 / 34.2 / 41.4; w16K4 jac 19.0 / 29.0 / 41.7 |
| Huginn | 4 | 512 / 2048 / 4032 | 54.3 / 65.6 / 79.7 | w8K4 jac 43.5 / 81.2 / 128.7; E1 jac 21.5 / 37.3 / 56.9 | adapter w8K4 52.5 / 90.3 / 138.7 |
| Huginn | 16 | 512 / 2048 | 70.3 / 110.4 | w8K4 jac 94.2 / 236.8; E1 jac 42.4 / 101.0 | adapter w8K4 107.9 / 250.7 (ctx 4032 OOM) |

- Ouro 공유 정책 (fl / f2l) latency는 full과 같다 (±0.1 ms; copy 구현).
- core 호출 / 토큰: Ouro s13_12 3, s112 3, `^K` 4, native 4. Huginn w8K4 16, E1 8, native 32.
- B ≥4 에서는 lane batching의 이득이 줄거나 역전된다. policy는 batch 크기를 state feature로 받아야 한다.

### 2.4 품질 참조 (exact-prefix 1-step, jac 대비; 독립 test)

| 모델 | 비교 | 지표 | 값 |
|---|---|---|---|
| Ouro-1.4B-T | s13_12 full no-refresh vs native (own-cache replay test 24×256) | KL / MM | 5.49e-3 / 2.3% |
| Ouro-1.4B-T | 같은 조건 `^K` | KL / MM | 3.42e-3 / 1.8% |
| Ouro-2.6B-T | s13_12 full no-refresh | KL / MM | 2.28e-3 / 0.8% |
| Ouro-2.6B-T | 같은 조건 `^K` | KL / MM | 1.56e-3 / 0.6% |
| Ouro (양쪽) | f2l / fl vs full (같은 schedule) | KL ratio | 1.76–1.78× / 2.9–3.4× |
| Huginn | adapter vs jac, w4K2 / w8K4 (test 100×4) | KL ratio | 0.82 [0.75,0.92] / 0.81 [0.75,0.94] |
| Huginn | adapter vs jac, 그 외 6 window | KL ratio | 0.92–0.99 (w8K2 0.97\*, x16 0.92\*; E1 MM +0.8pp 경계) |
| Huginn | jac 절대 KL: w4K2 / w8K4 / w8K2 / w16K4 / w32K4 / E1 / P24 / x16w8k4 | KL | 2.5e-3 / 2.5e-3 / 3.8e-2 / 4.3e-2 / 1.5e-1 / 4.3e-2 / 5.2e-2 / 4.4e-4 |
| Dory | rw vs jac (test) | KL ratio | 0.90 (Δ ≪ 0.001) |

## 3. 재현

- split: `configs/corrop_v5_splits/` (family-group, test 동결 후 실행).
- job: `configs/corrop_v5_jobs/*.jobs` (`$LF_PY_KVP`, `$LF_RAW` 환경 변수), timing `configs/corrop_v5_jobs/v5_bench.sh`.
- finalist 동결: `configs/corrop_v5_finalists.json`. 실제 manifest: `configs/corrop_v5_actual_manifest.json`.
- profile은 `$LF_RAW/corrop/{v3,v4,v5}/profiles/` 에 있고 Git에는 넣지 않는다. hash는 위에 적었다.

## 4. 열린 질문 (policy 단계가 아닌 연구자 판단)

- Ouro first+last 공유를 쓰려면 물리 압축 KV 구현과 그 실제 latency / HBM 측정이 먼저 필요하다.
- Huginn 조건부 operator는 KL이 이미 작은 regime에서만 이득이 있다. policy가 큰 K/W를 고를 때만 의미가 있다.
- Ouro AR 50 문제 / Huginn AR 20 문제는 pilot이다. 동등성 증명이 아니다.
