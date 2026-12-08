# CORROP-v3 V3/V4 — schedule, selected-depth path, adaptive policy

데이터: V3 = old cal split 40문제 × 4위치 (FP32, teacher-forced, exact prefix KV). V4 = **fresh policy split** 100문제 × 4위치
(mmlupro 50, mmluprom 50; 100 problem group). 모든 비용은 **rounds = 순차 core 호출 수 (latency proxy)**와
evals = 총 core 호출 수 (병렬 lane 포함). native = Ouro 4, Dory 4, Huginn 32 rounds.
원자료 집계: `results/corrop_v3/V3/{paths_*_oldcal,stride_grid_cal}.json`, `results/corrop_v3/V4/{policy,cascade}_fresh_policy.json`.
V4 수치는 선택 단계 결과 — finalist는 이것으로 고정했고 최종 비교는 fresh test (V5).

## 1. Jacobi schedule = 깊이 부분집합 path (정리 + 실측)

constant-init Jacobi window에서 S = W이면 각 round가 "이미 맞은 깊이 + 한 깊이"를 확정하므로, 결과가 순차 path
(선택한 깊이만 순차 계산, 나머지는 건너뜀)와 **수치적으로 동일**하다. 실측 일치 (`stride_grid_cal.json`, KL 7자리 일치):

| 모델 | Jacobi schedule | = path | KL |
|---|---|---|---|
| Ouro14t | `s112` (1:1/1:1/2:1) | `@0,1,3` | 4.68e-3 |
| Ouro14t | `s13_12` (1:1/3:2) | `@0,2,3` | 2.96e-3 |
| Ouro14t | `o32_2!cold` | `@0,1,3` | 4.68e-3 |
| Dory | `w4K3` | `@1,2,3` | 3.63e-6 |
| Huginn | `E1` (16:1/8:2/4:2/4:3, 52 evals) | `@15,22,23,26,27,29,30,31` (8 evals) | 3.25e-3 |

즉 **Jacobi window의 병렬 lane은 정확도에 기여하지 않는다** — 같은 rounds의 pruned path가 같은 결과를 1/2–1/6 evals로 낸다.
operator(A ≠ 0)가 붙을 때만 lane이 의미를 갖는다.

## 2. 어느 깊이를 계산하는가 (old cal, 전 부분집합 / greedy)

| 모델 | 1 depth | 2 | 3 | 4 (native) |
|---|---|---|---|---|
| Ouro14t | `@0` 0.326 | `@0,3` 0.0164 | `@0,2,3` 2.96e-3 | 1e-9 |
| Ouro26t | `@0` 0.173 | `@0,2` 9.3e-3 | `@0,1,2` 2.54e-3 | 1e-9 |
| Dory | `@2` 4.2e-3 | `@2,3` 7.1e-5 | `@1,2,3` 3.6e-6 | 1e-9 |

- Ouro: depth 0 (첫 loop)은 필수 (0을 빼면 KL > 1). 최적 3-path가 14t/26t에서 다르다 (0,2,3 vs 0,1,2).
- Dory: 첫 loop이 오히려 가장 덜 중요 — 전파가 거의 없어 마지막 두 깊이로 충분.

Huginn (D = 32):

| size | suffix (마지막 n 깊이) | greedy 최적 | 비교 |
|---|---|---|---|
| 4 | 0.0567 | 0.0564 | |
| 6 | 0.0153 | 0.0148 | |
| 8 | 3.33e-3 | 3.16e-3 | E1 (Jacobi 52 evals) 3.25e-3; random 8 0.0156 |
| 12 | 5.09e-4 | 5.15e-4 | |
| 16 | 5.70e-5 | 5.57e-5 | native-prefix `nat16` 6.23e-3 (110배 나쁨) |

- **Huginn은 suffix가 사실상 최적** (greedy와 5% 이내). 중요한 것은 "몇 번 반복하는가"보다 **어느 깊이의 prefix KV에
  attention하는가**: 같은 16 rounds라도 앞쪽 16 (`nat16`)은 6.2e-3, 뒤쪽 16 (`suf16`)은 5.7e-5.
- 해석: Huginn late depth의 state는 거의 고정점 (V1: late T가 작고 선형). 앞 깊이를 건너뛰고 late KV로 바로 들어가도
  수 회 반복이면 같은 고정점으로 수렴한다.

## 3. W/K/S 독립 제어, overlap, warm start (old cal grid)

- **Ouro Jacobi는 warm start에서 망가진다**: `o31_1` warm 1.39 vs cold (`!cold`) 0.0156; `w4K2` = `s31` 1.47.
  warm lane은 첫 loop 출력이 아닌 이전 window 잔여를 이어받아 depth 0 확정을 무효화한다.
- **Huginn은 warm start가 유리**: `o8K2S4` 9.9e-5 vs cold 1.47e-4; `w8K2` 3.99e-3 = `o8K1S4` (같은 rounds).
- overlap (S < W)은 rounds를 늘리는 만큼만 좋아진다 — 같은 rounds에서 suffix path를 이기는 W/K/S 조합은 없었다
  (`E1ov` 14 rounds 2.16e-4 vs `suf12` 12 rounds 5.1e-4 / `suf16` 16 rounds 5.7e-5; 보간하면 path 쪽이 같거나 낫다).

## 4. V4 정적 메뉴 (fresh policy, 400위치) — operator가 실제로 이기는 곳

| 모델 | rounds | 최선 operator 항목 | KL | 같은 rounds 최선 Jacobi/path | KL | v2 최선 |
|---|---|---|---|---|---|---|
| Ouro14t | 2 | `s13_11` `ret_a_lin_urxp` | 0.0244 | `p02` | 0.0257 | anchor geom 0.0705 |
| Ouro14t | 3 | `s13_12` `ret_a_lin_urxp` | **2.68e-3** | `p023` = `s13_12` jac | 5.02e-3 | anchor geom 4.09e-3 |
| Ouro26t | 2 | `s13_11` `ret_a_lin_urxp` | 0.0127 | `p02` | 0.0133 | 0.0350 |
| Ouro26t | 3 | `s13_12` `ret_a_lin_urxp` | **1.63e-3** | `p013` = `s112` jac | 2.90e-3 | 2.10e-3 |
| Huginn | 7 | `P24` `rw_lin_urxp` | 5.56e-3 | `P24` jac | 6.26e-3 | |
| Huginn | 8 | `E1` `rw_lin_urxp` (52 ev) | 3.00e-3 | `suf8` (8 ev) | 3.34e-3 | |
| Huginn | 14 | `E1ov` `rw_lin_urxp` | 9.9e-5 | `E1ov` jac | 1.31e-4 | |
| Dory | 2 | `s31` `rw_lin_urxp` | 1.03e-4 | `p23` = `s31` jac | 1.04e-4 | |

- Ouro: 3 rounds (native 4의 75%)에서 v3 선형 operator가 같은 rounds의 최선 path 대비 **KL 1.8–1.9배 낮고**
  v2 anchor geom 대비 1.3–1.5배 낮다. 2 rounds에서는 path와 거의 같다 (operator 이득 5% 이내).
- Huginn: operator 이득은 같은 schedule 대비 10–25%이지만, 같은 rounds의 suffix path가 1/6 evals로 거의 같은 KL.
  **Huginn의 Pareto는 suffix path가 지배** (suf4/6/10/12/16이 Pareto 위; operator 항목은 P24, E1ov만).
- Dory: 2 rounds path `p23`이 사실상 최선 (operator 차이 1%).

## 5. 실제 adaptive policy (관측 가능 정보만)

### 5a. 잔차 기반 조기 종료 (`~t`, lane 잔차 max ≤ tol이면 segment 종료)

- Ouro: 쓸모 없음. `as13_t1` 3.8–4.0 rounds (native 4와 같음), `aw4_t*` = `w4K3`와 동일 (한 번도 멈추지 않음).
  Ouro의 잔차는 수렴 직전까지 tol보다 크다 → 멈추면 native, 안 멈추면 static.
- Huginn: `aw8_t05` 11.5–11.8 rounds에서 KL 5.8–6.7e-4 — **같은 비용의 static `suf12` (12 rounds, 3.9e-4)에 지배됨**.
- Dory: `aw4_t01` 2.6 rounds 4e-5 vs `p23` 2 rounds 1.0e-4 / `p023` 3 rounds 1.7e-5 — 선 위의 보간일 뿐.

### 5b. confidence cascade (A의 자기 top-1/top-2 log-prob margin ≥ θ면 A, 아니면 B)

θ는 fresh policy에서 "KL ≤ 1.25 × KL(B)인 최대 exit 비율"로 선택 (이 θ를 test에 고정).

| 모델 | A > B (mode) | exit | rounds | KL | B 단독 (rounds, KL) |
|---|---|---|---|---|---|
| Ouro14t | `p0` > `s13_12` ret_a_lin (cont) | 0.25 | **2.50** | 2.89e-3 | 3, 2.68e-3 |
| Ouro14t | `p0` > `s112` a_lin (cont) | 0.30 | 2.40 | 4.86e-3 | 3, 4.16e-3 |
| Ouro26t | `p0` > `s13_12` ret_a_lin (cont) | 0.35 | **2.30** | 1.92e-3 | 3, 1.63e-3 |
| Ouro26t | `p0` > `s112` a_lin (cont) | 0.35 | 2.30 | 2.23e-3 | 3, 1.94e-3 |
| Huginn | `suf8` > `suf16` (restart) | 0.35 | 18.4 | 5.5e-5 | 16, 4.6e-5 (B 단독이 더 쌈) |
| Huginn | `suf6` > `suf12` (restart) | 0.50 | 12.0 | 4.9e-4 | 12, 3.9e-4 |
| Dory | `p23` > `p123` (restart) | 0.70 | 2.90 | 3.1e-5 | 3, 2.7e-5 |

- **Ouro에서만 cascade가 static을 이긴다**: depth 0만 계산한 출력의 자기 margin이 크면 (25–35%) 바로 내보내고,
  아니면 같은 계산을 이어서 (`cont`: depth 0 결과를 B의 첫 segment로 재사용) 3-round schedule로 간다 → 평균 2.3–2.5 rounds,
  KL은 B의 1.1–1.2배. 2.5 rounds의 static 보간 (2 rounds 0.024 ↔ 3 rounds 2.7e-3)보다 훨씬 좋다.
- Huginn / Dory: A의 결과를 B가 재사용할 수 없는 경로 (restart)라 fallback 비용이 커서 static에 진다.
  (suffix path를 이어 계산하는 cont 형태 — suf8 후 앞쪽 깊이를 추가 — 는 path 정의상 불가능: 순서가 다름.)

### 5c. oracle headroom (배포 불가, reference 사용)

위치별로 KL ≤ τ인 가장 싼 정적 항목을 고르는 oracle: Ouro τ = 1e-3에서 2.07–2.18 rounds (3 rounds 이하 정적 항목 중
viol ≤ 5%를 만족하는 것이 없음 → 정적으로는 native 4 rounds), Huginn τ = 1e-3에서 6.8 rounds vs 정적 14 (`E1ov`), τ = 3e-3 5.9 vs 12 (`suf12`).
관측 가능한 신호 (잔차, self margin)로 회수한 몫은 Ouro cascade의 0.5–0.7 round뿐 — **headroom 대부분이 미회수**.

## 6. 함의

- **Stride / schedule**: Jacobi window의 병렬 lane은 그 자체로 정확도를 사지 않는다 (§1). schedule 설계 = "어느 깊이를
  계산할지" 선택 + operator가 있을 때만 lane 사용.
- **Huginn**: suffix path (late depth의 prefix KV로 바로 진입)가 가장 싼 Pareto. 단 **AR에서 건너뛴 깊이의 KV를 어떻게
  채울지는 측정하지 않았다** (모든 수치는 exact prefix KV). 이것이 다음 단계의 핵심 미확인 사항.
- **Ouro**: operator가 3-round에서 실제로 이득 (KL ×0.5), cascade로 평균 2.3–2.5 rounds.
- **adaptive**: 잔차 기반 종료는 세 모델 모두 static 대비 이득 없음; self-margin cascade는 Ouro에서만 이득.
