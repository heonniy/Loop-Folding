# CORROP-v3 V2 — 안정적인 correction operator (old cal tournament)

설정: old cal split 40문제 × 4위치 (모델당 160위치, 35 problem group), teacher-forced, FP32, exact prefix KV.
operator는 old fit split의 실제 적용 보정 쌍으로 적합 (`scripts/corrop_v3_fit.py`, 보고 `results/corrop_v3/V2/fit_*.json`).
window rollout: `results/corrop_v3/V2/win_*.json`, schedule rollout: `stride_*.json` (`analysis/corrop_v3_aggregate.sh v2`).
95% CI는 problem-group paired bootstrap (1000). 이 문서의 수치는 선택(cal) 단계 결과이고, 최종 비교는 fresh test (V5)에서 한다.

## 후보 operator (전부 depth별 소수 계수, frozen)

| 이름 | 형태 | 성질 |
|---|---|---|
| `scalar_d` | α_i d | 선형·홀수 |
| `lin_u` | α_i d + c_i (û·d) û, û = step 방향 | 선형·홀수, signed rank-1 |
| `lin_urxp` | α_i d + Eᵀ M_i E d, E = 정규직교화한 (u, r, x, p) | 선형·홀수 (E가 d와 무관) |
| `a_lin_urxp` | window anchor별 `lin_urxp` 전문가 | 선형·홀수 |
| `b4_lin_urxp` | ‖d‖/‖x‖ 4구간별 `lin_urxp` 전문가 | 구간 내 선형·홀수 |
| `rw_*` | 쌍별 1/‖T‖² 가중 적합 (모든 쌍 동일 비중) | 선형·홀수 |
| `ret_*` | retract_g(y + A d) − y : 정확한 구면 곡률 추가 | 곡률 보정 |
| `hyb_m0` | `lin_urxp` + m/(m+m0)·γ‖d‖q_u | 작은 d에서 2차로 사라지는 step 항 |
| `~q<n>` / `~l<λ>` / `~d<lo>-` | 전파 길이 절단 / 감쇠 / late-depth만 적용 | 전파 안정화 |
| `pnewton_*` | 이전 round d 방향 병렬 probe FD (extra lane) | Huginn late Jacobian 근사 |
| 기준 | `jac`, v2 `binned4_geom` / `anchor_binned4_geom` | |

## 1. Ouro: 선형·홀수 operator가 v2 geom을 K ≥ 2에서 크게 앞선다

a0w4 (첫 loop 포함 4깊이 window), KL mean:

| 모델 | operator | K1 | K2 | K3 | rounds→1e-3 |
|---|---|---|---|---|---|
| Ouro14t | jac | 2.60 | 1.47 | 1.55 | 3.87 |
| | v2 `binned4_geom` | 0.380 | 0.133 | 0.0108 | **2.31** |
| | v2 `anchor_binned4_geom` | 0.394 | 0.156 | 0.0118 | 2.38 |
| | `lin_u` | 0.408 | **0.0229** | 4.5e-3 | 2.52 |
| | `lin_urxp` | 0.431 | 0.0231 | 4.1e-3 | 2.50 |
| | `ret_lin_urxp` | 0.570 | 0.0229 | 3.95e-3 | 2.58 |
| | `ret_b4_lin_urxp` (DAgger profile) | 0.415 | 0.0276 | **3.35e-3** | 2.48 |
| Ouro26t | jac | 1.84 | 1.39 | 1.73 | 3.33 |
| | v2 `binned4_geom` | 0.833 | 0.149 | 0.0113 | 2.55 |
| | v2 `anchor_binned4_geom` | 0.721 | 0.104 | 9.4e-3 | 2.56 |
| | `lin_u` | 0.758 | **0.0229** | 2.5e-3 | 2.47 |
| | `b4_lin_urxp` | 0.927 | 0.0262 | 1.9e-3 | 2.55 |
| | `ret_b4_lin_urxp` | 0.995 | 0.0313 | **1.46e-3** | **2.42** |

- K2에서 4.5–6.8배, K3에서 3–6배 낮은 KL. v2 geom은 K1(첫 라운드, 큰 d)에서만 약간 낫다 — V1의 두 regime 그대로:
  짝수 step 항은 큰-d 첫 라운드에만 유효하고 이후 과보정.
- **retraction (구면 곡률)**: Ouro에서 K3을 소폭 개선 (Ouro26t 1.9e-3 → 1.46e-3), K1은 악화. 벡터 에너지도 소폭 개선.
- **크기 구간 선형 전문가 (`b4_lin`)**: 쌍별 상대 오차까지 Jacobi 이하로 내린 유일한 계열 (Ouro14t 0.817, Ouro26t 0.816;
  pooled 선형은 1.17–1.21).
- **hybrid** (`hyb_m0.3`): `lin_urxp`와 거의 같음 — 게이트된 step 항이 추가로 설명하는 것이 없다.
- **DAgger (on-policy 재적합 1회, Ouro14t)**: 벡터 에너지 0.469 → 0.455 (b4), rollout은 동일 범위 (lin_u K2 0.0229 → 0.0230).
  off-policy 분포 이동은 Ouro에서 병목이 아니다.

## 2. Huginn: 발산은 고쳤지만 Jacobi보다 의미 있게 낫지는 않다

a0w32 (32깊이 window), KL mean; rounds→1e-3은 cap 8 (도달률 괄호). v2 geom 변형·학습 없는 행은 `hug_a`, 적합 operator 행은
`hug_b` 실행 (같은 160위치; jac 값 동일):

| operator | K2 | K4 | K8 | rounds→1e-3 | ΔKL K8 vs jac (95% CI) |
|---|---|---|---|---|---|
| jac | 0.289 | 0.0567 | 3.33e-3 | 5.78 (0.66) | – |
| v2 `binned4_geom` | 0.649 | 0.276 | 0.0901 | 7.61 (0.41) | +0.087 [+0.059, +0.120] |
| v2 geom `~q2` (전파 2 lane 절단) | 0.828 | 0.142 | 6.0e-3 | 6.27 (0.65) | +2.7e-3 [+7.6e-4, +4.7e-3] |
| v2 geom `~d24-` (late만) | 0.543 | 0.097 | 0.0106 | 6.34 (0.62) | +7.2e-3 [+4.3e-3, +0.011] |
| v2 geom `~ret` | 1.18 | 0.283 | 0.100 | 7.59 (0.39) | +0.097 [+0.064, +0.138] |
| `ret_s0.5` / `s0.5` (학습 없음) | 1.19 / 8.62 | 1.08 / 7.82 | 1.22 / 7.49 | 발산 | |
| `lin_urxp` | 0.247 | 0.0566 | 5.1e-3 | 5.70 | +1.7e-3 [+5e-4, +3.0e-3] |
| `b4_lin_urxp` | **0.247** | 0.0589 | 5.1e-3 | 5.59 | +1.8e-3 [+6e-4, +3.1e-3] |
| `rw_lin_urxp` | 0.276 | **0.0547** | 3.9e-3 | **5.56 (0.69)** | +6.0e-4 [+1e-4, +1.1e-3] |
| `rw_lin_u` | 0.286 | 0.0562 | **3.26e-3** | 5.72 | −6e-5 [−1.4e-4, +1e-5] |
| `pnewton_l16_c` (probe, +lane) | 0.262 | 0.0549 | 3.40e-3 | 5.63 | +7e-5 [−6.7e-4, +8.4e-4] |
| `pnewton_l16_c_base=b4_lin_urxp` | 12.0 | 2.48 | 4.85 | 발산 | |

schedule (stride) 결과도 같다: E1 (8 rounds, 52 evals) jac 3.25e-3, `rw_lin_urxp` 3.29e-3, `b4_lin_urxp` 4.31e-3;
E1ov (14 rounds) `rw_lin_urxp` 1.89e-4 vs jac 2.16e-4; P24 `rw_lin_urxp` 6.64e-3 vs jac 7.50e-3 (같은 위치, CI 미계산).

해석 (V1 근거):
- v2 geom 실패 = **크기 혼합 적합의 과보정 + 32-lane 전파 누적**. 절단(`~q2`)만으로 K8 KL 15배 감소, 선형 형태로 바꾸면 18배 감소.
- 그래도 이득이 작은 이유는 관측 기저 상한 (late T의 ≤ 23%만 설명 가능). 가장 좋은 operator도 Jacobi 대비
  K2 −15%, rounds→1e-3 −0.2 라운드 수준이고 K8에서는 오히려 약간 나쁘다.
- 병렬 probe Newton은 extra lane 비용에도 Jacobi와 통계적으로 같음; base operator와 결합하면 불안정.
- retraction은 Huginn에서 해롭다 (m > 1 regime의 chord geometry, V1 §4).

## 3. Dory

jac가 사실상 최선: a0w4 K2 jac 7.2e-5, `rw_lin_urxp` 6.5e-5 (K3 CI가 0을 겨우 배제, 크기 −9e-7), `lin_urxp`는 불안정 (K3 0.027).
깊이 간 전파가 거의 없어 (‖T‖/‖d‖ ≈ 0.01–0.1) operator가 할 일이 없다.

## 4. 실패 기록 (원인 포함)

| 후보 | 결과 | 원인 |
|---|---|---|
| 학습 없는 scalar 전파 `s0.5`, `ret_s0.5` (Huginn) | 발산 (K8 KL 1–7.5) | 32 lane에 걸친 α=0.5 누적 증폭 |
| v2 geom + retraction (Huginn) | 악화 | 큰-d chord에서 반지름 되돌림이 접평면 성분까지 축소 |
| pooled 선형 op 쌍별 오차 | Jacobi보다 나쁨 (rel 1.01–1.21) | 큰 보정이 적합을 지배 → 작은 보정 과보정 |
| `pnewton` + base op (Huginn) | 발산 | probe FD 방향이 operator 궤적에서 부정확 |
| Dory 선형 op | 불안정 / 과적합 (`b4_lin` val 1.40) | 신호 없음 + 적은 쌍 (1440) |
| hybrid gate | 이득 없음 | 선형 부분이 이미 step 성분을 흡수 |
| DAgger (Ouro14t) | 이득 없음 | on/off-policy 분포 차이가 병목이 아님 |
