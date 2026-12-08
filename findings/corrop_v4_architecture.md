# corrop-v4 B1/B2 — Huginn 구조별 correction 정보 (prelude · adapter · core block · history · coda)

데이터: `scripts/corrop_v4_huginn_probe.py`, FP32 / TF32 off, exact native prefix KV.
Window는 exact native anchor에서 constant predictor로 시작하고 Jacobi로 푼다.

- **dev**: v3 policy split, 32 problems × 2 positions, 25,088 pairs → `results/corrop_v4/B/b1_pilot_policydev.json`
- **fit (독립 재현)**: 새 v4 fit split, 64 problems, 50,176 pairs → `results/corrop_v4/B/b1_fit_v4fit.json`

두 split의 수치는 소수 둘째 자리까지 일치한다. 아래 표는 fit split 값이고, 괄호 안은 dev 값이다.
표 원본은 `analysis/corrop_v4_btables.py`로 생성한다.

## 0. 실제 구조 (코드 / 가중치로 확인)

- **prelude** (2 blocks): `e = prelude(wte(tok)·emb_scale)`.
  토큰당 한 번 계산되고, 같은 e가 모든 recurrence에 주입된다.
- **h0**: s0 seed에서 나온 trunc-normal random draw다. e와 독립이다.
- **core F_i(h)**: `adapter(cat[h, e])`를 4개의 sandwich block에 통과시킨다.
  - adapter는 `Linear(2H→H, bias 없음)`이다. 따라서 e를 고정하면 입력 보정 d에 대한 adapter 섭동은 **정확히 W_h d**이다 (`W_h = adapter.weight[:, :H]`).
  - block 식: `x2 = norm_2(x + attn(norm_1 x))`, `out = norm_4(x2 + mlp(norm_3 x2))`.
  - MLP는 `proj(SiLU(f1)·f2)`, attention은 qk_bias + RoPE를 쓴다.
  - 크기: H = 5280, 55 heads (MHA, hd 96), D = 32.
- **W_h 스펙트럼**:
  - singular value 최대 0.686, 중앙값 0.195.
  - 고유값 spectral radius 0.236.
  - W_e는 최대 singular value 2.42 (rank-1에 가까운 큰 방향 하나).
- **readout**: `lm_head(ln_f(coda(ln_f(h))))`.
  coda는 recurrence 입력이 아니다. coda는 최종 h 이후 한 번만 실행되고, post KV를 별도로 쓴다.

## 1. 정의 — 실제 관측 가능 / 추가 backbone 실행 필요 / offline oracle 구분

Pair는 lane j (depth i = a + j), round k 기준이다.

- d = x_{k+1} − x_k: 실제로 적용된 보정. **관측 가능**.
- T = F_i(x_{k+1}) − F_i(x_k): **offline label**. 다음 round의 F가 있어야 하므로 보정 시점에는 알 수 없다.
- u = F_i(x_k) − x_k, r = F_i(x_k) − x_{k}^{(j+1)}: 관측 가능.

| group | 내용 | 실행 시 가용성 |
|---|---|---|
| G0 | d, u, r, x, 이전 round의 x / y 변화 (v3 basis) | 관측 가능 |
| G1 | e, scaled embedding, prelude block 1/2 update | 관측 가능 (토큰당 고정) |
| G2 | W_h d, W_h x, W_e e, adapter 출력 | 관측 가능. W_h d는 dense matvec 1회 (H×H, BF16 55.8 MB 읽기) |
| G3 | 실행된 F_i(x_k)의 block별 attention / MLP / update 출력 | 관측 가능 (hook). 쌍 차분 F(x+d)−F(x)는 oracle |
| G4 | 이전 lane d, 이전 토큰 final state / same-depth state / e | causal 관측 가능 (native prefix 기준) |
| G5 | 이전 토큰 coda 출력, lm_head·ln_f top-8 right singular | 관측 가능 / offline weight sketch |
| R | 고정 Gaussian 8개 | rank-matched random 대조 |
| B2 FD / JVP, frozen-nonlinearity, G5 Fisher | 중심 차분, 남은 depth + coda + head 통과 | **추가 backbone 실행 필요 (oracle 진단)** |

"Oracle energy"는 쌍마다 최적 계수로 T를 span에 사영한 에너지 비율이다. 이것은 **배포 가능한 예측기가 아니다**.
"Deployable"은 depth ±2 pool과 m bin별로 고정 계수를 적합하고, 2-fold problem-group heldout으로 측정한 상대 벡터 오차이다 (Jacobi = 1).

## 2. B1 결과 — 새로운 정보는 adapter 방향 W_h d 하나뿐

Oracle explained energy (평균). 열은 late small-m (i ≥ 16, 1e-3 ≤ m < 0.1), m ≥ 1, 전체 순서다.

| span | late small-m | m ≥ 1 | all |
|---|---|---|---|
| G0 (v3 basis) | 0.247 (0.259) | 0.229 | 0.188 |
| G0+G1 prelude | 0.248 | 0.230 | 0.189 |
| **G0+G2 adapter** | **0.502 (0.510)** | 0.442 | 0.455 |
| G0+G3 block branches | 0.262 (0.272) | 0.255 | 0.206 |
| G0+G4 history / secant | 0.270 (0.279) | 0.312 | 0.226 |
| G0+G5 coda prev | 0.248 | 0.242 | 0.191 |
| G0+G5 LM sketch | 0.249 | 0.231 | 0.190 |
| G0+random (8) | 0.248 | 0.230 | 0.190 |
| 모든 group | 0.527 (0.533) | 0.528 | 0.494 |

단일 벡터 energy (late small-m) 순위: **W_h d 0.420** ≫ d 0.138 ≈ r 0.134 > y 변화 0.120 > u 0.106 ≈ 이전 lane d 0.103.
G1 (e, embedding, prelude update)은 단독 0.001로 random 수준이다.

정리:

- **adapter 선형 작용 W_h d**가 late 결손 에너지의 약 1/3을 새로 설명한다 (+25.5 pp, 계획 기준 ≥10 pp 충족).
  W_h d와 T의 cos 중앙값은 0.66, d와 T의 cos는 0.33이다.
  즉 T 방향 회전의 상당 부분은 adapter의 고정 선형 사상에서 이미 일어난다.
- **prelude e는 보정 방향 정보가 없다.**
  e를 고정하면 W_e e는 d와 함께 소거되므로 (`T`에서 상쇄), 이 결과는 구조상 예상된 것이다.
- block 내부 branch (G3), 이전 round secant / 이전 토큰 history (G4), coda (G5)는 G0 대비 +0.00–0.02로 random 대조 (+0.001)와 비슷한 수준이다.
  G4는 m ≥ 1 (첫 round)에서만 +0.08이다.
- 모든 group을 합쳐도 late 0.53에 그친다. T의 절반은 관측 가능한 어떤 방향의 span에도 없다.

Deployable heldout 상대 오차 (Jacobi = 1):

| family | late small-m | all |
|---|---|---|
| scalar d | 0.959 | 0.985 |
| v3 lin_urxp (d, Pu, Pr, Px, Ppx) | 0.948 (0.943) | 0.967 |
| W_h d | 0.764 (0.761) | 0.810 |
| d, W_h d | 0.764 | 0.800 |
| v3 + W_h d | **0.761 (0.756)** | 0.791 |
| v3 + W_h d + prelude / adapter / block / history / coda 사영 | 0.760–0.761 | 0.776–0.791 |
| v3 + random 1 (대조) | 0.948 | 0.967 |

- 벡터 수준에서는 계획의 "≥20% heldout 오차 감소"를 경계선에서 충족한다 (0.948 → 0.761, −19.7% / dev −19.8%).
- G6 shared low-rank:
  - T-basis는 r256에서도 energy 0.30에 그친다.
  - reduced-rank (d + W_h d) 회귀의 heldout 오차는 r256에서 0.88–0.91이다.
  - 따라서 depth 간에 공유되는 저차 보정 부분공간은 약하다.

## 3. B2 — 국소 메커니즘 (추가 실행이 필요한 oracle 진단)

중앙값 상대 오차이며 열은 late (i ≥ 16, m < 0.1) / early·large-m 순서다.

| 선형 예측 | late | early / large m |
|---|---|---|
| 중심 FD 선형화 (exact JVP 근사) | **0.035** | 1.19 |
| 모든 nonlinearity 고정 (norm scale, softmax, SiLU gate @ x_k) | 0.549 | 0.894 |
| + RMSNorm 미분만 허용 | 0.544 | 0.642 |
| + attention softmax 미분만 허용 | 0.405 | 0.790 |
| + SiLU gate 미분만 허용 | 0.413 | 1.078 |

- **late 영역은 거의 완전한 선형 영역이다** (FD 오차 3.5%).
  그러나 그 선형 사상을 싸게 근사하는 방법은 없다.
  - norm, softmax, gate를 고정한 frozen map은 오차의 55%를 잃는다.
  - softmax 또는 gate 미분 하나만 되살려도 40%가 남는다.
  - norm 미분의 기여는 무시할 수 있다 (0.549 → 0.544).
  - 정확한 JVP는 F 1회와 비슷한 비용이 들기 때문에 계획의 cheap-JVP 가설은 기각된다.
- branch 분해 (‖·‖/‖T‖, late):
  - MLP branch: block0 0.44, block1 0.29, block2 0.24, block3 0.38.
  - attention branch: 0.08–0.17.
  - 두 branch의 cos는 ≈ 0으로 직교한다. 상쇄가 아니라 MLP 지배 구조다.
  - final-norm radial 성분 비중은 −0.01로, Ouro와 달리 구면 곡률 항이 거의 없다.
- G5 downstream 민감도 (remaining depths + coda + head, Fisher):
  - (d, u, W_h d)로 설명되지 않는 T 잔차의 출력 민감도 / T 전체 민감도 중앙값은 1.18 (dev 1.14)이다.
  - **설명 못 한 성분이 coda에서 억제되지 않는다.**
    hidden L2 기준 결손이 그대로 출력 위험이므로 "coda가 걸러준다"는 가설은 기각된다.

## 4. 국소 (vector) 대 rollout — 왜 W_h d operator가 실패하는가 (A2)

`analysis/corrop_v4_fit_whd.py`는 WhdOp `A_i(d) = c₀ d + c₁ W_h d`를 적합한다 (m bin 0.1, depth pool ±2).
평균 계수: m < 0.1에서 [0.006, 1.50], m ≥ 0.1에서 [−0.13, 1.93].
v3 AFormV3 의미론 그대로 A2 screen (exact prefix, dev 7 problems × 3 positions, 10 schedule × 8 method)을 수행했고, **모든 schedule에서 Jacobi보다 나빴다**:

| schedule | jac | WhdOp | whd·0.75 | damped λ = 0.5 | v3 rw_lin_urxp |
|---|---|---|---|---|---|
| w8K3 | 4.98e-4 | 1.22e-1 | 9.7e-3 | 1.14e-3 | 3.79e-4 |
| w8K2 | 3.68e-3 | 9.98e-2 | 2.4e-2 | 4.67e-3 | 4.69e-3 |
| w32K8 | 3.18e-3 | 6.86e-2 | 1.4e-2 | 3.89e-3 | 3.74e-3 |
| E1 | 3.10e-3 | 7.16e-2 | 1.5e-2 | 4.30e-3 | 3.54e-3 |
| P24 | 7.85e-3 | 1.16e-2 | 8.3e-3 | 6.88e-3 | 6.76e-3 |

(whd + Pu, q2 truncation, W_h d 단독 변형은 더 나쁘다. 전체 표는 `results/corrop_v4/A/a2_screen_dev.json`.)

On-policy 진단 (anchor 16, W 8, K 4, 실제 F):

- WhdOp를 실제 Jacobi 궤적 위에서 적용하면 T 예측 상대오차가 **0.84–0.97**이다 (probe 분포에서는 0.75).
- 보정 크기가 줄지 않는다: 4 round 후 m은 0.09로, Jacobi의 0.04보다 크다.
- 4 round 후 lane 오차도 0.083으로 Jacobi의 0.074보다 크다.
- probe 분포 (Jacobi 궤적)에서는 ‖A d‖/‖d‖ = 0.48 < ‖T‖/‖d‖ = 0.75로 과대가 아니다.
  그러나 operator가 궤적을 바꾸면 d가 W_h의 상위 방향으로 쏠린다 (c₁·σ_max ≈ 1.3).
  그 결과 예측력이 사라지고 lane 사이 전파에서 오차가 누적된다.
- v2 (Huginn cos .93 operator)와 v3에서 본 "벡터 정확도 ≠ rollout" 현상이 adapter 방향에서도 재현되었다.

### 4.1 v2 "cos .93" 수치 감사 (v4에서 재확인)

v3 문서(`findings/corrop_v3_mechanism.md` 52행, `RESULTS_CORROP_V3.md` 14행)는 v2 Huginn cos .93을 "잔차 기준"으로 서술했다. 원 산출물을 다시 읽은 결과 이 서술은 **틀렸다**:

- cos .93은 `results/corrop/C2/fit_huginn_c.json`의 값이다 (binned4_geom 0.922, geom 0.903).
  - pair 정의: **c pair** — c = h − x (fixed point까지 남은 실제 보정, offline label), T = F(h) − F(x).
  - 통계: depth와 round 전체 (round 0 포함)를 pool한 cos(A·c, T)의 중앙값.
- 실제 배치 가능한 d-pair secant (`fit_huginn_d.json`)에서는 cos .242, energy_rel_d .960이다.
- 따라서 v2의 높은 cos는 oracle 보정 방향 위에서의 적합도다. 이것은 v4 B1의 "관측 가능 d 위에서는 정보가 거의 없다"는 결과와 모순되지 않는다.
- v3 문서 원문은 보존하고, 정정은 v4 문서에만 기록한다.

## 5. 결론 (RQ-B)

1. **인과적이고 싼 새 신호는 W_h d (adapter) 하나**다. matvec 1회가 들고, late oracle energy를 +25 pp 올린다.
   prelude e, block branch, 이전 round secant, 이전 토큰 history, coda는 random 대조와 구별되지 않는다.
2. Huginn late는 국소 선형이지만, 그 선형 사상의 절반은 softmax / SiLU-gate 미분에 있다.
   이것을 싸게 근사할 수 없고, 남은 성분은 coda / head에서 줄어들지 않는다.
3. 벡터 오차 20% 감소는 rollout으로 이어지지 않는다 (on-policy 오차 0.84–0.97, 전파 누적).
   **Huginn operator는 Jacobi로 fallback**한다 (`findings/corrop_v4_operator.md`).
   Huginn의 실제 이득은 operator가 아니라 **cache 정책 + suffix / tail 구조**에서 나온다 (`findings/corrop_v4_cache.md`).
4. 구조 일반성 비교 (Dory의 e / adapter 유사물, Ouro layer feature, untied-layer 모델)는 **실행하지 않았다** (RUN_STATUS 미실시 목록 참조).
