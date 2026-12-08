# CORROP-v3 V1 — geometric correction operator의 원리 (mechanism)

데이터: old fit split 40문제 × 4위치 (모델별), teacher-forced, FP32, exact prefix KV. 실제로 적용된 보정 쌍
`(x, d, T = F(x+d) − F(x))`을 jac / v2 `binned4_geom` 궤적에서 수집 (`scripts/corrop_v3_window.py --mech/--pairs`).
원자료 집계: `results/corrop_v3/V1/mech_old_fit.json`, `hook_old_fit.json`, operator fit 보고 `results/corrop_v3/V2/fit_*.json`.
아래 수치는 jac 궤적의 중앙값 (m = ‖d‖/‖x‖ 구간별), scale probe는 s = 1 (d 그대로), s = 0.1 (축소) 기준.

## 1. 출력 정규화가 만드는 정확한 기하 (해석적)

- Ouro의 core는 최종 RMSNorm(`model.norm`), Huginn의 core block은 `norm_4`로 끝난다 → F(x)는 g-가중 구면
  `mean((y/g)²) = const` 위에 있다 (측정 sphere_dev ≈ 1e-7). Dory 출력은 정규화되지 않음.
- 따라서 y = F(x), y + T = F(x+d) 둘 다 같은 구면 위이고 **정확히** `⟨y, T⟩_g = −‖T‖_g² / 2`
  (`tests/test_corrop_v3_unit.py`의 sphere identity). 반지름 방향 성분은 T에 대해 **짝수·2차**.
- v2 geom의 step 항 `γ‖d‖ q_u` (γ ≈ −0.5)는 ‖d‖에 대해 **1차**인 짝수 항이다. 구면 곡률이 원인이라면 작은 d에서는
  O(‖d‖²)로 사라져야 하므로, ‖d‖에 비례하는 항은 작은 보정에서 과보정한다 — 이것이 v3의 출발 가설이었다.

## 2. 측정: 보정은 크기에 따라 두 regime으로 나뉜다

| 모델 · depth | m 구간 | n | lin_err | even/odd (s=1 → s=0.1) | γ_u (radial / tangential) | radial share |
|---|---|---|---|---|---|---|
| Ouro14t d2–3 | > 1 | 335 | 22–25 | 1.06 → 1.08 | −0.47…−0.50 (−0.16…−0.21 / −0.23…−0.32) | 0.29–0.34 |
| Ouro14t d2–3 | 0.1–1 | 436 | 0.76 | 0.76–0.80 → **0.08** | −0.03…−0.11 (≈0 / −0.02…−0.10) | 0.08 |
| Ouro26t d2–3 | > 1 | 321 | 11–32 | 1.08–1.11 → 0.99–1.11 | −0.32…−0.47 (−0.11…−0.15) | 0.30–0.32 |
| Ouro26t d2–3 | 0.1–1 | 426 | 0.67–0.82 | 0.72–0.93 → **0.08–0.11** | −0.08…−0.17 | 0.06–0.07 |
| Huginn 16–31 | 1e-3–0.1 | 1926 | **0.004–0.033** | 0.004–0.033 → 0.002 | ≈ 0 | 0.002–0.02 |
| Huginn 8–31 | > 1 | 358 | 1.18 | 0.87 → 0.16 | ≈ 0 (jac) | 0.48 |
| Dory d2–3 | 1e-3–0.1 | 456 | 0.007–0.07 | ≤ 0.07 | ≈ 0 | 0.35–0.45 (T/d ≈ 0.1) |

- **Ouro, m > 1 (첫 라운드)**: 보정 응답이 sign-reversal에 대해 거의 완전히 짝수 (even/odd ≈ 1)이고 선형화 오차가 10–100.
  γ_u ≈ −0.5 중 30–40%가 구면 곡률(radial), 나머지는 접평면 성분 — v2 geom 계수 −0.53의 기원은 **곡률 + 큰-d 비선형 응답**의 합.
- **Ouro, m 0.1–1 (후속 라운드)**: d를 0.1배로 줄이면 even/odd가 0.08로 떨어진다 → 작은 극한에서 **선형·홀수**.
  γ_u도 −0.03…−0.17로 작다. 즉 v2의 ‖d‖-1차 짝수 항은 이 regime에서 과보정 (가설 확인).
- **Huginn late (16–31)**: 거의 완전한 선형 regime (lin_err 0.004–0.03). 그러나 **‖T‖/‖d‖ ≈ 0.75, cos(T, d) ≈ 0.26–0.27** (m 1e-2–0.1 구간; band 전체 0.12–0.23):
  backbone Jacobian은 d를 크기 0.75로 보내지만 방향은 대부분 d 밖으로 돌린다.
- **Dory**: ‖T‖/‖d‖ ≈ 0.01–0.1 — 깊이 간 전파 자체가 거의 없다 (Jacobi가 이미 거의 정확).

## 3. 관측 가능한 방향으로 설명 가능한 상한 (oracle projection, 쌍별 최적 계수)

T 에너지 중 span으로 설명되는 비율 (jac 궤적, 평균):

| 모델 | d | d+u | d+u+radial | d+u+r+x+p (전체 관측 기저) |
|---|---|---|---|---|
| Ouro14t d2–3 | 0.18–0.19 | 0.35–0.41 | 0.35–0.41 | 0.37–0.42 |
| Ouro26t d2–3 | 0.17–0.21 | 0.41–0.44 | 0.41–0.44 | 0.43–0.46 |
| Huginn 16–31 | 0.11–0.13 | 0.12–0.14 | 0.15 | **0.21–0.23** |
| Dory d2–3 | 0.24–0.40 | 0.30–0.44 | 0.39–0.52 | 0.41–0.55 |

공유 계수(depth별 하나) 적합의 검증 에너지 (Jacobi = 1, 낮을수록 좋음; `fit_*_b.json`):
Ouro14t (DAgger 포함) b4_lin_urxp 0.455, lin_u 0.493, v2 b4g 0.513 · Ouro26t 0.562 / 0.601 / 0.602 · **Huginn 0.808 / 0.900 / 0.867**.

**Huginn 실패의 1차 원인**: late depth의 보정이 선형인데도 관측 기저(d, step u, residual r, state x, 이전 step p)로
설명되는 T가 최대 23%뿐이다. v2가 보고한 벡터 cos .93은 r(=T−A 이전 잔차) 기준이라 이 한계를 가리지 않았다.

## 4. 왜 벡터 정확도가 rollout으로 이어지지 않는가 (Huginn)

1. **크기 혼합 적합의 과보정**: 공유 계수를 에너지 가중으로 적합하면 큰 보정(m > 1, 초기 라운드)이 목적함수를 지배한다.
   쌍별 상대 오차 평균(`val_rel`, 모든 쌍 동일 가중)으로 보면 pooled 선형 op는 **전 모델에서 Jacobi보다 나쁘다**
   (Huginn lin_urxp 1.012, scalar 1.044; Ouro14t lin_u 1.21; Ouro26t 1.18). 작은-m 사분위에서는 scalar조차 1.12 (Huginn).
   수렴을 결정하는 후반 라운드가 바로 이 작은-m 구간이다.
2. **전파 누적**: Huginn window는 32 lane이고 A-form은 오차를 lane을 따라 전파한다. operator가 lane당 작은 오차를 더하면
   32단 곱으로 누적된다 — 전파를 2 lane으로 자르면 (`~q2`) v2 geom의 a0w32 K8 KL이 0.090 → 0.0060 (V2 참조).
3. **구면 retraction은 큰-d에서 해롭다**: m > 1이면 F(x+d)와 F(x)는 구면 위 먼 두 점이고, y + A d를 반지름 방향으로
   되돌리면 접평면 성분까지 축소된다. Huginn 최대-m 사분위 에너지 lin_urxp 0.784 → ret 0.964.

## 5. backbone 내부 (hook probe, `hook_old_fit.json`)

- Ouro: 입력 쪽 layernorm 출력은 d와 같은 방향 (cos 0.65–0.84)이지만 attention/MLP residual 출력은 d와 반대
  (cos −0.2…−0.4) — 층 내부가 들어온 섭동을 부분 상쇄하는 음의 feedback. 최종 norm 출력이 T와 cos 1.0.
  상쇄 결과로 α(d 계수)가 0.04–0.14로 작다.
- Huginn: T와의 정렬이 core block을 지날 때마다 norm_k 출력에서 증가 (core.0.norm_4 0.55 → core.2.norm_2 0.74);
  MLP 출력이 T와 cos ≈ 0.3. 섭동 크기는 late band에서 0.3–1.2% (상대) — 선형 regime과 일치.
- Dory: 층 출력 상대 변화 0.2–0.4% (d2+), q/k-norm만 O(1) (정규화 축의 재스케일).

## 6. 함의 (operator 설계)

- **Corrector**: 짝수 step 항은 큰-d 첫 라운드에만 유효; 이후 라운드는 **선형·홀수 operator**가 맞다.
  → 크기 구간별 선형 전문가(`b4_lin_*`)가 에너지·쌍별 오차를 동시에 낮추는 유일한 계열이었다 (V2).
- **Huginn**: 관측 기저 상한(23%) 때문에 저차원 operator로 얻을 수 있는 이득이 작고, 그 작은 이득도 32-lane 전파
  누적과 과보정에 상쇄된다. Huginn의 이득은 operator가 아니라 schedule (어느 깊이를 언제 계산하는가)에서 나와야 한다 (V3).
- **Dory**: 전파가 거의 없어 operator가 할 일이 없음 (v2 결론과 동일).
