# C1-B / C1-C / C1-D — 예측 가능성, 섭동 전파, 출력 민감도 판정

데이터: discovery 200문항/모델(데이터셋·층 균형), 문항당 8개 decode 위치, fp32 teacher-forcing(정확한 full-depth prefix KV).
행 수: Huginn 872k, Ouro-1.4B 458k, Ouro-2.6B 457k, Dory 457k. 모든 CI는 문항 단위 cluster bootstrap.
in-batch zero 대조군 p99 상대오차 ≤ 6e-6 (측정 잡음 바닥). 수치: `results/category1/probe_*_probe_disc.json`,
`crosstoken_*_probe_disc.json`, `jacobian_*_jac_disc.json`. Dory는 massive 좌표(1239, 1939)를 섭동 방향·노름에서 제외.

용어: anchor a = 정확한 h_a에서 출발, horizon k = h_{a+k} 추정. rel_err = ‖ĥ−h‖/‖h‖.
R_out = ‖F(h+e)−F(h)‖/‖e‖ (state/Jacobi 형태 오차 전파), R_drift = ‖(F(h+e)−(h+e))−(F(h)−h)‖/‖e‖ (update/drift 형태).

## C1-B 예측 가능성 (E1-6/7/8/12)

| | constant 대비 linear (log gain 중앙값, a≈D/2, k=1) | 최선 비-constant | constant rel_err (k=1) |
|---|---|---|---|
| Ouro-1.4B | +0.55 (오차 1.7배) | geom +0.13, p(better)=0.21 | 0.47 @1, 0.28 @2 |
| Ouro-2.6B | +0.58 | geom +0.03, p=0.45 | 0.48 @1, 0.23 @2 |
| Dory | +1.46 | geom −0.012, p=0.74 (유일하게 constant보다 나음, 차이 1%) | 0.020 @1, 0.005 @2 |
| Huginn | +0.38 @8, +0.15 @24 | geom +0.06 @24, p=0.40 | 0.96 @1 → 0.26 @8 → 0.06 @16 → 0.017 @24 |

1. **어떤 모델·anchor·horizon에서도 extrapolator가 constant를 중앙값 기준으로 이기지 못한다** (Dory geom −1% 예외).
   C1-A에서 Ouro 후반 update가 정렬(lag-1 cos +0.46)되어 있음에도 linear는 오차 1.7–1.8배: linear 예측 update의
   방향 cos는 0.46으로 절반만 맞고, update 크기가 loop마다 ~0.5배로 줄어 linear는 항상 overshoot. 크기를 줄이는 geom이
   constant에 근접(p=0.45)하는 것이 그 증거. → **방향보다 크기(감쇠율) 추정이 predictor의 핵심 변수**.
2. **horizon이 길어질수록 격차가 커진다**: Huginn a8에서 k=1→4로 linear log gain +0.38→+1.18, mean4 +0.30→+0.89.
3. **E1-8 cross-token 재사용은 depth ≥1에서 무의미**: 이전 토큰·같은 token id·타 문항 어느 출처의 Δ_i도 0(constant)보다
   못하다(rel 중앙값 1.00–1.46). oracle 스칼라 보정을 줘도 0.78 이상. 예외는 **첫 recurrent step**:
   같은 token id의 Δ_0가 71–80% 위치에서 0보다 나음(Huginn은 depth 2까지 74–84%). Ouro-2.6B는 이전 토큰 경로 이식
   (a1→a3)이 0.90으로 유일하게 1 미만.
4. **E1-12 누적 vs Jacobi**: window 안에서 예측 update를 누적(drift 합산)하면 오차가 거의 완전히 coherent하게 쌓인다
   (coherence ≥0.90, ‖Ση‖/무작위부호 대조 = Huginn W8 2.6–2.9). 누적형이 Jacobi형(추정 상태에서 F를 재평가)보다 나은
   비율 ≤4% (모든 모델·W). identity check ≤ 1e-5.

## C1-C 섭동 전파 (E1-9/10/11/13)

| | 무작위 방향 R_out (a 중간) | update 방향 | 예측오차 방향(prederr) | 국소 σ_max(J) | 무작위 섭동 최종 회복률 |
|---|---|---|---|---|---|
| Ouro-1.4B | 0.81–0.85 | **0.37–0.48** | 0.39–0.57 | 12–14 | 75–86% |
| Ouro-2.6B | **1.37–1.48 (증폭)** | **0.30–0.42** | 0.37–0.41 | — | a3 1%, a2 44% |
| Dory | 0.06 | 0.09–0.10 | 0.06–0.09 | 1.6 (p90 6.7–9.3) | 99–100% |
| Huginn | 0.59–0.65 (전 깊이 동일) | 0.68–0.78 | 0.73–0.76 | 4.8–6.1 | 100% |

1. **오차의 방향이 크기만큼 중요하다.** 같은 노름의 무작위 오차(iso_match)와 실제 predictor 오차를 비교하면
   - Ouro: 실제 오차가 훨씬 잘 수축(2.6B a3: pred_const R_out 0.31 vs iso 1.69; 최종 top-1 일치 0.99 vs 0.88).
     native update 방향은 F가 강하게 감쇠시키는 방향이고, constant 오차(=−Δ)가 바로 그 방향이다.
   - Huginn: 반대. update/예측오차 방향이 가장 느리게 감쇠하는 모드(0.75 vs 무작위 0.65). 고정점 반복에서 update가
     dominant slow mode에 정렬되는 전형적 모양 — 그래도 R_out <1이라 회복된다.
   - **Ouro-2.6B는 무작위 방향을 증폭**(R_out 1.4–1.5, a3에서 회복 1%)하지만 예측오차·update 방향은 0.3–0.4로 수축 →
     "Ouro는 안정적"이라는 판단은 오차가 궤적 부분공간 안에 있을 때만 성립한다. 양자화·저정밀 근사처럼 궤적과 무관한
     오차는 2.6B에서 위험하다.
2. **선형 영역이 넓다**: R_out은 상대 크기 0.001–0.1에서 상수, 0.3부터 변하기 시작. Huginn·Dory는 1.0까지 거의 선형.
3. **state(Jacobi) 형태가 drift 형태보다 안정적**: p(R_drift < R_out) ≈ 0 (Ouro/Huginn/Dory 대부분 조건). 예외는
   "큰" 오차(rel_in≈1: Ouro anchor 1을 통째로 건너뛰는 경우, k=2)로 p=0.61–0.74. 수축률 R_out<1인 모델에서
   drift 오차 ≈ −e (보정 없음) 이므로 당연한 결과.
4. **E1-13 국소 Jacobian이 probe와 일치**: Ouro-1.4B 무작위 gain 0.78–0.87, update 0.34–0.46; Huginn 0.60–0.66 vs
   0.68–0.78; Dory 0.06 vs 0.09–0.10. 그러나 σ_max(J)가 Ouro 12–14, Huginn 5–6, Dory 1.6(p90 최대 9) → **최악 방향은 강하게 증폭**. 수축은 "전형적" 방향의 성질이지
   전역 contraction이 아니다(local estimate; FD 일관성 ~1e-3, power iteration 수렴).
5. Dory는 모든 방향 R_out ≈ 0.05–0.10, 두 step 후 오차 ~0 → 깊이 무감도(E0-1)의 동역학적 설명.

## C1-D 출력 민감도 (E1-14/15/16)

1. **한 loop를 건너뛰어도(나머지는 정확) 최종 top-1은 대부분 유지**: pred_const_k1 최종 일치 — Ouro-1.4B 0.985(a2)/
   0.981(a3), Ouro-2.6B 0.989/0.992, Huginn ≥0.999(모든 a≥1), Dory ≥0.999. 단 Ouro a1(첫 step 생략)은 0.64–0.72.
   → Ouro에서 토큰당 1–2% 불일치는 수천 토큰 생성에서 누적되며 E0-1의 큰 d2 손실과 정합.
2. **hidden 오차는 출력 오차의 약한 대리지표**: Spearman(최종 hidden 오차, 최종 KL) Ouro 0.40–0.75, Dory 0.05–0.45,
   Huginn 0.02–0.58 (초반 anchor일수록 약함). 최종 hidden 오차 상위 10% 섭동 중 top-1이 유지되는 비율:
   Huginn·Dory ≈100%, Ouro-1.4B 68%(a2), Ouro-2.6B 37%(a2).
3. **즉시 readout은 비대칭 신호**: Huginn은 "즉시 불일치→최종 일치"가 6,662건(a4)인데 반대는 ≈0 → 보수적 신호.
   Ouro는 "즉시 일치→최종 불일치"가 1.8%(1.4B a2)–3.2%(2.6B a2) → **readout 기반 accept 검사는 Ouro에서 2–3% false-safe**.
4. **E1-16 margin 효과는 Ouro에만 있다**: 상대 크기 0.3 섭동에서 최종 일치 low/mid/high margin = 2.6B 0.77/0.92/0.93,
   1.4B 0.92/1.00/1.00. Huginn·Dory는 margin 무관하게 ≥0.996.

## 반례·주의

- **Ouro-2.6B 무작위 방향 증폭**은 1.4B(0.81–0.85)와 질적으로 다름 — 같은 계열·같은 D라도 안정성은 이전되지 않는다.
- Dory E1-14 "작은 hidden·큰 KL" 2,076건(a0)은 hidden 오차가 0으로 수렴해 KL 분위수 자체가 잡음 수준이라 생기는 인공물.
- Huginn 섭동은 a≤24에서 최종적으로 ~0으로 사라지지만, 이것은 "그 이후 recurrence가 정확할 때"에 한함.
  E0-1 d8 절벽은 섭동이 아니라 **step 수 부족**(s0로부터 수렴 미완)으로 생기므로 이 결과와 모순되지 않는다.
- 위치·문항 수는 탐색 수준(200문항 × 8 위치). held-out 재현은 Category 2 설계 후 검증 대상으로 남김.

## 설계 함의

- **Predictor**: 기본값은 constant(=직전 상태 재사용). 개선 여지는 방향이 아니라 감쇠 크기(geom류) — Ouro-2.6B·Dory·Huginn
  후반에서만 constant와 동률 수준. linear/second/mean 계열은 폐기. cross-token 재사용은 첫 step(같은 token id)에 한정.
- **Corrector**: drift 누적이 아니라 추정 상태에서 F를 재평가하는 Jacobi/state 형태. Ouro는 accept 판정에 readout만
  쓰면 2–3% false-safe → hidden 변화량 + margin 병행. Ouro-2.6B는 궤적 밖 오차를 증폭하므로 근사 연산(저정밀 등)과 결합 시 주의.
- **Window/Stride**: Huginn은 단일 오차가 ~0.65^n으로 소멸하고 a≥4에서 최종 일치 ≈1 → 넓은 window·긴 stride 여지가 가장 큼.
  단 window 내 누적 오차는 coherent(√W가 아니라 ~W로 증가)하므로 W는 감쇠율로 제한. Ouro는 D=4이고 첫 step 생략이
  치명적(0.64–0.72) → step 1은 항상 정확히, step 2–3만 접는 형태. Dory는 W를 D 전체로 잡아도 hidden 오차가 2 step 내 소멸.
