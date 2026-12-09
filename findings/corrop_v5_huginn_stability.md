# corrop-v5 H1/H2 — Huginn: 실제 on-policy 재적합과 안정화

## 0. 설정과 표기

- 모델: Huginn-0125 (D=32 recurrent core, frozen adapter W_h; σ_max(W_h)=0.686). 고정 predictor / prefix 정책 / W·K·S를 쓰고, KV는 v4 결정대로 `last` (prompt full, decode는 last loop bank 공유).
- v4 / v5 operator: `WhdOp` A(d) = c0·d + c1·W_h·d. 계수는 m = ‖d‖/‖x‖ 의 bin (cut 0.1) × depth (pool ±2) 별로 둔다. normalization `T`는 target T(x,d)=F(x+d)−F(x)의 상대오차다.
- v5 변형 표기 `v4:w5{it}_{src}_T[_c{cap}][_g][~l{λ}][~q{q}][~d16-]`:
  - `src`: `off` = Jacobi 궤적 pair만, `on` = 실제 Whd 적용 궤적 pair만, `mix{p}` = on 비율 p.
  - `_c{cap}`: spectral cap. power iteration 근사 ‖c0 I + c1 W_h‖₂ ≤ cap을 넘는 cell을 0 방향으로 축소한다. rigorous 상한 |c0|+|c1|σ_max도 함께 보고한다 (cap 0.75 → 0.86–0.91).
  - `_g`: 작은 m bin에서만 operator 적용, 나머지는 Jacobi (A=0).
  - `~l{λ}`: 전파 damping d = r + λ·A(d). 직접 residual은 damping하지 않는다.
  - `~q{q}`: 제한 전파 (rolling truncation q lane).
  - `~d16-`: depth ≥16 lane에만 적용.
- 비교군 (같은 W/K/S, 같은 init / prefix, 같은 KV):
  - `jac`, `pic` (누적 Picard), `aa2`/`aa4`/`taa2` (Anderson), `bro_msec_0_m4` (Broyden, multi-secant memory 4)
  - v2 `prof=anchor_scalar_depth`, v3 `rw_lin_urxp`, v3 `s0.5` (scalar)
  - v4 `whd` (v4 dev fit), `whd~l0.5`
- Window 표기:
  - `w{W}K{K}`: W lane window, K round. 모든 window를 inherited anchor에서 시작한다.
  - `x{a}w8k4`: exact anchor a에서 시작한 w8K4.
  - `E1 = 16:1/8:2/4:2/4:3`, `P24 = 24:1/4:2/1:1/1:1/1:1/1:1`: 고정 control. policy search가 아니다.
- 지표: exact-prefix 1-token step. 최종 KL(native‖approx)을 쓰고, method별로 jac 대비 문제-그룹 paired ratio의 bootstrap 95% CI를 낸다. 표에서 `*` = CI 상한 < 1 (유의한 개선), `!` = CI 하한 > 1 (유의한 악화).

## 1. H1 — 실제 on-policy 진단 (fit split 문제 0–31 × 4 position; `results/corrop_v5/H1/`)

### 1.1 수집 (collect1)

- 각 method의 실제 적용 correction d와 T(x,d)=F(x+d)−F(x)를 offline 추가 F로 labeling했다. KV는 오염시키지 않는다.
- 4 method × 8 window × 32 × 4 → method당 37.6k on-policy pair.
- 실현 operator 오차 ‖T−A‖/‖T‖ (1 = Jacobi와 같음; `fit_whd_it1.json` `realized_op_err_by_method`):

| method | 자기 궤적에서 실현 오차 | m 중앙값 |
|---|---|---|
| jac | 1.000 | 0.41 |
| v3 rw_lin_urxp | 0.986 | 0.35 |
| v4 whd | 0.843 | 0.82 |
| v4 whd~l0.5 | 0.890 | 0.50 |

- vector 수준에서는 Whd가 Jacobi보다 16% 낫다. 그런데 closed loop KL (`collect1_closed_loop_fit.json`, jac 대비 ratio)은 반대다:

| method | w4K2 | w8K4 | w16K4 | w32K4 | x16w8k4 | geo |
|---|---|---|---|---|---|---|
| v4 whd | 199! | 162! | 7.1! | 1.54! | 0.74 | 8.6 |
| v4 whd~l0.5 | 1.66! | 1.72! | 1.45! | 1.06 | 0.82* | 1.40 |
| v3 rw | 0.93 | 0.86 | 1.17 | 0.94 | 0.88 | 1.21 |

- 진단:
  - Whd 궤적의 m 중앙값은 0.82로, Jacobi의 0.41보다 두 배 크다. 공변량 이동 (ii)이 있다.
  - 적합 c1 ≈ 1.9–2.2, 근사 spectral norm 최대 2.0이다. 즉 operator 자체가 증폭기다 (iii). within-round 재귀에서 lane마다 오차가 증폭된다.
  - exact anchor (`x16w8k4`)에서는 개선이 있지만 (0.74–0.82), inherited anchor window에서는 폭주한다.

### 1.2 on-policy 재적합 (it1: 185k pair, on 139k / off 46k; heldout은 문제 그룹 분할)

| src | heldout 오차 (on-policy pair) | heldout (off) | c1 (m bin 0/1) |
|---|---|---|---|
| off | 0.840 | 0.811 | 1.87 / 1.94 |
| mix0.5 | 0.820 | 0.819 | 1.87 / 2.00 |
| on | **0.807** | 0.852 | 1.87 / 2.15 |

- cap 적용 후 in-sample 오차 (on-policy pair): cap 1.0 → 0.836, 0.75 → 0.864, 0.5 → 0.902. cap이 작을수록 vector 정확도를 잃는다.

### 1.3 DAgger 2차 (it2: collect2 = fit 문제 48–79에서 it1 on-policy 변형 궤적 수집, 누적 320k pair; `fit_whd_it2.json`)

- it2 on 0.823 / mix0.5 0.829 / off 0.839 (heldout on-policy). 2차 수집으로 vector 오차가 개선되지 않았다 (it1 on 0.807). 계수도 거의 같다 (c1 1.86/2.12).
- vector 수준의 적합은 포화됐다. 남은 문제는 closed-loop 안정성이다.

## 2. H2 — rollout-aware 안정화 screen (fit 문제 32–47 × 4 position, 44 method; `results/corrop_v5/H2/rs1_screen_fit.json`)

jac 대비 ratio (geo = 5 window 기하평균):

| 변형 | w4K2 | w8K2 | w16K4 | w32K4 | x16w8k4 | geo |
|---|---|---|---|---|---|---|
| on_T (uncapped, λ=1) | 4.32! | 1.77 | 1.87! | 1.30! | 1.97! | 2.06 |
| on_T~q2 | 3.92! | 1.84! | 1.99! | 1.79! | 1.65! | 2.11 |
| on_T_c1.0 | 2.04! | 1.36 | 1.42 | 1.14! | 1.30! | 1.42 |
| on_T_c0.75 | 1.52! | 1.23 | 1.25 | 1.08 | 1.13 | 1.24 |
| on_T_c0.5 | 1.05! | 1.12 | 1.12 | 1.04 | 1.04 | 1.07 |
| on_T_c0.5~l0.25 | 0.98* | 1.02 | 1.01 | 1.00 | 1.00 | 1.00 |
| on_T_c0.75_g | 0.86 | 1.00 | 1.00 | 1.00 | 1.08 | 0.985 |
| on_T~l0.5~d16- | 0.87 | 1.11 | 1.12 | 1.10! | 1.12 | 1.06 |
| off_T_c0.75~l0.25 | 0.91 | 1.01 | 0.99 | 1.00 | 0.99 | **0.978** |
| v4 whd~l0.5 | 3.56! | 1.39! | 1.36 | 1.15 | 1.14 | 1.55 |

- 결론:
  - on-policy 재적합은 v4 whd보다 closed loop에서 훨씬 안정적이다 (w4K2 3.56× → 0.9–1.0×).
  - 그러나 cap / damping / gate 어느 조합도 Jacobi 대비 CI<1을 1개 window 넘게 달성하지 못했다.
  - 제한 전파 `q2`나 damping 없는 전파는 1.1–6× 악화됐다.
  - 개선은 λ=0.25 수준의 강한 damping에서만 남는다. 이는 operator 기여를 75% 깎는다는 뜻이다.

## 3. H2d cal tournament (cal split 32 문제 × 4 position, 12 window, 16 method; `results/corrop_v5/H2/h2d_cal_tournament.json`)

jac 대비 paired KL ratio:

| method | E1 | P24 | w16K4 | w32K4 | w32K8 | w4K2 | w8K1 | w8K2 | w8K4 | x16 | x24 | x8 | geo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jac (절대 KL) | 2.84e-2 | 3.53e-2 | 3.28e-2 | 1.05e-1 | 2.86e-2 | 8.97e-3 | 1.20e-1 | 2.77e-2 | 3.19e-3 | 9.5e-5 | 5.5e-4 | 2.0e-4 | |
| bro_msec_0_m4 | 1.04 | 1.01 | 1.10 | 1.09! | 1.03 | **0.28** | 1.00 | 1.09 | **0.39\*** | 0.90\* | 1.71 | 0.96\* | **0.885** |
| w5it1_off_c0.75~l0.25 | 0.96 | 0.99 | 0.97 | 0.99 | 0.97 | 0.93\* | 1.00 | 0.94 | 0.95\* | 0.98\* | 0.88 | 0.97\* | 0.961 |
| w5it1_on_c0.5~l0.5~q2 | 0.98 | 1.02 | 0.97 | 0.99 | 0.99 | 0.98 | 0.97 | 0.97 | 0.98 | 0.97\* | 0.95\* | 0.98 | 0.979 |
| v4 whd~l0.5 | 1.06 | 1.00 | 1.00 | 1.07 | 1.07 | 0.89 | 1.11 | 0.93 | 1.22 | 0.92 | 0.71 | 0.90 | 0.981 |
| w5it1_on_c0.75_g | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.94 | 1.00 | 1.00 | 0.97 | 0.94 | 0.99 | 1.00 | 0.987 |
| w5it1_on_c0.5~l0.25 | 0.98 | 1.01 | 0.98 | 0.99 | 0.99 | 1.00 | 0.98 | 0.98 | 0.99 | 0.98\* | 0.98\* | 0.99 | 0.988 |
| w5it1_on_c0.75~d16- | 1.01 | 1.07 | 1.00 | 1.00 | 1.05 | 1.01 | 0.91\* | 0.99 | 0.98 | 0.91 | 2.04 | 1.00 | 1.056 |
| v3 rw_lin_urxp | 1.09 | 1.00 | 1.10! | 1.01 | 1.05 | 0.94 | 1.00 | 1.22! | 1.70! | 0.89 | 1.25 | 0.98 | 1.086 |
| aa2 | 1.14 | 1.08! | 1.18 | 1.28! | 1.41! | 1.42! | 1.00 | 1.42! | 2.47! | 0.89 | 1.53 | 1.07! | 1.276 |
| taa2 | 1.15 | 1.08! | 1.20 | 1.30! | 1.41! | 1.42! | 1.00 | 1.42! | 2.89! | 0.88 | 2.42 | 1.08! | 1.349 |
| aa4 | 1.14 | 1.08! | 1.37! | 1.39! | 1.50! | 1.42! | 1.00 | 1.42! | 2.87! | 0.83 | 2.27 | 1.07! | 1.362 |
| v2 prof | 1.09! | 1.03 | 1.81! | 2.65! | 5.96! | 0.88 | 1.25! | 0.92 | 1.48 | 1.04 | 1.02 | 0.88 | 1.372 |
| v4 whd | 2.74! | 1.13 | 3.44! | 1.53! | 2.32! | 27.9! | 1.72! | 3.52! | 38.4! | 0.85 | 1.21 | 0.82 | 2.77 |
| v3 s0.5 | 83! | 3.8! | 220! | 72! | 253! | 646! | 62! | 256! | 2191! | 5.9! | 42! | 1.34 | 67.7 |
| pic | 413! | 5.1! | 346! | 111! | 398! | 1046! | 97! | 408! | 3283! | 448! | 4270! | 19! | 271 |

- MM 차이: bro, whd~l0.5, off_c0.75~l0.25 모두 window별 −2.4pp ~ +1.6pp 범위이고, 유의한 MM 악화는 없다. bro w32K4는 +1.6pp다.
- Broyden은 K/W ≥ 0.5 영역 (w4K2, w8K4)에서 큰 개선을 보였다 (0.28 / 0.39). 반면 K/W가 작거나 exact anchor 깊은 곳 (w32K4 1.09!, x24 1.71)에서는 악화됐다. 상태 regime에 따라 달라지는 후보다.
- 적합형 adapter 변형 최선 (off_c0.75~l0.25)은 geo 0.961이다. 개별 window 개선은 2–12% 수준이다.

## 4. 독립 test 확인 (test split 100 문제 × 4 position = 386 유효 position, 8 window, finalist 5종; `results/corrop_v5/H2/h2_test_confirm.json`)

- Finalist는 test 실행 전에 동결했다 (`configs/corrop_v5_finalists.json`, 18:20 KST). 목록: jac, bro_msec_0_m4, w5it1_off_T_c0.75~l0.25, v4 whd~l0.5, w5it2_on_T_c0.5~l0.25. 마지막 하나는 DAgger 2차의 사전 지정 변형이고, cal screen을 따로 거치지 않았다.
- test는 두 단계로 돌렸다:
  - 문제 0–63 (`h2_test`, 결과만 따로: `h2_test_confirm_first64.json`)
  - 남는 GPU 시간에 문제 64–99 (`h2_test2`): 계획 최소 100×4를 채우기 위한 추가다. 같은 finalist, 같은 item이고 재조정은 없다.
- 아래 표는 합친 결과다. 첫 64 문제만의 결과도 방향이 같았다: adapter w4K2 0.82\* / w8K4 0.82\*, Broyden 0.73 / 0.62 (ns).

jac 대비 paired KL ratio [95% CI] (문제-그룹 bootstrap 2000), dMM pp [95% CI]:

| window | jac KL / MM | bro_msec_0_m4 | w5it1_off_c0.75~l0.25 | w5it2_on_c0.5~l0.25 | v4 whd~l0.5 |
|---|---|---|---|---|---|
| w4K2 | 2.51e-3 / 1.0% | 1.00 [0.65,1.63], −0.5 | **0.82 [0.75,0.92]\***, 0.0 | **0.88 [0.85,0.91]\***, 0.0 | 1.05 [0.70,2.18], 0.0 |
| w8K4 | 2.46e-3 / 1.3% | 0.60 [0.40,1.06], −0.8 | **0.81 [0.75,0.94]\***, −0.5 | **0.88 [0.85,0.93]\***, −0.5 | 1.07 [0.67,2.42], −0.5 |
| x16w8k4 | 4.41e-4 / 0.5% | **0.46 [0.38,0.95]\***, 0.0 | 0.92 [0.89,0.96]\*, 0.0 | 0.98 [0.94,0.99]\*, 0.0 | 0.77 [0.63,0.82]\*, 0.0 |
| w8K2 | 3.81e-2 / 3.4% | 1.06 [0.98,1.17], +0.5 | 0.97 [0.94,1.00]\*, 0.0 | 0.98 [0.96,0.99]\*, 0.0 | 1.01 [0.86,1.23], +0.5 |
| w16K4 | 4.27e-2 / 3.9% | 0.98 [0.88,1.06], −0.3 | 0.98 [0.94,1.01], −0.3 | 0.99 [0.97,1.00]\*, 0.0 | 1.06 [0.96,1.28], +0.3 |
| w32K4 | 1.49e-1 / 9.3% | 1.06 [0.99,1.15], −0.5 | 0.99 [0.97,1.01], +0.5 | 0.99 [0.97,1.00], +0.3 | 1.03 [0.95,1.10], +1.3 |
| E1 | 4.29e-2 / 2.8% | 1.00 [0.91,1.08], +0.3 | 0.98 [0.93,1.01], **+0.8 [0.0,+1.8]** | 0.99 [0.97,1.00], 0.0 | 1.04 [0.94,1.21], **+1.3 [+0.3,+2.6]** |
| P24 | 5.21e-2 / 3.9% | 1.01 [0.99,1.03], 0.0 | 0.99 [0.97,1.02], +0.3 | 1.00 [0.98,1.01], +0.3 | 1.02 [0.95,1.12], +0.5 |
| geo | | 0.863 | 0.931 | 0.958 | 1.001 |

- operator 호출 수 (lane·round당 W_h matvec 1회): w8K4 100, w4K2 48, E1 43. Broyden은 W_h를 쓰지 않는다 (op_calls 0). 대신 secant memory 갱신 비용이 있고, benchmark replica가 없어 측정하지 못했다.
- **cal → test 재현.**
  - 적합형 adapter 변형 (off_c0.75~l0.25) 은 K/W ≥0.5 window (w4K2, w8K4) 에서 유의한 KL 18–19% 감소를 재현했다 (cal 0.93\*/0.95\* → test 0.82\*/0.81\*). 이 window에서 MM 악화는 없다.
  - E1에서는 MM +0.8pp [0.0,+1.8] 로 경계선 악화가 있다. KL은 0.98 (ns) 이다.
  - DAgger 2차 사전 지정 변형은 더 보수적이다. 0.88\*/0.88\*이고, 모든 window에서 ≤1.00, MM 변화가 없다.
  - Broyden은 점추정이 가장 크다 (w8K4 0.60, x16 0.46\*). 하지만 w4K2/w8K4 CI가 1을 넘고, w8K2/w32K4에서 1.06 (ns) 이다. 문제별 편차가 크다.
  - v4 whd~l0.5는 E1 MM +1.3pp (유의) 이고, exact anchor x16 말고는 이득이 없다.
- **절대 크기.**
  - 개선이 유의한 w4K2/w8K4에서 jac KL은 이미 ~2.5e-3 (MM 1.0–1.3%) 이다. 줄어드는 절대량 ~4.6e-4는 사전 지정 동등성 기준 Δ ≤ max(0.001, 10% baseline) 안에 든다.
  - KL이 큰 window (w8K2, w16K4, w32K4, E1, P24; 3.8e-2 ~ 1.5e-1) 에서는 어떤 방법도 Jacobi보다 3% 넘게 낫지 않다.

## 5. AR pilot과 비용

### 5.1 Free-running AR pilot (AR split 20 문제, gsm8ktr 10 + mmluprox 10, max_new 1024, greedy, last KV; `results/corrop_v5/V5/ar_huginn.{json,txt}`)

| arm (모두 w8K4, last KV) | 정확도 | Δ vs native [95% CI] | flip −/+ | native와 출력 동일 | 같은 답 | 생성 길이 평균 / 중앙 / p90 | cap |
|---|---|---|---|---|---|---|---|
| native (32 loop 순차) | 0.20 (gsm .30, mmlu .10) | — | — | — | — | 106 / 84 / 283 | 0% |
| jac | 0.15 | −0.05 [−0.15, 0] | −1/+0 | 45% | 80% | 107 / 54 / 256 | 0% |
| bro_msec_0_m4 | 0.20 | 0 [0, 0] | 0/0 | 60% | 85% | 106 / 63 / 271 | 0% |
| w5it1_off_c0.75~l0.25 | 0.15 | −0.05 [−0.15, 0] | −1/+0 | 55% | 80% | 98 / 54 / 262 | 0% |

- 20 문제 pilot이라 모든 차이가 CI 안이다 (sign test p=1). Huginn native 정확도 자체가 낮다 (V0 ref: gsm8ktr 0.36, mmluprox 0.18 (10지선다 chance 0.10)). 그래서 AR은 품질 판별력이 약하다.
- adapter 변형은 Jacobi보다 native와 동일한 출력이 조금 더 많다 (55% vs 45%). 정확도는 같다.

### 5.2 측정 비용 (H200 BF16, 격리 GPU 7, CUDA graph, ms / decode step median; `results/corrop_v5/V5/bench_huginn*.json`)

| B | ctx | native | w8K4 jac | w8K4 adapter | E1 jac | E1 adapter | w4K2 jac | w16K4 jac | suf16 (path) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 512 | 49.1 | 31.3 | 39.3 (+25%) | 15.9 | 19.1 (+20%) | 28.3 | 19.0 | 25.5 |
| 1 | 2048 | 57.6 | 42.5 | 50.5 (+19%) | 20.5 | 23.8 (+16%) | 34.2 | 29.0 | 29.9 |
| 1 | 4032 | 67.5 | 56.2 | 64.0 (+14%) | 26.3 | 29.4 (+12%) | 41.4 | 41.7 | 35.0 |
| 4 | 2048 | 65.6 | 81.2 | 90.3 (+11%) | 37.3 | 40.9 (+10%) | 56.2 | 67.2 | 34.4 |
| 16 | 2048 | 110.4 | 236.8 | 250.7 (+6%) | 101.0 | 106.5 (+5%) | 133.1 | 224.4 | 57.5 |

- 전체 표 (B 1/4/16 × ctx 512/2048/4032) 는 `results/corrop_v5/V5/timing_tables.md` 에 있다. B16 ctx4032는 full per-loop KV engine에서 OOM이었다. ctx 4096은 native RoPE table (4096) 이 ctx+64 decode slot을 담지 못해 4032로 쟀다.
- adapter overhead는 lane·round당 W_h matvec (BF16) 이다. 작은 batch에서 상대 비용이 크다 (+12–25% at B1).
- 추정 decode E2E (TPOT B1 ctx2048 × 평균 생성 길이, prefill 제외): native 6.08 s, jac 4.56 s, adapter 4.92 s / 문제. Broyden replica가 없어 측정하지 못했다.
- 참고: Huginn w8K4는 core 호출 16회 / 토큰 (lane 128 eval) 이다. native는 32회 순차다. B≥4에서는 lane batching 이득이 사라진다 (depth-skipping 우월성은 판단 기준이 아님).

### 5.3 결론

- on-policy 재적합 + spectral cap + damping으로 Huginn adapter operator는 처음으로 안정해졌다 (어떤 window에서도 유의한 악화 없음).
- K/W ≥0.5 window에서 KL −18~19% 개선을 독립 test (100×4) 로 확인했다. 그러나 그 regime의 KL이 이미 작아 절대 이득이 동등성 범위 안이고, B1 latency +12–25%를 치른다.
- 사전 규칙에 따라 기본값은 **Jacobi**다. adapter 변형은 frozen 조건부 operator로 인계한다 (`docs/CORROP_V5_POLICY_HANDOFF.md`).

