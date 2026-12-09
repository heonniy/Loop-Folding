# policy-v1 — Tolerance / policy tournament (P4 dev → P5 cal/test, H3 · H5 · H6 · H8)

## 0. 절차

- **dev (P4a/P4b):** exact-prefix 측정이다. Static 메뉴, randomized mixture hull, O-menu와 정책 family를 비교했다.
  - T1p/T1m: prefix·max 수렴 tolerance (warm), ParaDiGMS 계열.
  - T1pc: cold start.
  - T2: residual.
  - T3m: extrapolated.
  - T4: depth-aware tolerance (fit-role 감도 profile 곱).
  - T5: risk 회귀, native-completion label.
  - T6: risk 회귀, driver-continuation (recovery-aware) label.
  - T7: T6 + cost rule (k/S 비교 commit).
  - Sonly / Wad: S만, W만 적응.
- **finalist 동결:** `configs/policy_v1_finalists_{huginn,ouro_dory}.json`이다 (commit 452c5db, cc0c013). Cal/test replay보다 먼저 동결했다.
- **사전등록 규칙:** model × method arm × KV map × 예산 b∈{+1, +3, +5%}마다 정한다. cal pooled relative PPL의 95% upper CI ≤ 1+b인 item 중 평균 rounds가 가장 적은 것을 고른다. Best static도 같은 방식으로 고른다.
- **cal/test:** cal은 8+8 docs, test는 12–16 docs × 4 panels이다 (nat, gsm_sol, gsm_gen, m500_sol). 측정은 own-cache replay이고 doc-cluster bootstrap을 썼다.
- **출처:** `results/policy_v1/P5/{model}_cal_selection.json` (선택, test 분석 전 commit 0c6ca11)과 `{model}_test.json`.
- **Online feature 원칙:** online policy feature는 관측 가능한 update/residual norm, depth, round, W/K/S뿐이다. Oracle, target token, true error는 label에만 썼다.

## 1. 사전등록 결과 (test, pooled 4 panels)

| model / arm / KV | 예산 | cal 선택 policy | test rounds | test relPPL [CI] | cal 선택 static | test rounds | test relPPL | rounds 절감 | tail (p99 / pos-dNLL 비) |
|---|---|---|---:|---|---|---:|---|---:|---|
| Huginn jac last | +1%, +3% | T6_3e-4 | 10.42 | 1.0019 [0.998, 1.006] | w8K3 | 12 | 1.0004 | **13.2%** | 1.21 / 1.33 (나쁨) |
| Huginn jac last | +5% | T6_3e-4 | 10.42 | — | E1 | 8 | 1.0101 | −30% | 0.46 / 0.45 |
| Huginn bro last | all | T6_1e-4 | 11.32 | 1.0010 | w8K4 | 16 | 1.0004 | 29.3% | 2.49 / 2.58 (나쁨) |
| Ouro14t ret full | +1% | T1m_0.3 | 3.26 | 0.9992 [0.997, 1.002] | s13_13 (=exact) | 4 | 1.0000 | 18.6% | exact 대비 (비교 불가) |
| Ouro14t ret full | +3/5% | T6_1e-5 | 3.07 | 0.9988 | s13_12 | 3 | 0.9997 | −2.2% | 0.79 / 0.88 |
| Ouro14t ret f2l | +1% | T1m_0.3 | 3.23 | 1.0002 | s13_13 | 4 | 1.0021 | 19.3% | 1.33 / 1.39 |
| Ouro26t ret f2l | +1% | T4m_0.3 | 3.26 | 1.0018 | s13_13 | 4 | 1.0017 | 18.6% | 1.39 / 1.42 |
| Ouro26t ret full | +1/3% | T6_1e-5 | 3.05 | 0.9986 | s13_12 | 3 | 0.9978 | −1.8% | 0.99 / 0.94 |
| Dory jac full | all | T1m_0.01 | 2.87 | 1.0002 [0.9997, 1.0007] | s13_12 | 3 | 1.0016 | 4.4% | 0.29 / 0.31 (좋음) |
| Dory rw full | all | T4m_0.3 | 2.06 | 0.9952 | w4K2 | 2 | 0.9972 | −3% | 0.82 / 0.82 |

**해석**

- **PPL 예산 기준의 한계:** 근사가 reference-text PPL을 오히려 낮추는 경우가 많다 (relPPL<1). 그래서 PPL 예산은 관대한 기준이다. 상세는 `policy_v1_ppl.md`에 있다.
  - Ouro +1%의 "18–19% 절감"은 cal에서 s13_12의 upper CI가 1.0116으로 1%를 넘었기 때문에 생겼다. 그래서 exact (s13_13)와 비교된 것이다.
  - Test에서는 s13_12도 +1%를 통과한다. 즉 이 절감은 cal 표본 (8+8 docs) 잡음에 민감하다.
- **Huginn T6_3e-4:** 사전등록 기준에서 적절한 static과 비교해 ≥10% rounds 절감에 들어오는 유일한 결과다. 다만 tail이 21–33% 무겁다 (KL 1.30×).
- **Huginn bro T6_1e-4:** 29% 절감은 과한 static (w8K4)과 비교한 결과이고, tail도 2.5× 나쁘다.

## 2. 같은 평균 rounds에서의 품질 (post-hoc, test, sensitivity)

비교 대상은 static 두 개를 token 단위로 섞은 mixture hull이다. KL을 선형 보간했고, own-cache로 실제 섞어 실행하지는 않았다. 사전등록 지표가 아니다.

| model / KV | policy (rounds, KL) | 같은 rounds의 static hull KL | KL 비 | hull로 같은 KL에 필요한 rounds | rounds 절감 |
|---|---|---|---:|---:|---:|
| Huginn jac last | T1p_W8_0.1 (12.53, 2.9e-3) | w8K3↔w8K4: 3.6e-3 | 0.80 | 13.8 | ~9% |
| Huginn jac last | T7_1e-4 (11.94, 3.1e-3) | E1↔w8K3: ~4.1e-3 | 0.76 | ~12.4 | ~4% |
| Ouro14t ret full | T4m_0.3 (3.63, 1.0e-3) | s13_12↔s13_13: 4.1e-3 | 0.25 | 3.91 | 7% |
| Ouro14t ret full | T3m_0.03 (3.93, 1.7e-4) | 7.7e-4 | 0.22 | 3.98 | 1.5% |
| Ouro26t ret full | T3m_0.03 (3.61, 6.2e-4) | 2.0e-3 | 0.31 | 3.88 | 7% |
| Dory jac full | T1m_0.01 (2.87, 5.8e-5) | s13_12 (3.0, 7.5e-4) 보다 적은 rounds | <0.08 | ≈3.92 (s13_12↔exact) | **~27%** |

- **D=4 모델 (Ouro, Dory) + full cache:** 수렴/depth-aware tolerance가 같은 평균 rounds에서 KL을 3–13× 낮춘다. Positive-part dNLL과 p99도 같이 낮아진다.
  - 원인은 token마다 필요한 마지막 round가 다르기 때문이다. 쉬운 token은 3 rounds, 어려운 token만 4 rounds를 쓴다.
- **Huginn:** 이득은 KL 20–25% 정도에 그친다. Rounds로 환산하면 4–9%다.

## 3. Cache map이 tolerance 이득의 바닥을 정한다 (H6)

| model | KV | native-on-approx-cache 바닥 KL (`nat|kv`) | best policy KL | 같은 policy의 full cache KL |
|---|---|---:|---:|---:|
| Ouro14t | f2l | 4.4e-3 | T4m_0.3 5.6e-3 | 1.0e-3 |
| Ouro26t | f2l | 2.3e-3 | T4m_0.3 3.4e-3 | 2.0e-3 |
| Dory | last | 3.5e-3 | T1m_0.01 3.5e-3 (vs full 5.8e-5, 60×) | 5.8e-5 |
| Huginn | last | 1.0e-3 | w8K4 1.7e-3 | (full map은 측정 비용 때문에 replay 하지 않음) |

- **바닥 효과:** 근사 cache map이 만드는 KL 바닥이 tolerance 이득을 가린다. Dory last에서 T1m_0.01은 full 대비 60× 나쁘다. 이것은 바닥 (3.5e-3)에 묶인 것이다.
- **정책 calibration 문제는 아니다:** exact-prefix (dev)에서 고른 threshold는 full cache에서는 test에서도 그대로 유지됐다 (Dory dev KL 1.4e-5–1.1e-4 → test 5.8e-5).
- **결론:** no-refresh 근사 cache에서는 "정책이 calibration으로 고쳐진다"는 대안 가설보다 "cache map이 바닥을 정한다"가 맞다. 새 KV 보정 탐색은 범위 밖이라 하지 않았다.

## 4. H3 (stopping) · H5 (adaptive headroom) · H8 (일반화) 판정

### H3 — 부분 지지

- **Huginn:** residual/update 크기만으로는 부족하다 (pooled Spearman 0.10, P3). 그런데 실제 정책 비교에서는 다른 결과가 나왔다. 단순 prefix tolerance (T1p)와 risk 모델 (T6/T7)의 test 성능이 비슷하다 (T1p_W8_0.1 12.53 rounds / KL 2.9e-3 vs T7_1e-4 11.94 / 3.1e-3).
- **Depth-aware tolerance (T4):** Huginn에서는 지나치게 보수적이다 (16.5 rounds). Ouro full에서는 T4m_0.3이 가장 좋은 rounds–KL 점 중 하나다.
- **결론:** "단순 feature로 충분하면 단순 것을 유지"하는 규칙에 따라 다음과 같이 정리한다.
  - Huginn: T1p (warm prefix tolerance).
  - D=4 모델: T1m / T3m / T4m (max tolerance). Risk 모델이 꼭 필요하지는 않다.

### H5 — 부분 지지

- **dev O-menu gap 회수율 (exact-prefix, KL budget 기준):**
  - Huginn nat: 25–54% (KL≤1e-4: jac 54%, adapter 49%, bro 32%).
  - Huginn sol: −30–36%.
  - Ouro14t nat: 29–89%.
  - Ouro gsm: 음수 (static mixture가 이김).
  - Dory nat/sol: 21–46%, gen은 음수.
  - 출처: `results/policy_v1/P4/*_p4_dev.json`. Gap 회수율 = (hull − policy) / (hull − O-menu).
- **해석:** 계획서의 성공 gate 중 "≥30% oracle gap 회수"는 dev exact-prefix의 일부 model/panel/budget에서만 충족된다.
- **Test (own cache):** rounds 기준 ≥10%는 Huginn T6_3e-4 (13.2%, 사전등록)에서만 유효하게 나왔고 tail이 무겁다 (Ouro +1%와 Huginn bro의 18–29%는 exact 또는 과한 static과의 비교). Dory full T1m_0.01 (~27%, post-hoc KL-matched)은 사전등록 지표가 아니다.
- **실제 latency 기준:** 현재 구현으로는 gate 미충족이다 (`policy_v1_system.md`).

### H8 — 부분 지지

- 같은 profiling + calibration 절차를 네 모델에 그대로 적용했다. 그 결과 모델마다 다른 operator / threshold가 선택됐다.
  - Huginn: jac + T6/T1p.
  - Ouro: ret + T1m/T4m/T3m.
  - Dory: jac/rw + T1m_0.01.
- 같은 threshold가 panel 전반에서 유지되는 경향은 있다.
- 다만 cal 표본이 작다 (8+8 docs). 그래서 PPL-budget 선택은 불안정하다 (Ouro +1% 사례).
- Context 길이 bucket과 multiple seed 일반화는 측정하지 않았다.
