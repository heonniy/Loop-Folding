# policy-v1 — 실제 PPL, corrector × KV (P0/P1, H1 · H6)

## 0. 지표 정의와 P0 audit

### 이전 실험 수치 audit (`results/policy_v1/P0/v5_audit.json`)

- **v5 replay의 `dnll`은 reference-text PPL이 아니다.** v5 replay에서 `dnll`은 native greedy token에 대한 NLL 차이다 (imitation). 따라서 exp(mean dnll)은 native-continuation PPL 비이고, reference-text PPL로 읽으면 안 된다.
- **재집계 결과, Ouro s13_12 ret full:**

  | 모델 | JSON KL | token-micro KL | problem-macro KL | native-cont PPL 비 |
  |---|---:|---:|---:|---:|
  | 14t | 6.10e-3 | 6.10e-3 | 6.10e-3 | 1.00985 |
  | 26t | 3.21e-3 | 3.21e-3 | 3.21e-3 | 1.00710 |

  - v5 문서 본문의 14t 값 5.49e-3은 token-micro, problem-macro, first-128-token (5.94e-3), exact-prefix (3.80e-3) 어느 집계로도 재현되지 않았다.
  - 불일치를 그대로 기록하고, 임의로 맞추지 않았다.

### 이번 run의 PPL 정의

- **방법:** own-cache replay로 reference text (panel 정의대로)를 teacher-forcing했다. 근사 arm과 native arm이 각자 자기 cache를 쓴다.
- **relative PPL:** relative PPL = exp(mean paired ΔNLL)이다. CI는 doc-cluster bootstrap이다.
- **함께 기록한 지표:** KL(native‖approx), MM, positive-part ΔNLL, token ΔNLL p01/p95/p99.

### Panel

| panel | 내용 | 비고 |
|---|---|---|
| nat | HotpotQA 문맥 text | WikiText/C4 대체 |
| gsm_sol | GSM8K train 정답 풀이 | |
| gsm_gen | native가 생성한 풀이 | 각 모델 자기 생성 |
| m500_sol | MATH-500 풀이 | 이전 실험에 노출된 셋 |

## 1. KL과 실제 PPL의 순위 일치 (H1)

### P5 test (own cache, 모델별로 한 panel 안의 모든 item × method × KV cell, 16–20 cells)

| model | panel | Spearman(KL, signed ΔNLL) | Spearman(KL, positive ΔNLL) | Spearman(KL, MM) | relPPL<1 cell 비율 |
|---|---|---:|---:|---:|---:|
| Huginn | nat | −0.10 | 0.99 | 0.98 | 0.56 |
| Huginn | gsm_sol | **−0.68** | 0.99 | 0.75 | 0.50 |
| Huginn | gsm_gen | 0.18 | 0.97 | 0.93 | 0.81 |
| Huginn | m500_sol | 0.96 | 0.99 | 0.97 | 0.00 |
| Ouro14t | nat | 0.37 | 0.99 | 0.98 | 0.50 |
| Ouro14t | gsm_sol | **−0.38** | 0.98 | 0.98 | 0.80 |
| Ouro14t | gsm_gen | 0.99 | 0.99 | 0.89 | 0.00 |
| Ouro14t | m500_sol | −0.10 | 0.91 | 0.92 | 0.60 |
| Ouro26t | nat / sol / gen / m500 | 0.56 / 0.76 / 0.94 / 0.21 | 0.99 / 0.99 / 1.00 / 0.99 | ≥0.93 | 0.40 / 0.25 / 0.00 / 0.55 |
| Dory | nat / sol / gen / m500 | 0.86 / **−0.76** / 0.74 / −0.14 | 0.97 / 0.96 / 0.90 / 0.71 | 0.71–0.96 | 0.00 / 0.50 / 0.00 / 0.88 |

### P1 dev (Huginn, 5 methods × 2 KV × 3 statics, 6–8 docs)

| panel | Spearman(KL, signed ΔNLL) | doc-bootstrap CI | discordant 쌍 (그중 CI 분리) |
|---|---:|---|---|
| gsm_gen (6 docs) | 0.98 | [0.67, 0.99] | 19 / 465 (0) |
| nat | 0.93 | [0.81, 0.96] | 43 / 465 (0) |
| gsm_sol | 0.78 | [0.72, 0.88] | 93 / 465 (1) |

같은 KV (last) 안에서만 보면 nat 0.53, sol 0.59로 더 약하다.

### 판정

H1은 "KL과 PPL이 대체로 일치한다"는 형태로는 **부분 기각**이다.

- **Positive-part ΔNLL (손상)과 MM은 KL과 거의 완전히 같은 순서다.**
- **Signed reference PPL은 다르게 움직인다.** 정답 풀이 text (gsm_sol, m500_sol)와 일부 nat에서 근사가 reference NLL을 낮추는 경우가 흔하다.
  - 예: Ouro14t s13_12 ret full gsm_sol, Huginn w8K4 sol relPPL 0.993–0.996.
  - 원인 해석: 근사가 native 분포를 평탄하게 만들어, native가 낮게 본 정답 token의 확률을 올리는 것으로 보인다.
  - 이 효과가 손상과 상쇄되어 순위가 뒤집힌다.
- **gsm_gen (native 자기 생성 text)에서는 signed PPL도 KL과 일치한다 (0.93–0.99).** 이 panel에서는 native가 정의상 최적에 가깝기 때문이다.
- **결론과 운영 원칙:**
  - 사전등록 선택은 계획대로 PPL로 했다.
  - 하지만 PPL 예산만으로는 관대하다. KL / positive ΔNLL / tail을 함께 보고했다 (`policy_v1_tolerance.md`).
  - KL은 메커니즘 지표로 쓴다.
  - 손상의 tail은 positive ΔNLL과 p99로 판단한다.

## 2. Corrector × 실제 KV policy (P1, Huginn, own cache, dev, `results/policy_v1/P1/huginn_own.json`)

문서 수는 nat 8, gsm_sol 8, gsm_gen 6이다. rw는 일부 panel에서 6 docs다. 같은 문서 집합의 paired 비교가 아닌 cell이 있으므로 작은 차이는 해석하지 않는다.

**w8K4 (16 rounds), KL / relPPL**

| panel | KV | jac | bro | rw (v3) | w5it1 adapter (off) | w5it2 adapter (on-policy) |
|---|---|---|---|---|---|---|
| nat | full | 7.8e-3 / 1.013 | 7.7e-3 / 1.014 | 9.5e-3 / 1.017 | **5.8e-3 / 1.011** | 6.8e-3 / 1.012 |
| nat | last | 1.0e-3 / 0.998 | 9.4e-4 / 0.997 | 8.8e-4 / 0.995 | 8.8e-4 / 0.998 | 9.2e-4 / 0.998 |
| gsm_sol | full | 1.8e-3 / 0.995 | 1.6e-3 / 0.993 | 1.4e-3 / 0.999 | 1.7e-3 / 0.996 | 1.7e-3 / 0.995 |
| gsm_sol | last | 8.0e-4 / 0.996 | **6.7e-4 / 0.996** | 7.8e-4 / 0.997 | 6.9e-4 / 0.996 | 7.3e-4 / 0.996 |
| gsm_gen | full | 1.6e-3 / 1.002 | **1.1e-3 / 1.001** | 1.1e-3 / 1.002 | 1.4e-3 / 1.002 | 1.5e-3 / 1.002 |
| gsm_gen | last | 3.1e-4 / 1.000 | **2.0e-4 / 1.000** | 3.0e-4 / 1.000 | 3.0e-4 / 1.000 | 2.9e-4 / 1.000 |

**E1 (8 rounds)**

- nat: relPPL full 1.07–1.11, last 1.03–1.08.
- gsm_gen: full 1.05–1.08, last 1.01.

**관찰**

- **KV map 효과가 corrector 효과보다 크다.** Huginn에서는 last (마지막 loop 근사 KV만 쓰고 나머지 bank는 native-path)가 full보다 KL이 2–8× 낮다. 모든 corrector에서 그렇다.
- **같은 KV 안에서 corrector 차이는 작다 (0.65–1.2×).** 최선 operator도 panel마다 다르다: nat full은 w5it1, gen/sol last는 bro.
- **Test (P5, last)에서도 bro w8K4 KL은 jac 대비 0.82×에 그친다.** 비용은 +11–29%다. 따라서 Huginn 기본 corrector는 Jacobi다.
- 같은 KV 안의 순위 일치는 약하다 (last: nat 0.53, sol 0.59). 차이가 작아 signed PPL 잡음에 묻힌다.
- 중간 집계 (07:18, 문서 수가 더 적을 때)에서는 adapter가 nat full에서 jac보다 7× 좋아 보였다. 최종 집계에서는 0.74×로 줄었다. 적은 문서 수에서 corrector 순위가 불안정하다는 증거로 기록한다.

## 2b. Ouro / Dory P1 (dev, own cache, 8 docs/panel, `results/policy_v1/P1/{ouro14t,ouro26t,dory}_own.json`)

**s13_12 (3 rounds) KL — gsm_gen / gsm_sol / nat**

| model | KV | ret (v3 ret_a) | rw | jac | bro | 바닥 (native on 같은 cache) |
|---|---|---|---|---|---|---|
| Ouro14t | full | 3.0e-3 / 3.9e-3 / 1.8e-2 | 2.9e-3 / 3.8e-3 / 1.7e-2 | 4.8e-3 / 5.1e-3 / 2.2e-2 | 4.9e-3 / 5.2e-3 / 2.3e-2 | 0 |
| Ouro14t | f2l | 4.9e-3 / 5.1e-3 / 2.3e-2 | 4.1e-3 / 4.6e-3 / 2.0e-2 | 8.0e-3 / 7.5e-3 / 3.1e-2 | — | 1.2e-3 / 1.7e-3 / 5.9e-3 |
| Ouro26t | full | 1.6e-3 / 2.9e-3 / 1.4e-2 | 1.8e-3 / 2.9e-3 / 1.4e-2 | 4.0e-3 / 4.5e-3 / 1.8e-2 | 3.9e-3 / 4.6e-3 / 1.8e-2 | 0 |
| Dory | full | 2.8e-4 / 1.6e-3 / 2.5e-4 (ret_lin) | 3.1e-4 / 1.3e-3 / 2.2e-4 | 3.2e-4 / 1.3e-3 / 2.3e-4 | — | 0 |
| Dory | last | 1.4e-3 / 3.1e-3 / 7.0e-4 | 1.4e-3 / 3.0e-3 / 7.1e-4 | 1.4e-3 / 3.0e-3 / 7.1e-4 | — | 1.3e-3 / 4.0e-3 / 6.9e-4 |

- **Ouro:** ret ≈ rw < jac ≈ bro. ret/jac는 0.4–0.8× (gen에서 가장 크게 이김)다. f2l은 full 대비 1.3–1.6×다. Test (§3)와 같은 방향이다.
- **Dory:** 세 operator가 10–20% 안에서 같다. last cache에서는 s13_12 KL이 `nat|last` 바닥과 같다. 즉 Dory last에서 loop 근사 오차보다 cache 오차가 지배한다.
- **순위 일치 (Spearman KL~signed ΔNLL, gen / sol / nat):** Ouro14t 0.98 / 0.71 / 0.96, Ouro26t 0.97 / 0.43 / 0.70, Dory 0.90 / **−0.45** / 0.97. 풀이 text panel에서 약하다는 §1 결론과 같다.

## 2c. P1 exact-prefix screen (Ouro14t만 완료, 12 docs/panel, `results/policy_v1/P1/ouro14t_exact_screen.json`)

15 operator × 7 static을 exact prefix에서 비교했다. Huginn / Ouro26t / Dory screen은 시간 부족으로 끝내지 못했다 (`RUN_STATUS_POLICY_V1.md` §3).

**s13_12 KL (gen / sol / m500 / nat)**

| operator | KL |
|---|---|
| v3 rw_lin_urxp | 9.8e-4 / 1.9e-3 / 1.0e-3 / 2.0e-2 |
| v3 ret_a_lin_urxp | 9.3e-4 / 2.5e-3 / 9.8e-4 / 2.1e-2 |
| jac | 1.9e-3 / 3.7e-3 / 1.7e-3 / 2.9e-2 |
| bro_msec_0_m4 | 2.4e-3 / 3.8e-3 / 1.5e-3 / 3.2e-2 |
| v3 s0.5 / pic | 1.3e-2 … / 0.17–1.6 (발산 계열) |

**w4K2 (2 rounds, 넓은 window) KL**

| operator | KL |
|---|---|
| ret_a | 1.0e-2 / 2.3e-2 / 2.5e-2 / 0.18 |
| jac | 0.99 / 0.36 / 0.97 / 2.0 |

**관찰**

- Exact prefix에서도 ret/rw가 jac보다 같은 3 rounds에서 KL 0.5–0.7×다. Window를 넓히면 ret만 살아남는다 (w4K2에서 jac 대비 15–100× 낮다).
- 다만 w4K2 ret의 nat KL 0.18은 사용할 수 없는 수준이다. 그래서 Ouro 최적 static은 여전히 s13_12다 (H2 판정과 같다).
- 모든 operator는 s13_13 (4 rounds, exact)에서 KL ≤ 1e-8로 구현 sanity를 통과했다. aa2 / taa2 (Anderson류)만 4 rounds에서도 1e-5–6e-4가 남는다.

## 3. Ouro / Dory: corrector × KV (P5 test, own cache)

**s13_12 (3 rounds)**

| model | jac full | ret full | jac f2l | ret f2l | native on f2l cache (`nat|f2l`, 바닥) |
|---|---|---|---|---|---|
| Ouro14t | 1.6e-2 / 0.998 | **1.1e-2 / 1.000** | 2.2e-2 / 1.000 | 1.5e-2 / 1.000 | 4.4e-3 / 1.002 |
| Ouro26t | 8.8e-3 / 1.001 | **6.0e-3 / 0.999** | 1.3e-2 / 1.006 | 7.4e-3 / 1.002 | 2.3e-3 / 1.002 |

**Dory s13_12:** jac full 7.5e-4, rw full 7.3e-4, jac last 2.3e-3, rw last 2.3e-3. `nat|last` 바닥은 3.5e-3이다.

**관찰**

- **Ouro:** ret가 jac 대비 KL 0.57–0.69×다. f2l은 full 대비 1.2–1.5× 나쁘다. 이는 v5 결과와 같은 방향이다.
- **Dory:** jac = rw다. last는 full 대비 3×다.
- **관대함의 예:** relPPL은 모든 s13_12 / full 조합에서 1.000 ± 0.0022 안이다. 즉 PPL만 보면 이 차이들이 거의 보이지 않는다.

## 4. H6 (cache) 요약

자세한 내용은 `policy_v1_tolerance.md` §3에 있다.

- No-refresh 근사 cache는 일부 regime에서 충분하다: Huginn last, Ouro full, Dory full.
- Cache map의 KL 바닥은 tolerance 이득을 가린다. Dory last에서 T1m_0.01은 full 대비 60×다.
- Huginn에서는 last가 full보다 좋다. "full이 항상 안전한 기본"이라는 가정은 모델에 따라 틀린다.
