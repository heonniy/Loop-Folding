# corrop-v4 C1–C4 — decode KV 공유와 protected tail

## 0. 설정과 표기

**replay 방식.** 같은 고정 token stream (native greedy continuation) 위에서 approximate own-cache replay를 한다.
- 각 row는 자기가 만든 KV를 다음 토큰에 그대로 쓴다.
- 기준은 같은 prefix 위의 native full-depth 분포다. 지표는 per-token KL(native ‖ row)과 top-1 mismatch (mm)다.
- 이 KV는 "근사 state → 근사 KV"이므로 drift가 누적된다. exact-prefix 평가와 다르다.

**KV 공유 정책** (decode 토큰에만 적용; prompt KV는 full이며 Gstrict 변형만 prompt까지 공유):

| 정책 | 저장 bank | 다른 depth가 읽는 bank |
|---|---|---|
| full | 모든 loop | 자기 loop |
| last | 마지막 loop 1개 | 모든 loop가 마지막 loop KV를 읽음 |
| first_last | 첫 + 마지막 | 첫 loop는 자기, 나머지는 마지막 |
| first2_last | 첫 2 + 마지막 | 첫 2 loop는 자기, 나머지는 마지막 |
| l0r1 | 첫 loop 1개 | 모든 loop가 첫 loop KV를 읽음 |

메모리는 kv_banks_stored로 해석적으로 계산한다 (Huginn D=32 기준 last는 1/32).

**body 문법** (`src/loopfold/corrop_v4.py`):
- `@i,j,…`: 선택한 loop만 순차 실행하는 path. 예: `suf16 = @16..31`.
- `W:K:S` window 일정. 예: `16:2` = 16 lane, Jacobi 2 round.
- `^L`: 마지막 L loop를 실제 순차 실행하는 protected tail. 이전 state / cache가 근사이므로 exact native가 아니라 W1/K1 실제 호출이다.
- `^R`: 최종 loop 재실행. `^K`: KV만 refresh. `f`: 첫 loop 순차. `w`: warm seed (이전 토큰 최종 state).
- 등가 확인: `E1R = 16:1/8:2/4:2/4:3^R`와 `t4 = 16:1/8:2/4:2^4`는 KL / mm가 소수점까지 같다.
  W=4, K=3 window는 앞 3 lane이 정확하고, R이 마지막 lane을 다시 계산하므로 수학적으로 같은 계산이다. 구현 sanity로 기록한다.

## 1. Huginn dev pilot (v3 policy split dev, 16 problems × 64 tokens; `results/corrop_v4/C/c12_huginn_pilot_dev.json`)

**공유 자체의 손실은 매우 작다.**

| row | KL | mm |
|---|---:|---:|
| nat\|last | 8.9e-5 | 0.45% |
| nat\|first_last | 8.9e-5 | 0.45% |
| nat\|first2_last | 8.8e-5 | 0.45% |

- first_last / first2_last는 last와 차이가 없다.
- Gstrict (prompt KV까지 마지막 loop만)에서도 nat|last는 2.1e-4로 약 2배다 (`c2_huginn_pilot_Gstrict.json`).

**근사 일정에서는 last KV가 full보다 크게 낫다** (같은 일정의 last / full 비율, group bootstrap 95% CI):

| item | last/full | 비고 |
|---|---|---|
| t16 = 16:2^16 | 0.079 [0.030, 0.377] | |
| t8a = 8:2+^8 | 0.080 [0.031, 0.278] | |
| t12 = 16:1/4:2^12 | 0.104 [0.048, 0.300] | |
| ft8 | 0.112 [0.045, 0.240] | |
| suf16 | 0.123 [0.056, 0.264] | |
| t8c | 0.152 | |
| t8b = 24:1^8 | 0.228 | |
| suf8 | 0.282 | |
| E1R / t4 | 0.325 | |
| E1 | 0.429 | |
| nat16 / nat24 (prefix path) | 0.69 / 0.78 | |

- 해석: full 정책에서는 각 depth가 자기 근사 bank를 읽어 depth별 오차가 쌓인다.
  last 정책은 모든 depth가 마지막 (가장 정확한) bank를 읽어 근사 bank를 아예 쓰지 않는다.
- 계획의 C3 Huginn gate (L ≥ 4에서 ≥ 30% 감소, native mm 증가 ≤ 1pp)를 dev에서 통과했다.

**last KV 위에서의 Pareto** (KL / 순차 단계 수):

| item | evals | KL | mm |
|---|---:|---:|---:|
| suf20 | 20 | 1.16e-4 | 0.44% |
| t16c = 8:2/8:2^16 | 48 | 1.33e-4 | 0.52% |
| ft16 = f15:2^16 | 47 | 1.40e-4 | 0.70% |
| t16 = 16:2^16 | 48 | 1.58e-4 | 0.52% |
| t16b = 16:1^16 (≈ suf17) | 32 | 2.03e-4 | 0.70% |
| suf16 | 16 | 2.83e-4 | 0.48% |
| t12 | 36 | 3.69e-4 | 0.70% |
| suf14 | 14 | 5.72e-4 | 0.88% |
| suf12 | 12 | 1.33e-3 | 0.99% |
| E1 (tail 없음) | 52 | 1.52e-2 | 5.24% |

paired 비교:

| 비교 | 비율 |
|---|---|
| t16 vs suf16 | 0.50 [0.45, 0.60] |
| t12 vs suf14 | 0.70 |
| ft16 vs suf20 | 1.08 [0.99, 1.16] |
| t16b vs suf16 | 0.65 |

- tail은 앞쪽 근사를 거의 완전히 덮는다. 일정 앞부분 (prefix를 16:2로 근사하든 skip하든)의 차이는 작다.
  품질은 대체로 "실제 순차 실행한 마지막 loop 수"로 결정된다.
- 짧은 tail (l1 = `16:1/15:2^1`, l2 = `16:2/14:2^2`)은 KL 0.153 / 0.049로 부족하다.
- refresh: E1R 8.4e-3 < E1K 1.09e-2 < E1 1.52e-2. 최종 loop 재실행이 KV-only refresh보다 낫다. 둘 다 tail ≥ 8보다 훨씬 나쁘다.
- warm seed (이전 토큰 최종 state로 시작, `c2_huginn_warm_pilot_dev.json`):

  | 비교 | 비율 |
  |---|---|
  | wsuf8 vs suf8 | 0.66 [0.50, 0.88] |
  | wsuf12 vs suf12 | 0.89 [0.72, 1.09] |
  | wsuf16 vs suf16 | 0.94 [0.80, 1.05] |
  | wsuf12 vs suf14 | 2.06 |
  | wsuf16 vs suf20 | 2.34 |

  - 짧은 suffix에서만 작은 이득이 있다. 쓸모 있는 길이에서는 loop 2개 추가보다 못하다. 확장하지 않았다.
- 결론 (dev): Huginn은 last KV를 기본으로 한다 (메모리 1/32). 실제 품질-지연은 suffix 길이 / tail 길이로 조절한다.
  "tail 있는 병렬 일정"과 "단순 suffix"의 우열은 순차 단계만으로 판단할 수 없다. t16은 grouped 2 round + 16 순차, suf20은 20 순차다.
  실제 BF16 지연 (C5)로 판정해야 한다.

## 2. Ouro / Dory dev pilot (`c1_{ouro14t,ouro26t,dory}_pilot_dev.json`, 16 problems × 64 tokens)

**Ouro (D=4): 공유가 크게 해롭다.**

| 정책 | 결과 |
|---|---|
| last / full | 7–46배 (모든 item) |
| first_last / full | 1.0–2.4배 |

- 예외: native 일정 nat|first2_last가 1.77e-3 (14t) / 2.7e-4 (26t)로 작다. 그러나 이것은 4 loop를 모두 순차 실행하는 memory-only 옵션이다 (bank 3/4).
- 결론: Ouro는 full KV를 유지한다 (계획의 "Ouro may keep full KV").
- 계획 operator `s13_12 = 1:1/3:2` + v3 `ret_a_lin_urxp` (full):

  | 지표 | ouro14t | ouro26t |
  |---|---|---|
  | KL | 3.40e-3 | 1.60e-3 |
  | mm | 1.66% | 0.60% |
  | 같은 일정 Jacobi 대비 | 0.68 | 0.46 |

  gate 판정은 v4 test 512 tokens에서 한다 (§4).

**Dory (D=4):**

| row | KL | mm |
|---|---:|---:|
| p23 = s31 = t1 | 2.55e-4 | 0.29% |
| nat\|first2_last | 1.8e-6 | |
| nat\|last | 1.35e-4 | |

- 공유 정책 간 차이는 CI 안이다.

## 3. Huginn C4 test (v4 test split; `results/corrop_v4/C/c4_huginn_test.json`)

**설정**

- 48 problems, 최대 320 tokens (max_prompt 640), 8403 tokens.
- native continuation이 짧아 (MMLU-Pro 계열) 평균 유효 길이는 175 tokens다. 반복 / 패딩으로 길이를 늘리지 않았다.
- 4 group × 4 shard로 실행했다 (첫 launch는 OOM, §RUN_STATUS).

**평균 KL은 소수 token spike가 지배한다.**

- 3 problem의 단일 token (KL 2–3.6, 대부분 top-1은 일치)이 전체 KL 합의 90% 이상이다. 같은 spike가 nat|last에도 그대로 있다.
- 그래서 dev (nat|last 8.9e-5)와 test (2.2e-3)의 평균이 크게 다르다.
- 판단은 mm, p95, paired 비교로 한다.

| row | evals | 순차 단계 | KL mean | p50 | p95 | p99 | mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| nat\|last | 32 | 32 | 2.21e-3 | 4.8e-6 | 6.2e-4 | 6.3e-3 | **0.26%** |
| nat\|first_last | 32 | 32 | 2.02e-3 | 4.7e-6 | 6.1e-4 | 5.5e-3 | 0.27% |
| suf24\|last | 24 | 24 | 1.70e-3 | 5.2e-6 | 6.0e-4 | 5.5e-3 | 0.26% |
| suf20\|last | 20 | 20 | 1.70e-3 | 7.1e-6 | 7.5e-4 | 6.8e-3 | 0.30% |
| t16\|last (≡ suf18) | 48 | 18 | 1.62e-3 | 9.9e-6 | 9.3e-4 | 8.5e-3 | 0.40% |
| suf16\|last | 16 | 16 | 1.55e-3 | 1.8e-5 | 1.6e-3 | 1.0e-2 | 0.51% |
| nat24 = @0..23 \|last | 24 | 24 | 2.50e-3 | 2.6e-5 | 2.8e-3 | 1.6e-2 | 0.56% |
| suf14\|last = t12b\|last | 14 / 52 | 14 | 1.67e-3 | 3.9e-5 | 3.1e-3 | 1.6e-2 | 0.73% |
| suf12\|last | 12 | 12 | 2.30e-3 | 1.0e-4 | 7.1e-3 | 3.3e-2 | 1.12% |
| E1R\|last | 53 | 9 | 9.09e-3 | 5.3e-4 | 3.4e-2 | 0.12 | 2.32% |
| suf20\|full | 20 | 20 | 2.05e-3 | 3.5e-5 | 4.2e-3 | 2.7e-2 | 0.68% |
| t16\|full | 48 | 18 | 2.44e-3 | 7.6e-5 | 8.3e-3 | 4.1e-2 | 0.86% |
| suf16\|full | 16 | 16 | 5.39e-3 | 1.7e-4 | 1.5e-2 | 7.9e-2 | 1.48% |

**C3 gate (test 재확인): 통과.**

| 비교 | KL 비율 | ΔMM |
|---|---|---|
| suf16 last vs full | 0.288 [0.084, 0.595] | −0.96 pp [−1.20, −0.76] |
| suf20 last vs full | 0.83 [0.22, 1.26] | −0.38 pp [−0.58, −0.19] |
| t16 last vs full | 0.66 [0.13, 1.61] | −0.45 pp [−0.66, −0.25] |

- native 공유 (nat|last)의 mm은 0.26%다 (≤ 1 pp). first_last는 last와 같다 (KL 0.91 [0.33, 1.29], ΔMM +0.01 pp).

**long-interval drift.**

| row | 0–16 | 64–128 | 256–512 |
|---|---:|---:|---:|
| suf16\|full | 2.6e-3 | 7.7e-3 | 6.2e-3 |
| t16\|full | 6.4e-4 | 3.3e-3 | 2.6e-3 |
| suf16\|last | 4.5e-3 | 1.1e-3 | 7.0e-4 |
| suf20\|last | 8.0e-3 | 1.1e-3 | 4.1e-4 |

- full KV 근사 일정은 생성이 진행되며 KL이 커진다.
- last KV에서는 late 구간이 오히려 작다. 초반 값은 위 spike 때문이다.
- 즉 approximate own-cache drift는 last KV 공유로 사라진다 (Huginn, ≤ 320 tokens 범위).

**구조 결과 — shared-KV own-cache replay에서도 parallel window = suffix path.**

v3에서 "Jacobi W:K:S 일정 = depth 부분집합 path"를 exact prefix KV 조건에서 정리 + 실측으로 이미 확인했다 (`RESULTS_CORROP_V3.md` 결론 3). v4는 같은 등가가 own-cache replay에서 어떻게 되는지를 확인한다.

- `t12b = 20:2^12`와 `suf14 = @18..31`이 8403 token 전부에서 KL / top-1이 같다 (ratio 1.000 [1.000, 1.000]).
- 이유:
  1. 모든 lane의 초기 추정이 같은 s0이면, Jacobi K round 후 마지막 lane = F_{W−1}∘…∘F_{W−K}(s0)이다. 즉 마지막 K depth만 실행한 path와 같다.
  2. last 계열 정책에서는 과거 token KV가 마지막 loop에서만 오므로, 앞 lane이 쓴 KV는 다시 읽히지 않는다.
- 따라서 `t16 = 16:2^16`은 `suf18`과 같고, W − K개 lane은 계산 낭비다.
- full KV에서는 앞 lane의 KV가 다음 token에서 읽혀 등가가 깨지고 더 나빠진다 (t16|full 2.44e-3 vs last 1.62e-3).
- 같은 이유로 dev의 `E1R ≡ t4`, Dory의 `s31 ≡ t1 ≡ p23` (K = 1)도 정확히 같다.
- 결론: Huginn에서 "protected tail + 병렬 prefix"의 품질은 "실제로 순차 실행된 depth 수 (tail + K)"로 정해진다. 병렬 prefix lane은 품질에 기여하지 않는다.
- v3 대비 새로운 점:
  - v3는 approximate own-cache replay에서 suffix path가 exact prefix 대비 9–16배 나빠져, 20 rounds 이상에서는 native-prefix path와 차이가 없다고 보고했다 (full per-loop KV).
  - v4에서 last KV를 공유하면 이 열화가 대부분 사라진다 (suf16 last/full 0.29, late 구간 drift 없음). suffix가 prefix보다 다시 낫다 (suf24 vs nat24 0.68).
  - 즉 v3의 replay 열화 원인은 depth별 근사 KV bank였다.
  실제 BF16 timing (C5)에서도 t16은 suf18보다 느리다 (`findings/corrop_v4_integration.md`).

**depth 수에 따른 경계** (paired ΔMM):

| 비교 | ΔMM |
|---|---|
| suf14 → suf16 | −0.21 pp [−0.35, −0.08] |
| suf16 → suf20 | −0.21 pp [−0.33, −0.10] |
| suf20 → suf24 | −0.04 pp (n.s.) |

- suffix가 prefix보다 낫다: suf24 vs nat24 KL 0.68 [0.15, 0.90], ΔMM −0.30 pp.
- suf20 이상은 native 공유 (nat|last)와 구별되지 않는다.

**1024-token 장문 확인 (C7, `results/corrop_v4/C/c7_huginn_long1024.json`)**

- 설정: v4 test 140 problems 중 native continuation ≥ 1024인 14 problems × 1024 tokens (14336 tokens).
- **주의: 이 긴 continuation은 반복 루프다.**
  - distinct 4-gram 비율은 0.12–0.39이고, 512–1024 구간은 대부분 < 0.1이다. C4의 짧은 문제는 0.91이다.
  - 반복 / 패딩을 인위로 만든 것은 아니지만, late 구간은 예측이 쉬운 텍스트다.
  - 따라서 이 결과는 "실제 긴 추론에서 drift가 없다"는 증거가 아니다. "같은 token stream에서 last가 full보다 낫다"는 paired 비교로만 쓴다.
  - Dory / Ouro의 긴 reference는 정상 텍스트다 (distinct 4-gram 중앙값 0.76–0.90).

| row | KL | mm | p95 | p99 | 128–256 | 256–512 | 512–1024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| nat\|last | 2.8e-4 | 0.08% | 5.0e-4 | 3.7e-3 | 8.8e-4 | 3.3e-4 | 1.6e-4 |
| suf20\|last | 3.0e-4 | 0.08% | 5.6e-4 | 3.5e-3 | 7.5e-4 | 3.9e-4 | 1.9e-4 |
| suf16\|last | 3.6e-4 | 0.21% | 8.8e-4 | 5.7e-3 | 1.0e-3 | 4.1e-4 | 1.9e-4 |
| suf20\|full | 7.6e-4 | 0.32% | 2.4e-3 | 1.3e-2 | 2.4e-3 | 8.9e-4 | 3.0e-4 |
| suf16\|full | 2.44e-3 | 0.59% | 7.7e-3 | 4.7e-2 | 7.3e-3 | 2.6e-3 | 1.0e-3 |

- last vs full:
  - suf16: 0.148 [0.097, 0.232], ΔMM −0.38 pp.
  - suf20: 0.394 [0.248, 0.602].
  - C4 (≤ 320 tokens)와 같은 방향이고, 차이는 더 크다.
- suf20|last는 nat|last와 같은 수준이다. suf16|last는 suf20|last 대비 1.20 [0.99, 1.45]다.
- 1024 tokens까지 last 계열의 구간 KL은 커지지 않는다 (위 반복 텍스트 주의).

## 4. Ouro C3 gate / Dory sanity (v4 test split)

### 4.1 Dory sanity — 통과 (late 구간 주의)

`results/corrop_v4/C/c3_dory_test.json`: v4 test 24 problems × 256 tokens, 6144 tokens.

| row | evals | KL | mm | KL exact-prefix | p50 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| nat\|last (native 깊이, last KV) | 4 | 1.05e-3 | 0.41% | 0 | 5.9e-7 | 2.2e-2 | 0.37 |
| **p23\|full** (= s31 = t1) | 2 | **1.64e-3** | **0.80%** | 3.4e-4 | 3.6e-6 | 2.6e-2 | 1.23 |
| p23\|last | 2 | 1.64e-3 | 0.70% | | | | |
| w4K2\|full | 8 | 1.56e-3 | 0.70% | 3.4e-4 | | | |
| nat2 = @0,1 (prefix path) | 2 | 2.71e-3 | 0.90% | 2.33e-3 | | | |

- 계획 기준 (KL ≤ .002, mm ≤ 1%, 2 round, 256 tokens)을 **전체 평균에서 통과**한다. 추가 operator는 만들지 않는다.
- 구간별 p23|full KL / mm:

  | 구간 | KL | mm |
  |---|---:|---:|
  | 0–16 | 1.6e-4 | 0.52% |
  | 16–64 | 1.8e-4 | 0.35% |
  | 64–128 | 6.0e-4 | 0.52% |
  | 128–256 | **2.9e-3** | **1.14%** |

  - 128–256 구간만 놓고 보면 두 기준을 넘는다.
  - 같은 body의 exact-prefix 대조 대비 late 비율은 4.8이다. 즉 Dory의 late 증가는 위치 난이도가 아니라 **approximate KV drift**다.
  - native 깊이에 last KV만 써도 (nat|last) late KL이 1.9e-3이다.
- KV 정책 (last vs full)은 모든 item에서 차이가 없다 (ratio 0.99–1.05, CI가 1을 포함).
- 등가 확인: s31 = `3:1/1:1`, t1 = `3:1^1`, p23 = `@2,3`의 KL이 token 단위로 같다 (ratio 1.000 [1.000, 1.000]).
  K = 1 window의 출력은 마지막 lane 하나의 depth만 반영하므로 path와 같다.
- 256 tokens 결론: Dory는 2-loop path (p23)로 계획 기준을 만족한다.

**1024-token 장문 확인 (C7, `results/corrop_v4/C/c7_dory_long1024.json`)**

- 설정: v4 test 중 native continuation ≥ 1024인 16 problems × 1024 tokens (16384 tokens, 반복 / 패딩 없음). exact-prefix 대조를 포함했다.

| row | 속도 (실측) | KL | mm | p95 | 128–256 | 256–512 | 512–1024 | exact-prefix KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nat\|last (native 깊이, last KV) | 1.00× | 3.11e-3 | 1.12% | 9.1e-3 | 2.0e-3 | 5.3e-3 | 3.0e-3 | |
| **p23\|full** | 1.71× | **4.70e-3** | **1.81%** | 1.8e-2 | 2.3e-3 | 6.4e-3 | 5.5e-3 | 1.65e-3 |
| p23\|last | 1.71× | 4.18e-3 | 1.61% | 1.4e-2 | 2.7e-3 | 6.4e-3 | 4.4e-3 | |
| **p123\|full** (3 loops) | 1.26× | **1.26e-3** | **0.99%** | 5.3e-3 | 1.5e-3 | 1.4e-3 | 1.4e-3 | 1.39e-3 |
| p123\|last | 1.26× | 3.35e-3 | 1.26% | 1.0e-2 | 2.5e-3 | 5.1e-3 | 3.5e-3 | |

- **p23은 256 tokens 이후 Dory 기준 (KL ≤ .002, mm ≤ 1%)을 넘는다.** 256-token 결론은 장문으로 일반화되지 않는다.
  - 증가는 512 이후 포화한다 (256–512 6.4e-3 → 512–1024 5.5e-3). 폭주는 없다.
  - approx / exact-prefix 비율은 전체 2.85다. 같은 body의 exact-prefix KL도 위치에 따라 커지므로 (late 2.9e-3), 위치 효과와 cache drift가 함께 있다.
- p123|full (3-loop path)은 1024 tokens까지 기준 안이다. p23 대비 0.27 [0.18, 0.38], ΔMM −0.82 pp다.
  - approx KL이 exact-prefix와 같은 수준이다 (late 비율 0.54–1.03). 즉 cache drift가 없다.
- KV 정책: 장문에서는 last 공유가 p123을 2.65배 [1.57, 4.86] 나쁘게 만든다. native 깊이에서도 last 공유만으로 3.1e-3이다.
  - 256 tokens에서 "정책 간 차이 없음"이던 결론이 장문에서는 바뀐다. **Dory는 장문 생성에서 full KV를 유지해야 한다.**
- 결론 (Dory):
  - 짧은 생성 (≤ 256): p23 (1.71×).
  - 긴 생성 (≥ 512): p123|full (1.26×).
  - 생성 길이에 따른 static 선택이며, operator는 여전히 필요 없다.
  - AR pilot은 `findings/corrop_v4_integration.md`에 있다.

### 4.2 Ouro C3 gate — 계획 후보 실패, `^K` (KV-only refresh) 추가 탐색에서 통과

**계획 후보: `s13_12 = 1:1/3:2` + v3 `ret_a_lin_urxp`, full KV** (`results/corrop_v4/C/c3_ouro{14t,26t}_gate_test.json`, v4 test 32 problems × 512 tokens)

| 지표 | ouro14t | 기준 (14t) | ouro26t | 기준 (26t) |
|---|---:|---:|---:|---:|
| KL (approx own-cache) | 6.12e-3 | ≤ .006 **실패** | 3.44e-3 | ≤ .0035 |
| mm | 2.31% | ≤ 3% | 1.64% | ≤ 2.5% |
| approx / exact-prefix KL | **1.59** | ≤ 1.5 **실패** | **1.60** | ≤ 1.5 |
| 가장 강한 path 대비 (14t p023, 26t p013) | 0.58 | ≥ 20% 감소 | 0.64 (p013); p023 대비 0.56 | ≥ 20% 감소 |
| 같은 일정 Jacobi 대비 | 0.67 | | 0.47 [0.43, 0.50] | |
| late (256–512) / early | 4.51 (vs 0–16), 1.78 (vs 0–64) | ≤ 2 | 8.2 (vs 0–16), **2.30** (vs 0–64) | ≤ 2 |

- 판정: **계획 후보는 C3 gate를 통과하지 못했다** (14t: KL과 approx/exact 비율 둘 다 초과; 26t: KL은 .0035 바로 아래로 통과했지만, approx/exact 1.60 (> 1.5)과 late/early 2.30 (> 2)으로 실패).
- late/early 증가는 대부분 위치 효과다. 같은 body의 exact-prefix KL도 late에서 커진다. 그래서 approx/exact 비율로 drift를 따로 본다.
  - 14t의 approx/exact 비율은 early (0–64) 1.26 → late (256–512) 1.61로 커진다. 즉 drift 성분이 실제로 있다.
- s112 (`1:1/1:1/2:1`) + ret는 p023 대비 1.06으로 이득이 없다.
- 원인 분석: approximate 성분은 depth-3 KV bank에서 온다.
  - s13_12에서 lane 1·2는 K = 2 후 exact이고, lane 3 (마지막 loop)만 approximate x_2에서 계산된다.
  - 그래서 다음 token이 읽는 depth-3 K/V만 근사다 (14t: k_err_term 0.069, 4 bank 평균 0.017 = term/4. 즉 나머지 bank 오차는 0).

**추가 탐색 (계획의 gate 실패 분기): `^K` = 마지막 loop KV만 확정된 x_{D−1}로 재계산**

- body 출력 (logits)은 그대로 두고, depth D−1 bank의 이번 token K/V만 committed x_{D−1}에서 다시 쓴다.
- s13_12에서는 x_{D−1}이 이미 exact이므로 모든 bank가 exact-prefix와 같아진다. 결과적으로 approximate KL = exact-prefix KL (k_err_term 3e-7).
- 비용: 순차 call 1회 추가 (s13_12K = 4 round = native와 같은 순차 단계). 다음 token의 첫 W=1 call과 합치는 fused deferred refresh는 비용 proxy로만 측정했다 (아래).

| | ouro14t cal (16 × 512) | ouro14t test (32 × 512) | ouro26t cal | ouro26t test |
|---|---:|---:|---:|---:|
| s13_12K + ret KL | 3.32e-3 | 3.86e-3 | 1.74e-3 | 2.15e-3 |
| mm | 1.49% | 1.82% | 1.17% | 1.39% |
| approx / exact-prefix | 1.00 | 1.000 (gate test exact-prefix 3.858e-3와 일치) | 1.000 | 1.000 (gate test exact-prefix 2.147e-3와 일치) |
| 가장 강한 path 대비 | 0.38 (p023) | 0.37 (p023; ΔMM −1.50 pp [−1.80, −1.22]) | 0.35 (p023) | 0.40 [0.38, 0.43] (p013); p023 대비 0.35 |
| no-K s13_12 대비 | 0.62 | 0.63 | 0.65 | 0.62 |
| late / early (vs 0–64) | 1.97 | 1.45 | 1.40 | 1.80 |

- 14t와 26t 모두 cal과 test에서 다섯 기준을 모두 통과한다. s112K + ret는 26t test에서 KL 2.95e-3, p013 대비 0.55로 26t 기준을 통과하지만, 14t test (6.49e-3)에서는 KL 기준을 넘는다.
- s112K + ret (14t test)는 KL 6.49e-3으로, s112 대비 0.58이지만 s13_12K보다 나쁘다 (0.59).
- Jacobi에도 `^K`가 듣는다 (s13_12K|jac 14t test 6.33e-3, no-K 9.16e-3). 그러나 operator가 있을 때가 더 낫다 (ret / jac 0.61).

**지연 (C5, `results/corrop_v4/C/bench_ouro14t.json`, native 대비 속도)**

| item | 순차 round | ctx512 B1 | B16 | ctx2048 B1 | B4 | B16 | ctx4096 B1 | B16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| native (ms) | 4 | 18.5 ms | 30.5 ms | 25.9 ms | 34.1 ms | 60.3 ms | 36.0 ms | 100.1 ms |
| s13_12 + ret | 3 | 1.14 | 0.88 | 1.11 | 0.97 | 0.70 | 1.11 | 0.64 |
| **s13_12K + ret** (unfused) | 4 | 0.89 | 0.72 | **0.87** | 0.78 | 0.59 | 0.87 | 0.55 |
| s13_12 Jacobi | 3 | 1.18 | 0.90 | 1.14 | 0.98 | 0.70 | 1.13 | 0.64 |
| s112 + ret | 3 | 1.25 | 1.18 | 1.25 | 1.23 | 1.08 | 1.25 | 1.05 |
| 3-loop path (p023 = @0,2,3) | 3 | 1.33 | 1.33 | 1.33 | 1.33 | 1.33 | 1.33 | 1.33 |

- operator 오버헤드 (ret vs Jacobi, 같은 일정)는 B1에서 3% 안팎이다. 지연 차이의 대부분은 grouped 3-lane call 비용이다.
- B와 ctx가 커지면 s13_12 계열은 native보다 느려진다 (B16 ctx 2048 0.70×).
- 따라서 **Ouro에서 품질 gate를 통과한 유일한 구성 (`^K`)은 현재 실행기에서 모든 B / ctx에서 native보다 느리다 (0.55–0.89×).**
  - `^K`의 의미: drift 원인이 마지막 loop KV라는 진단이다.
  - **fused deferred refresh 비용 proxy** (`--fuse_refresh`, 같은 shape의 2-lane grouped call):
    - s13_12K-fused: B1 1.06–1.10×, B16 0.57–0.83×.
    - s112K-fused: B1 1.19–1.20×, B4 1.10–1.22×.
    - 세부는 `findings/corrop_v4_integration.md` §3.1.
  - 실제 비연속 bank group context 구현과 측정은 하지 않았다. 이는 별도 검토 대상이다.
- KV 공유는 Ouro에서 해롭다 (§2). Ouro는 full KV를 유지한다.
