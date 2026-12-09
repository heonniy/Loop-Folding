# RESULTS — policy-v1 (Category 2): PPL, corrector × W/K/S, recovery-aware tolerance (H200×8, 2026-12-10)

**출처 문서**

- 계획: `docs/POLICY_V1_PPL_RECOVERY_STRIDE_H200.md` (plan commit 427cb4b7).
- 상세 findings:
  - `findings/policy_v1_ppl.md` (P1, H1, H6 cache)
  - `findings/policy_v1_interaction.md` (P2, H2)
  - `findings/policy_v1_recovery_oracle.md` (P3, H3/H4/H5 oracle)
  - `findings/policy_v1_tolerance.md` (P4 → P5 cal/test, H3/H5/H6/H8)
  - `findings/policy_v1_system.md` (P5 timing, H7, depth-skip 별도 비교, AR pilot)
- 실행 기록, 실패, 미실시, 실제 GPU-h: `RUN_STATUS_POLICY_V1.md`.
- 원자료 요약: `results/policy_v1/{P0,P1,P3,P4,P5}/`, `results/policy_v1/ledger.json`.
- 동결 파일:
  - finalist: `configs/policy_v1_finalists_{huginn,ouro_dory}.json`
  - fit: `configs/policy_v1_fitted/`
  - split: `configs/policy_v1_splits/docs.json` (roles sha 21296e24)
- 기존 CORROP 결과는 건드리지 않았다. 새 결과는 모두 `policy_v1` namespace에 있다.

**데이터와 규칙**

- **split:** 새 문서 split이다. 역할은 fit / dev / cal / test / ar이다.
  - Panel: nat (HotpotQA 문맥, native reference), gsm_sol (GSM8K train 정답 풀이 text), gsm_gen (native가 생성한 풀이), m500_sol (MATH-500 풀이, 이전 실험에 노출된 셋).
  - WikiText/C4는 신뢰 경로로 받을 수 없어 쓰지 않았다 (계획의 fallback).
- **지표:**
  - own-cache replay: 실제 reference-text NLL로 relative PPL = exp(mean paired ΔNLL)을 계산했다. Doc-cluster bootstrap 95% CI.
  - 같은 replay에서 KL(native‖approx), top-1 mismatch (MM), positive-part ΔNLL, token ΔNLL p99도 함께 쟀다.
  - exact-prefix 1-step KL은 진단용이다 (dev).
- **Corrector 계수:** CORROP-v3/v4/v5 동결본을 그대로 썼다. 새 corrector fitting은 하지 않았다.
- **Online policy feature:** 관측 가능한 update/residual norm, depth, round, W/K/S뿐이다. Oracle, target token, true error는 offline label에만 썼다.
- **사전등록 규칙:** finalist와 선택 규칙을 cal/test 실행 전에 동결했다 (commit 452c5db, cc0c013).
  - 규칙: cal에서 relative PPL upper CI ≤ 1+b (b = 1/3/5%)를 만족하는 item 중 rounds가 가장 적은 것.
  - Cal 선택은 test 분석 전에 commit했다 (0c6ca11).
  - 시간 때문에 cal과 test replay는 동시에 실행했다.

## 1. 가설별 판정

| 가설 | 판정 | 핵심 근거 |
|---|---|---|
| H1 metric (KL ↔ 실제 PPL) | **부분 기각** | 같은 panel 안 cell 간 Spearman(KL, signed ΔNLL)이 풀이 text에서 음수다 (Huginn gsm_sol −0.68, Ouro14t −0.38, Dory −0.76). 근사가 reference PPL을 낮추는 cell 비율은 최대 0.8–0.88이다. 반면 KL ↔ positive-part ΔNLL은 0.71–0.99, KL ↔ MM은 0.71–0.98이다. Signed PPL은 손상을 상쇄해 숨긴다. |
| H2 solver × policy | Huginn **기각**, Ouro **부분 지지**, Dory 해당 없음 | Huginn: corrector@K는 어떤 W8 조합에서도 Jacobi@K+1을 KL로 이기지 못한다. 품질이 문제되는 8–12 rounds 영역에서 세 operator가 같다. Ouro: ret@W4K2가 jac@W4K3을 크게 이긴다 (KL 0.14 vs 1.5). 즉 safe window는 넓어지지만, 최적 static s13_12의 rounds는 그대로다. 이득은 같은 rounds에서 KL 25–30% 감소다. |
| H3 stopping | **부분 지지** | Huginn pooled boundary err ~ final KL 0.10, depth 0.63이다. 잔차만으로는 부족하다. 그러나 test에서 단순 prefix tolerance (T1p)가 risk 모델 (T6/T7)과 비슷한 성능을 냈다. D=4 모델에서는 단순 max tolerance로 충분하다. |
| H4 recovery | **지지** | 같은 norm 섭동의 recovery gain이 depth에 따라 지수적으로 커진다 (Huginn KL/err² 1.4e-4 → 0.20). Recovery-aware label (driver continuation)에서 full feature 모델의 MSE가 depth+norm 모델의 절반 이하다 (Huginn 3.07 → 1.40). 비단조 사례도 있다. |
| H5 adaptive headroom | **부분 지지** | dev O-menu gap 회수율은 Huginn nat 25–54%, Ouro14t nat 29–89%, Dory nat/sol 21–46%다. gsm panel에서는 음수인 경우가 많다. Test 사전등록 기준 ≥10% rounds 절감: Huginn T6_3e-4 (13.2%, tail 21–33% 악화), Ouro +1% (18.6–19.3%, 비교 대상이 exact static이며 cal 잡음으로 생김; §2). |
| H6 cache | **지지** | 근사 cache map의 KL 바닥이 tolerance 이득을 가린다: Ouro f2l 바닥 4.4e-3, Dory last 3.5e-3 (같은 정책 full 대비 60×). Huginn은 last가 full보다 own-cache 품질이 좋다. Exact-prefix에서 고른 threshold는 full cache에서는 유지된다. |
| H7 system | **지지 (adaptive에는 부정적)** | Rounds 감소는 B1–B4에서만 latency 감소로 이어진다. Policy는 eager + host sync라 같은 품질의 CUDA-graph static보다 느리다 (Huginn B1 T6_3e-4 38.7 ms vs w8K3 24.0 ms). Broyden은 같은 품질에서 +11–29% 비용이다. |
| H8 일반화 | **부분 지지** | 같은 절차를 네 모델에 적용하면 모델별로 다른 operator / threshold가 선택된다. 다만 cal 8+8 docs에서 PPL-budget 선택이 불안정하다 (Ouro +1% 사례). Context 길이와 seed 일반화는 측정하지 않았다. |

## 2. 성공 gate (계획서) 판정

계획서 기준: 하나 이상의 model/workload/budget에서 다음 중 하나를 harmful tail 없이 만족해야 한다.

- oracle gap ≥30% 회수
- quality-matched 최강 static 대비 latency 또는 rounds ≥10% 이득

| 기준 | 결과 |
|---|---|
| oracle gap ≥30% | dev exact-prefix에서만 충족 (Huginn nat KL≤1e-4 jac 54%, Ouro14t nat ret KL≤1e-3 78%). Own-cache test에서는 O-menu를 측정하지 않았다. |
| rounds ≥10% (사전등록) | Huginn jac last T6_3e-4: 10.42 vs w8K3 12 rounds (13.2%), relPPL 1.0019 [0.998, 1.006] vs 1.0004 (둘 다 +1% 이내). 그러나 KL 1.30×, ΔNLL p99 1.21×, positive ΔNLL 1.33×로 **tail이 무겁다.** Huginn bro T6_1e-4는 w8K4 대비 29.3%지만 tail 2.5×다. |
| rounds ≥10% (사전등록, Ouro +1%) | Ouro14t ret full/f2l T1m_0.3 18.6% / 19.3%, Ouro26t f2l T4m_0.3 18.6% vs s13_13. 그러나 s13_13은 exact (4 rounds)다. Cal에서 s13_12의 upper CI가 1.0116으로 +1%를 넘어 exact가 비교 대상이 됐다. Test에서는 s13_12도 +1%를 통과하고 s13_12 (3 rounds)보다 policy가 rounds를 더 쓴다. f2l에서는 tail 1.33–1.42×로 나쁘다. **유효한 통과로 보지 않는다.** |
| rounds ≥10% (post-hoc, quality-matched by KL, 보간 hull) | Dory jac full T1m_0.01: ~27% (KL 5.8e-5, 3.0 rounds의 s13_12보다 13× 낮음). 사전등록 지표가 아니다. |
| latency ≥10% | **미충족.** 현재 eager policy 구현은 모든 B/C에서 graph static보다 느리다. |

**결론:** tail 조건까지 포함하면 사전등록 성공 gate를 충족하지 못했다. 계획서 규칙대로 **배포 기본값은 단순 static으로 유지**한다. Adaptive tolerance의 조건부 이점과 실패를 아래와 같이 보고한다.

## 3. 최종 정책 후보와 근거 (final method lock 아님)

| model | 기본 (static) | 조건부 후보 (adaptive) | 근거 |
|---|---|---|---|
| Huginn | jac w8K3 (12 rounds, last KV). 품질 우선이면 w8K4 | T1p_W8_0.1 (warm prefix tolerance) 또는 T7_1e-4 (recovery-aware risk + cost rule). Rounds −0.5~4%, KL −20~25% | 사전등록 T6_3e-4는 13.2% 절감이지만 tail 악화. Latency는 per-round graph 구현 전까지 static이 우세. |
| Ouro14t / 26t | ret_a s13_12 (3 rounds, full KV) | 품질 모드 T4m_0.3 / T3m_0.03 (full KV). 같은 평균 rounds에서 static hull 대비 KL 3–4× 낮음 | f2l cache에서는 바닥 때문에 이득 소실. Eager 구현은 latency 2–4× 손해. |
| Dory | rw/jac w4K2 (2 rounds) | 품질 모드 T1m_0.01 (full KV, 2.87 rounds, KL 5.8e-5) | last cache에서는 이득 소실 (60×). Depth skip p013의 KL도 2e-5–2e-4라 loop 중복이 크다. |

Corrector 선택은 다음과 같다.

- Huginn: Jacobi (Broyden과 adapter는 비용만 증가).
- Ouro: v3 ret_a 또는 rw. 같은 rounds에서 KL −25~30%, 비용 +≤3%.
- Dory: Jacobi.

## 4. Free-running AR pilot (제한적, 승인 범위)

Cal own-cache sanity를 통과한 후보만 돌렸다.

- **Huginn:** 16 문제, max_new 256. Arm: w8K3, w8K4, T6_3e-4, T6_1e-4 (jac, last).
- **Ouro14t:** 16 문제, max_new 2048. Arm: s13_12, T1m_0.3, T4m_0.3 (ret_a, f2l).
  - 처음에는 max_new 256으로 돌렸는데 모든 arm이 thinking 도중 잘렸다. 그래서 2048로 다시 돌렸다.

정확도 수치와 길이, 실현 rounds/token, native와의 일치율은 `findings/policy_v1_system.md` §5에 있다. 표본이 작아 CI가 넓다. 동등성 검정이 아니다.

## 5. 이번 run의 주요 교훈

1. **PPL은 꼭 필요하지만 signed PPL만으로 고르면 관대해진다.** 근사가 정답 풀이 text의 NLL을 오히려 낮추는 경우가 흔하다. Positive-part ΔNLL / tail과 KL을 함께 봐야 한다.
2. **Corrector는 D=4 Ouro에서만 의미 있다.** 같은 rounds에서 품질을 높이고 큰 window를 살린다. Huginn에서는 같은 품질에서 round 이득이 없다.
3. **Tolerance 이득의 크기는 cache map이 정한다.** 바닥이 높으면 정책 차이가 사라진다.
4. **Adaptive 정책을 실제 latency로 바꾸려면 round 단위 CUDA graph와 cheap decision이 필요하다.** 지금 eager 구현은 이득을 모두 잃는다. 이것이 다음 실험 후보다 (아래).

## 6. 다음 실험 제안 (실행하지 않음)

- **Per-round CUDA graph policy runtime:** W별 graph를 재사용하고 decision을 device-side로 옮긴다. 그 뒤 Huginn T1p / T7과 Ouro / Dory T4m / T1m_0.01의 실제 latency를 다시 잰다. 추정으로는 Huginn ~10% 이득이다 (`policy_v1_system.md` §2).
- **Batch-heterogeneous action:** 지금은 batch max를 공유한다. Token별 action으로 바꾸고 B16에서 효과를 본다.
- **더 큰 cal (≥32 docs)과 tail 제약을 포함한 선택 규칙:** 예를 들어 positive ΔNLL upper CI ≤ static.
- **Multi-step O-reachable oracle**과 own-cache O-menu.
