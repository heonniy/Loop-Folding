# corrop-v5 — Corrector / cache 최종 결정 (policy 단계 인계용)

이 문서는 사전 지정 규칙 (`docs/CORROP_V5_FINAL_CORRECTOR_H200.md` §6) 을 실제 결과에 적용한 결정 기록이다. 모든 수치는 `results/corrop_v5/` 의 JSON에서 왔다. 근거는 `findings/corrop_v5_ouro_cache.md` 와 `findings/corrop_v5_huginn_stability.md` 에 있다.

## 1. 결정 규칙 (사전 지정, cal에서 고르고 test에서 확인)

- 채택 조건: 같은 W/K/S · 같은 cache에서 jac 대비 paired KL ≥10% 감소, MM 악화 없음, CI 확인, 실제 비용 확인.
- 동등성: Δ ≤ max(0.001, 10% baseline) 이고 MM ≤ +0.5pp 이면 더 단순하고 overhead 없는 쪽 (Jacobi, A=0) 을 고른다.
- 특정 regime에서만 일관되게 이기면, 정적 gate (depth / m / round) 로 제한한 변형을 corrector family에 남긴다. 동적 W/K/S 선택은 하지 않는다.
- Ouro 보조 기준 (no-refresh): same-schedule full 대비 KL ≤1.2× · MM ≤+0.5pp 를 engineering guide로 쓴다. 다만 hard gate가 아니며, AR 품질과 E2E 비용으로 판단한다.

## 2. 모델별 결정

| 모델 | Corrector | 계수 / 적합 | 전파 | KV 정책 | terminal | fallback | 상태 |
|---|---|---|---|---|---|---|---|
| Ouro-1.4B-T / 2.6B-T | v3 `ret_a_lin_urxp` (관측 방향 선형 기저 + retraction) | v3 frozen profile (재적합 안 함; v5 no-refresh own-cache 재적합 pilot은 생략) | 전체 window, λ=1 | **full** (4 bank) | **stale (no refresh)** | same-schedule jac | **stable** |
| Huginn-0125 | **Jacobi (A=0)** | — | — | last (prompt full) | — | — | **stable (zero)** |
| ↳ 조건부 대안 | `v4:w5it1_off_T_c0.75~l0.25` (c0·d + c1·W_h·d) | off-policy Jacobi pair, T-normalized ridge, m-bin 2 × depth pool ±2, spectral cap 0.75 | damping λ=0.25 | last | — | jac | **conditional, 기본값 아님** |
| Dory | Jacobi (A=0) | — | — | full | — | — | stable (zero) |

### 2.1 Ouro

- 품질:
  - test에서 no-refresh full / `^K` full = 1.61 (14t), 1.46 (26t). 첫 loop 보호 + full KV에서 MM 2.3% / 0.8%.
  - first2+last는 1.8×, first+last는 2.9–3.4×로 열위다 (test, CI 1 제외). 공유 단독 손실 (`nat|fl`)이 대부분을 차지한다.
- terminal 보정:
  - 해석적 (sel/l0/sec/rid) 과 학습형 lkv 모두 이득이 없었다. lkv는 heldout vector 오차가 0.85–0.93으로 줄었는데도 closed-loop KL은 1.01–1.71×였다.
  - stale을 유지한다. 추가 backbone 호출은 0이다 (core calls/token: s13_12 = 3, `^K` = 4).
- AR 품질과 비용: AR 50 문제 / 모델에서 no-refresh full은 native 대비 14t +2pp, 26t −2pp (CI ±8–10pp) 이고, f2l / fl도 ±2pp 안이다. 길이 비율은 0.95–1.04다. 격리 BF16 step latency는 B1에서 native 대비 1.10–1.17× 빠르고 (`^K`는 0.87–0.90×), B4는 ctx 512에서 1.11–1.13×이지만 ctx 2048–4096에서 0.89–0.98×로 느리다. B16은 0.64–0.89×로 느리다. 추정 decode E2E (B1) 는 14t −6%, 26t −15%다. → 사전 기준 (replay KL은 진단, AR 품질 + E2E 판단) 으로 no-refresh full을 **stable**로 판정한다 (B1 · 작은 batch 조건). first+last / first2+last는 AR에서 구별되지 않았지만 replay KL 2–3.4× 열위이고, 물리 압축이 없어 메모리 이득도 아직 없다. 그래서 **조건부 (메모리 제약용, 물리 압축 구현 후 재검증)** 로 둔다.

### 2.2 Huginn

- on-policy 재적합 (H2a, 2 round) 은 v4 operator의 closed-loop 폭주 (w4K2 199×) 를 없앴다.
- 그러나 안정화 (cap ≤0.75 + damping 0.25) 후 남은 이득은 사실상 K/W ≥ 0.5 window의 KL −18~19% (test 100×4 유의) 뿐이다. 다른 window는 −1~8%이고, E1에서는 MM +0.8pp 경계 악화가 있다. 개선 window의 절대량 ~4.6e-4는 동등성 범위 안에 든다.
- 같은 window에서 측정한 step latency overhead (BF16 B1 ctx512):
  - w8K4: jac 31.3 → 39.3 ms (+25%)
  - E1: 15.9 → 19.1 ms (+20%)
- KL이 큰 window (3.8e-2 이상) 에서는 어떤 방법도 Jacobi보다 3% 넘게 낫지 않았다.
- → 사전 규칙에 따라 **Jacobi fallback**. 적합 변형은 profile (sha 고정) 과 함께 policy 단계의 선택 가능한 operator로 남긴다. 단 "작은 KL 영역에서만, B1 +12–25% 비용" 이라는 단서가 붙는다.
- Broyden (`bro_msec_0_m4`):
  - cal에서 가장 좋았다 (geo 0.885). test geo는 0.863이다.
  - 하지만 w4K2 1.00, w8K4 0.60 [0.40,1.06] 으로 CI가 1을 넘고, BF16 비용이 측정되지 않았다. 채택하지 않는다.
- Anderson (aa2/aa4/taa2), v2 prof, v3 rw, v3 s0.5, Picard: cal에서 모두 jac보다 나빴다 (geo 1.09–271). test로 올리지 않았다.
- AR: AR 20 문제 (w8K4, last KV) 에서 native 0.20, Broyden 0.20, jac 0.15, adapter 0.15이다. 모두 CI가 0을 포함한다. Huginn native 정확도가 낮아 (gsm 0.36, mmlu 0.18) AR의 판별력은 약하다. adapter가 jac보다 native와 동일한 출력을 조금 더 많이 냈다 (55% vs 45%).

### 2.3 Dory

- test sched (64 문제): v3 rw_lin_urxp가 geo 0.90이고 CI<1이다.
- 하지만 절대 KL이 2e-5 ~ 3e-4라 Δ ≪ 0.001 이다. replay (32 × 512) 에서도 6.66e-4 vs 6.78e-4 (0.98) 이다.
- → 동등성 규칙으로 Jacobi를 쓴다. v3 ret (8–12×), s0.5, pic은 발산한다.

## 3. 공통 operator 선택에 대한 정직한 기술

- 공통 형식은 A = λ·[α·d + 관측 방향 사상 (+ frozen adapter 항)], 같은 cal 절차, 실패 시 A=0 이다.
- 그러나 실제 선택은 모델별로 다르다. Ouro는 v3 ret (non-zero), Huginn과 Dory는 zero다. "하나의 보편 corrector가 모든 모델을 개선한다"는 주장은 하지 않는다.
- depth-skipping 우월성은 판단 기준이 아니다. 기록만 남긴다:
  - Ouro s13_12는 native보다 B1에서 빠르다 (§V5 timing).
  - Huginn suf16 (path) 은 KL이 다른 축이라 비교 대상이 아니다.
  - Jacobi constant-seed lane의 dead work 여부 (계획 §7 caveat) 는 v5에서 따로 측정하지 않았다. 시스템 측 질문으로 남긴다.

## 4. 미해결 / 한계

- Huginn test는 100×4 (계획 최소) 이고, 목표 200×8은 미실행이다. AR은 20 문제 pilot이다.
- Ouro AR은 50 문제이고 정확도 차이 CI가 넓다 (§AR). 동등성 증명이 아니다.
- 공유 KV의 물리 압축은 미구현이다. 메모리 이득은 논리 bank 수로만 보고했고, latency는 full과 동일하게 측정됐다.
- Broyden BF16 비용은 미측정이다.
