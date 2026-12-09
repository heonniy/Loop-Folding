# RESULTS — CORROP-v5: final corrector search & refresh-free cache validation (H200×8, 2026-12-09)

**출처 문서**

- 계획: `docs/CORROP_V5_FINAL_CORRECTOR_H200.md`.
- 상세 findings:
  - `findings/corrop_v5_ouro_cache.md` (O1/O2, Ouro test, AR, timing)
  - `findings/corrop_v5_huginn_stability.md` (H1/H2, Huginn test, AR)
  - `findings/corrop_v5_corrector_decision.md` (사전 지정 규칙 적용, 모델별 결정)
- 인계: `docs/CORROP_V5_POLICY_HANDOFF.md`. 실행 기록 / 비용: `RUN_STATUS_CORROP_V5.md`.
- 원자료 요약: `results/corrop_v5/{V0,O1,O2,H1,H2,V5}/`, `results/corrop_v5/ledger.json`, `configs/corrop_v5_actual_manifest.json`.

**데이터와 규칙**

- v2–v4 test는 모두 노출됐다. 그래서 새 family-group split을 test 동결 후 실행했다 (`configs/corrop_v5_splits/`). 데이터셋은 gsm8ktr, mmluprox다.
- 역할은 fit / cal / test / ar / dev다. finalist는 cal에서 고르고, test 실행 전에 동결했다 (`configs/corrop_v5_finalists.json`).
- 지표:
  - exact-prefix 1-step KL(native‖approx)과 top-1 mismatch (MM).
  - own-cache replay KL / MM.
  - free-running AR 정확도 · 길이.
  - 격리 GPU BF16 step latency.
- CI는 문제-그룹 paired bootstrap이다 (test 2000 resample).

## 1. Ouro: First-loop KV 보호 + 근사 Last KV (no-refresh)

- **설정.** v3 `ret_a_lin_urxp` (frozen) + `s13_12 = 1:1/3:2`: 첫 loop 순차 보호, 3 round / 7 F eval, 추가 backbone 호출 0. KV bank map을 full / f2l / fpl / ptd / fl / last 로 바꿔 비교했다.
- **O1 bank map (dev, 14t 8 문제 × 128).** vs full KL ratio:
  - ptd 1.35, f2l 1.41, fpl 1.64, fl 2.02, last 43 (MM은 last 외 ns).
  - 순서가 `^K`와 Jacobi 아래에서도 같다. 26t도 같다 (f2l 1.28, fl 2.51).
- **O2 terminal KV 근사 (추가 refresh 없음).** 모두 기각, stale 유지:
  - `sel` (round 간 선택) ≡ stale, `l0` (layer0 재투영) 1.00×, `sec` (secant 외삽) 1.0–2.6×, `rid` (ridge 외삽) 16–24×.
  - 학습형 층별 low-rank 사상 `lkv` (r16–64) 는 heldout vector 오차를 0.85–0.93으로 줄였다. 그러나 closed-loop KL은 1.01–1.71×로 개선되지 않았다.
- **독립 test replay (24 문제 × 256, own-cache).** s13_12 KL / MM:

| 모델 | full no-refresh | f2l | fl | `^K` full | full / `^K` |
|---|---|---|---|---|---|
| 14t | 5.49e-3 / 2.3% | 9.79e-3 (1.78×) / 3.1% | 1.61e-2 (2.94×) / 4.1% | 3.42e-3 / 1.8% | 1.61 |
| 26t | 2.28e-3 / 0.8% | 4.01e-3 (1.76×) / 1.1% | 7.61e-3 (3.35×) / 1.6% | 1.56e-3 / 0.6% | 1.46 |

- **AR (50 문제 / 모델, max_new 2048).** 정확도:

| 모델 | native | full no-refresh | f2l | fl | `^K` |
|---|---|---|---|---|---|
| 14t | 0.72 | 0.74 (+2) | 0.70 (−2) | 0.72 (0) | 0.68 (−4) |
| 26t | 0.74 | 0.72 (−2) | 0.72 (−2) | 0.76 (+2) | 0.78 (+4) |

  - 모든 CI가 0을 포함한다 (±8–10pp). 길이 비율 0.95–1.04이고, 2048 cap 비율은 native와 비슷하다.
  - replay KL의 2–3× 차이는 50 문제 AR 정확도에서 구별되지 않았다.
- **비용 (H200 BF16 격리, ms/step, B1 ctx2048).**
  - 14t: native 25.8, no-refresh 23.3 (1.11×), `^K` 29.7 (0.87×).
  - 26t: native 51.6, no-refresh 45.9 (1.12×), `^K` 58.7 (0.88×).
  - B4는 ctx 512에서 1.11–1.13×, ctx 2048–4096에서 0.89–0.98×다. B16은 0.64–0.89×다. batch와 context가 크면 native보다 느리다.
  - 공유 정책 latency는 full과 같다 (copy 구현, 물리 압축 없음).
  - 추정 decode E2E (B1): 14t −6%, 26t −15% vs native.
- **결론.** **full KV + stale terminal (no refresh)** 을 Ouro 기본으로 한다 (stable, 작은 batch 조건). first+last는 사용자 가설대로 AR 품질을 크게 해치지 않았다. 하지만 replay KL 2–3.4× 열위이고 물리 메모리 이득도 아직 없어, 메모리 제약용 조건부 대안으로 둔다. `^K`는 품질 control로만 남긴다.

## 2. Huginn: on-policy 재적합과 안정성

- **H1 실제 on-policy 진단.** 4 method × 8 window × 32×4 position에서 실제 적용 correction d와 T(x,d)=F(x+d)−F(x)를 수집했다 (method당 37.6k pair).
  - v4 Whd는 자기 궤적에서 vector 오차 0.843 (Jacobi 1.0) 으로 vector 수준에서는 낫다. 그런데 closed loop KL은 w4K2 199×, w8K4 162× 로 폭주했다.
  - 원인 1: 적합 계수 c1 ≈ 1.9–2.2 → operator 근사 spectral norm ~2.0, 즉 증폭기다.
  - 원인 2: Whd 궤적의 m (=‖d‖/‖x‖) 이 Jacobi의 두 배다 (0.82 vs 0.41). 공변량 이동이다.
- **H2a 재적합.**
  - on-policy heldout 오차: it1 0.807, DAgger it2 0.823 (누적 320k pair). 2차 수집으로 개선되지 않았다. vector 적합은 포화됐다.
- **H2b/c 안정화 · rollout screen (44 변형).**
  - spectral cap 0.5–0.75 + damping λ=0.25가 유일하게 안정했다.
  - 제한 전파 q2나 λ=1은 1.1–6× 악화됐다.
- **H2d cal tournament (16 method × 12 window × 32×4).** geo ratio vs jac:
  - bro 0.885, adapter off_c0.75~l0.25 0.961, v4 whd~l0.5 0.981, v3 rw 1.09
  - aa2/aa4/taa2 1.28–1.36, v2 1.37, v4 whd 2.77, s0.5 68, Picard 271
- **독립 test (100×4 = 386 position, finalist 동결 후).**
  - adapter `w5it1_off_T_c0.75~l0.25`: w4K2 **0.82 [0.75,0.92]**, w8K4 **0.81 [0.75,0.94]**, 이 window의 MM 변화 0. 나머지 window 0.92–0.99이고 KL 악화는 없다. 단 E1 MM +0.8pp [0,+1.8] (경계). geo 0.931.
  - DAgger it2 변형: 0.88\*/0.88\*, 모든 window ≤1.00, MM 변화 0.
  - Broyden: w4K2 1.00, w8K4 0.60 [0.40,1.06], x16 0.46\*. 편차가 크다.
  - v4 whd~l0.5: E1 MM +1.3pp (유의). x16 말고는 이득이 없다.
- **절대 크기와 비용.**
  - 개선된 regime의 jac KL은 ~2.5e-3이고 Δ ~4.6e-4로, 동등성 범위 (≤ max(0.001, 10%)) 안이다.
  - KL이 큰 window (3.8e-2 ~ 1.5e-1) 에서는 어떤 방법도 Jacobi보다 3% 넘게 낫지 않다.
  - adapter step latency (BF16): B1 +12–25%, B16 +5–6%.
- **AR pilot (20 문제, w8K4, last KV).** 정확도는 native 0.20, Broyden 0.20, jac 0.15, adapter 0.15. 모두 CI가 0을 포함한다. Huginn native 정확도 자체가 낮아 판별력이 약하다.
- 추정 decode E2E (B1 TPOT × 평균 길이): native 6.08 s, jac 4.56 s, adapter 4.92 s / 문제.
- **결론: 기본 Jacobi (A=0).** adapter 변형은 frozen 조건부 operator로 인계한다 (K/W ≥0.5 regime, 비용 +12–25%).

## 3. Dory (zero sanity)

- test sched (64 문제, 5 schedule): v3 rw_lin_urxp geo 0.90 (CI<1). 절대 KL 2e-5 ~ 3e-4 수준이라 Δ ≪ 0.001 이다.
- test replay (32 × 512): s13_12 jac 6.78e-4 vs rw 6.66e-4. w4K2 3.38e-3 vs 3.33e-3. scalar s0.5는 w4K2에서 발산했다 (6.4).
- → 동등성 규칙으로 **Jacobi (A=0), full KV**.
- 참고: Dory native ref는 대부분 2048 cap에 걸린다 (gsm8k 81%, mmlu 97%). 긴 출력 품질은 판단하지 않았다.

## 4. 공통 operator와 cache 결정

| 모델 | 기본 corrector | KV | terminal | fallback | 판정 |
|---|---|---|---|---|---|
| Ouro-1.4B-T / 2.6B-T | v3 ret_a_lin_urxp, s13_12 | full | stale, no refresh | jac | stable (B1–small batch) |
| Huginn-0125 | Jacobi (A=0) | last | — | — | stable (zero) |
| Huginn (조건부) | w5it1_off_T_c0.75~l0.25 (on-policy 진단 → off-policy 적합 + cap 0.75 + λ 0.25) | last | — | jac | conditional: K/W ≥0.5 regime, +12–25% B1 latency |
| Dory | Jacobi (A=0) | full | — | — | stable (zero) |

- 공통 형식은 A = λ·[관측 방향 사상 (+ frozen adapter 항)] + 실패 시 A=0이다. 실제 선택은 모델별로 다르다 (Ouro non-zero, Huginn · Dory zero). "보편 corrector가 모든 모델을 개선한다"는 주장은 하지 않는다.
- 결정 규칙 (≥10% paired KL 감소 + MM 무악화, 아니면 Δ ≤ max(0.001, 10%) 동등 시 단순한 쪽) 은 cal에서 정하고 test에서 확인했다. Huginn adapter는 ≥10% 조건을 일부 regime에서 만족했다. 그러나 절대 Δ가 동등성 범위 안이고 비용이 측정돼, 기본값이 아니라 조건부로 인계한다.
- depth-skipping 우월성은 기준이 아니다. 참고로 Ouro no-refresh는 B1에서 native보다 빠르고, Huginn E1/w8K4 jac는 B1에서 native보다 1.2–3.1× 빠르다.
- Policy 단계 interface (허용 action, online feature, 비용표, 품질 참조) 는 `docs/CORROP_V5_POLICY_HANDOFF.md`에 있다.

## 5. 한계

- Huginn test 100×4 (계획 최소; 목표 200×8 미실행), Huginn AR 20 문제, Ouro AR 50 문제. AR 차이는 모두 CI가 0을 포함한다. 동등성 증명이 아니다.
- KV 공유는 full tensor 위 copy다. 물리 압축은 미구현이고, 메모리 이득은 논리 bank 수로만 보고했다. 측정 latency는 full과 같다.
- 미실행:
  - Broyden BF16 비용 (replica 없음), lkv 보정 timing (품질에서 기각)
  - Huginn full-cache subset, JVP/FD 진단, low-rank sketch
  - FP64 KL spot audit
- Huginn timing은 ctx 4096 대신 4032로 쟀다 (native RoPE table 4096 = ctx + 64 decode slot 상한).
- Ouro O1 26t의 f2l/fpl/ptd는 2 문제다 (OOM 분할). 결론은 14t dev와 26t test에 기댄다.
