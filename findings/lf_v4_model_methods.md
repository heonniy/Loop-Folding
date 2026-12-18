# LF V4 Phase 3 — 회복 특성에서 도출한 모델별 corrector와 stride (dev)

모든 수치는 dev 실측(48+48문서, N=256)입니다.
- 근거:
  - Phase 1 회복 측정: `findings/lf_v4_recovery_mechanism.md`
  - Phase 0 frontier: `analysis/lf_v4/p0_dev.json`
  - Phase 3 후보: `analysis/lf_v4/p3_dev.json`, fit: `analysis/lf_v4/p3_r2fit_*.json`
- Finalist는 이 결과로 정했고, test를 돌리기 전에 hash로 고정했다.
  - 파일: `configs/lf_v4/finalists/finalists.json`
  - sha256(models): `70a6b15691b54de976522dfedbacbdc45b2cf4b72be124bb9bb84afcb85d783c`

## Huginn — 회복률 ρ로 정하는 depth 축소, corrector는 선택 사항

- **회복 근거.** 입력 주입이 만드는 방향 무관 전역 수축이다(ρ≈0.73/loop, 방향 차이 ≤10%).
  - 방향을 구분하는 보정은 얻을 것이 적다.
  - 대신 "몇 loop을 돌릴지"가 품질을 결정한다.
- **Stride 규칙.**
  - Serial r loop의 KL은 loop당 0.67–0.73배로 감소한다. ρ와 일치한다.

    | r | 8 | 9 | 10 | 11 | 12 | 14 | 16 | 32 (seq) |
    |---|---|---|---|---|---|---|---|---|
    | KL nat | 2.36e-2 | 1.59e-2 | 1.10e-2 | 7.9e-3 | 5.8e-3 | 3.0e-3 | 2.6e-3 | 2.0e-3 |

  - 그러므로 목표 KL τ에 대해 r ≈ 8 + log(τ/KL₈)/log ρ로 정한다.
  - r ≥ 16에서는 last-map history 오차(seq와의 차이)가 지배하므로 더 늘려도 얻는 것이 없다.
- **Corrector.**
  - 수정한 `lxe`(마지막 loop의 실제 입력으로 KV 투영)는 r ≤ 12에서 KL을 8–12% 줄인다. 비용은 약 +0.5 ms(B1)이다.
  - r ≥ 14에서는 효과가 없다(r14 2.98e-3 → 3.09e-3).
  - V3 pfs(predictor와 secant)는 같은 지연의 r9/r10에 지배당한다. 그래서 baseline으로만 남겼다.
- **Finalist:**
  - r16: 품질 우선
  - r12+lxe: 균형
  - r10+lxe: 속도 우선
- **KV map:** last. Primary map 그대로다.

## Ouro — 방향 선택적 회복: trajectory 위의 state만 쓰고, 2 round로는 보존 불가

- **회복 근거.**
  - Trajectory 방향의 오차만 history attention이 줄인다(남은 loop 2개: 0.17, 1개: 0.42).
  - 무작위 방향(0.59–1.5)과 dominant 방향(0.83–0.90)은 남거나 커진다.
- **Direction-aware 시험(negative, 실측).** Round 1에서 알 수 있는 정보로 h3를 선형 예측했다.
  - 사용한 feature: secant d10, round-1 probe F_1(h0)/F_2(h0), 이전 token의 committed states.
  - Fit holdout에서 L2 잔차는 0.90–0.81배로 줄었다.
  - 그러나 dev KL은 크게 나빠졌다:

    | predictor | ouro14t KL nat |
    |---|---|
    | 0 (zero) | 0.15 |
    | Hc | 0.48 |
    | ALLc | 1.28 |
    | Tc | 5.1 |
    | ouro26t ALLc | 0.31 |

  - 원인: 예측이 F_3가 회복하지 못하는 off-trajectory 성분을 더한다. Tc는 이전 token의 p3가 다시 feature로 들어가 발산한다.
  - Terminal 외삽(h3→h4 계수 ≈ 0)과 round-2 결합(잔차 0.220→0.217)도 효과가 없다.
- **사용할 수 있는 근사.**
  - 실제 loop state를 그대로 쓰는 loop 건너뛰기 path뿐이다.
  - Primary map 0_1_3_3에서는 depth 2와 3이 같은 bank와 같은 가중치를 쓰므로 F_2 ≡ F_3다.
  - 따라서 `path:0,1,3`은 "공유 map에서 3 loop"이다.
- **2 round 결론(negative).**
  - 남은 loop 1개의 회복(0.42)은 마지막 두 loop를 대체하지 못한다.
  - 최선의 2 round(`path:0,3` 0.15, `1:1/3:1` 0.154)는 seq 4 round(1.15e-2)보다 13배 나쁘다.
  - "2 round로 4-loop 품질 보존"은 Ouro에서 **달성 불가**로 보고한다.
- **KV.** 오차는 공유 마지막 bank의 V(depth 3 lane의 stale 입력)에서 생기고 지속되지 않는다(Phase 1 §2).
  - 따라서 3/4 round finalist는 모든 depth를 실제 입력으로 평가하는 path만 쓴다. 이 경우 stale lane이 없다.
- **Finalist:**
  - seq(4 round, map 0_1_3_3): deployable full depth
  - path:0,1,3(3 round)
  - path:0,3(2 round, map 0_3_3_3): 2 round 대조
- **Baseline:** native depth 3/2, V2 s13_12+h2.

## Dory — 거의 멱등인 loop: 2 round로 4-loop 품질 보존

- **회복 근거.**
  - ρ≈0.06–0.16이다.
  - Layer마다 L2 normalization과 보간 갱신 h ← h + α(norm(·) − h)를 하는 구면 위의 상태 갱신이다.
  - Loop 1 이후 ‖h_k − h_4‖ ≤ 1.5%다.
- **Stride.**

  | | rounds | KL nat [CI] | KL sol [CI] |
  |---|---|---|---|
  | serial 2 loop (= w4k2, last map) | 2 | 4.3e-3 [3.8e-3, 4.8e-3] | 8.9e-3 [6.2e-3, 1.4e-2] |
  | seq | 4 | 4.0e-3 [2.6e-3, 6.5e-3] | 5.7e-3 [4.3e-3, 7.5e-3] |
  | 1 loop | 1 | 3.4e-2 | 9.0e-2 |

  - 2 loop와 seq는 CI가 겹친다. 1 loop는 부족하다.
- **Corrector.** 불필요하다. 선형 predictor는 아무것도 예측하지 못하고(잔차 1.00), approximate KV의 영향도 작다(aa 3.9e-3 vs ee 2.9e-3).
- **Finalist:** r2(serial 2 loop, last), seq.
- **Baseline:** native depth 2, V2 w4k2.
