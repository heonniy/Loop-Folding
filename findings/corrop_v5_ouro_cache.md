# corrop-v5 O1/O2 — Ouro: First-loop KV 보호 + 근사 Last KV (no-refresh)

## 0. 설정과 표기

- 모델: Ouro-1.4B-Thinking (`ouro14t`), Ouro-2.6B-Thinking (`ouro26t`). D=4, BF16 backbone. replay는 FP32 / TF32 off.
- Operator: 모든 Ouro arm은 v3 `ret_a_lin_urxp` (v3 frozen profile, 재적합 없음)를 쓴다. 비교용으로 같은 schedule Jacobi (`jac`) 를 같이 돌렸다.
- Schedule (`W:K` 형태, 사람 표기로 loop 1..4):
  - `s13_12 = 1:1/3:2`: 첫 loop W1/K1 순차, 나머지 3 loop W3/K2. 3 round, 7 F eval. **primary no-refresh 후보.**
  - `s13_12K = 1:1/3:2^K`: 위 + 최종 KV refresh (`^K`, F 1회 추가 = 4 round, 8 eval). quality 상한 control. 주 배포 경로가 아니다.
  - `s112 = 1:1/1:1/2:1`, `t121 = 1:1/2:1/1:1` (terminal 보호), `w4K2`, `w4K3` (sanity).
- KV bank 정책 (decode 토큰만 공유, prompt는 full, current-token K/V는 항상 lane 자신의 것):

| 정책 | bank map (loop 0..3이 읽는 bank) | 논리 bank 수 (D·L 대비) |
|---|---|---|
| `full` | 0,1,2,3 | 4/4 |
| `fl` (first+last) | 0,3,3,3 | 2/4 |
| `f2l` (first2+last) | 0,1,3,3 | 3/4 |
| `fpl` (first+penult+last) | 0,2,2,3 | 3/4 |
| `ptd` (진단: terminal이 penultimate를 읽음) | 0,1,2,2 | 3/4 |
| `last` (약한 control) | 3,3,3,3 | 1/4 |

- 물리 메모리: 공유는 현재 **full tensor 위 copy**로 구현된다 (`V5.share_copies`). 압축 할당은 구현하지 않았다. 표의 bank 수는 논리 값이고, 측정한 HBM은 정책과 무관하다.
- 지표: own-cache replay (고정 native greedy token stream 위에서 각 row가 자기가 만든 KV를 다음 토큰에 씀). 기준은 같은 prefix의 native full 분포.
  - `KL` = per-token KL(native‖row), `MM` = top-1 mismatch.
  - `KLpol` = 같은 정책으로 native 순차 실행한 분포 대비 KL. 공유 자체 손실과 근사 손실을 분리한다.
  - `KLexact` = exact-mapped prefix (`^K`와 같은 prefix 조건) 기준.
  - `nat|<pol>` = native 순차 실행 + 정책 공유만 적용. 공유 단독 손실이다.
  - `Kterm` = terminal bank K 상대오차 (oracle 진단, 배포에서 쓰지 않음).
- 비교 CI: 문제 단위 그룹 bootstrap (dev 500–1000 resample, test 1000).

## 1. O1 dev pilot — bank map 비교 (dev split, 8 문제 × 128 토큰; `results/corrop_v5/O1/o1_pilot_ouro14t_dev.{json,txt}`)

Ouro14t, v3 ret, no-refresh `s13_12`:

| 정책 | KL | MM | vs `full` (ratio [95% CI]) | dMM |
|---|---|---|---|---|
| full | 4.33e-3 | 2.1% | — | — |
| ptd | 5.83e-3 | 2.5% | 1.35 [1.25,1.42] | +0.4pp (ns) |
| f2l | 6.12e-3 | 2.0% | 1.41 [1.28,1.62] | −0.2pp (ns) |
| fpl | 7.09e-3 | 2.3% | 1.64 [1.43,1.83] | +0.2pp (ns) |
| fl | 8.72e-3 | 2.3% | 2.02 [1.82,2.30] | +0.2pp (ns) |
| last | 1.87e-1 | 8.4% | 43.2 [35.8,53.3] | +6.3pp |

- 같은 schedule `^K` full: 3.33e-3. no-refresh full / `^K` full = 1.30. 같은 schedule Jacobi full: 6.08e-3 (v3 ret 대비 1.40×).
- 공유 단독 손실 (`nat|`): f2l 1.88e-3, fl 8.32e-3 (native full 대비). fl의 no-refresh 손실 대부분은 공유 자체에서 온다.
- `^K` 아래에서도 순서가 같다: f2l 1.71×, fpl 1.92×, fl 3.25×, last 57×.
- `w4K2`/`w4K3` (첫 loop 미보호)는 정책과 무관하게 7e-2 / 1e-2 수준이다. 첫 loop 보호가 품질을 크게 좌우한다는 v4 결과를 재확인했다.

Ouro26t (`results/corrop_v5/O1/o1_pilot_ouro26t_dev.txt`). full/fl은 8 문제, f2l/fpl/ptd는 2 문제 (OOM 분할 후 축소, RUN_STATUS 참조):

| 정책 | s13_12 KL | vs full | `^K` vs full |
|---|---|---|---|
| full | 2.57e-3 | — | (`^K` full 1.92e-3) |
| f2l | 4.41e-3 | 1.28 [1.28,1.29] | 1.81 |
| fpl | 5.20e-3 | 1.51 | 1.88 |
| fl | 5.72e-3 | 2.51 [2.25,2.80] | 3.15 |

**O1 결론.** 모든 schedule에서 `full`이 가장 좋다. first2+last가 공유 중 가장 덜 나쁘다 (+28~41%, MM 차이는 유의하지 않음). first+last는 KL 2~2.5×다. last-only는 쓸 수 없다. 사용자 가설 "first 보호 + last 공유"는 품질 면에서 full을 대체하지 못한다. 대신 메모리 절반을 쓰는 trade-off 지점으로 AR에서 확인했다 (§4).

## 2. O2 — 추가 full refresh 없는 terminal KV 근사

목표는 이미 계산된 terminal bank를 그대로 쓰거나, 싼 보정만으로 개선하는 것이다.

### 2.1 해석적 후보 (dev 16/10 문제 × 128; `results/corrop_v5/O2/o2_analytic_ouro*_dev.txt`)

| 후보 | 내용 | Ouro14t s13_12 full | Ouro26t s13_12 full | 판정 |
|---|---|---|---|---|
| stale | 마지막 eval의 K/V 그대로 | 4.52e-3 | 2.32e-3 | 기준 |
| `sel` | round 간 이미 계산한 terminal K/V 중 committed 입력에 가까운 것 선택 | 1.00× | 1.000× | 항상 stale과 같은 bank 선택 → 무효 |
| `l0` | layer0만 x_new로 norm + K/V projection 재계산 (RoPE 포함) | 1.00× | 1.001× | layer0 보정은 출력에 영향 없음 |
| `sec` | 이전 round secant로 ΔKV 선형 외삽 (scalar/층) | 1.01× | 1.018× | w4K2에서 1.2~1.3× 악화 |
| `rid` | ridge 계수로 ΔKV 외삽 | 16× | 24× | 과보정, 폐기 |

- smoke 진단: stale terminal K 오차 ≈ 5.6%. 층별 회귀계수 β_l = 1, .33, .14, …, .02로 층이 깊어질수록 급격히 감소한다. 입력 보정이 깊은 층 K/V로 선형 전달되지 않는다.
- fl 정책에서 `sec`는 0.98–0.99× (무의미)였고, w4K2 fl에서는 14t 2.6×로 악화됐다.

### 2.2 학습형 low-rank 층별 사상 `lkv` (fit split 32 문제 × 192 offline oracle dump; `results/corrop_v5/O2/lkv_fit_*.json`)

- 입력: Δx = x_new − x_old (terminal lane 입력 보정). 출력: 층별 ΔK, ΔV. rank r=16/32/64 ridge. RoPE는 같은 위치로 적용한다.
- heldout 상대오차 (1 = 보정 없음과 같음): Ouro14t 전체 0.93 (layer 0–9 0.49–0.95, 깊은 층 ≥1). 그래서 layer 0–9만 쓰는 masked profile `ouro14t_lkvm.pt`를 만들었다. Ouro26t 전체 0.847 (layer0 0.26, 마지막 0.82).
- 측정 overhead: 층당 rank-r einsum + RoPE이고, backbone 호출은 추가하지 않는다 (benchmark는 V5 timing 참조).
- 결과 (dev 8 문제 × 128, own-cache; `o2_lkv_ouro*_dev.txt`):

| 모델 / schedule / 정책 | lkv16 vs stale | dMM |
|---|---|---|
| 14t s13_12 full | 1.01 [0.97,1.05] | −0.1pp |
| 14t s13_12 fl | 1.15 [1.09,1.23] | +0.8pp |
| 14t s112 full | 1.04 [1.02,1.06] | 0 |
| 14t w4K2 full | 0.97 (ns) | |
| 26t s13_12 full | 1.08 [1.02,1.13] | −0.1pp |
| 26t w4K2 full | 1.71 [1.40,2.03] | +2.3pp |

**O2 결론.** 싼 terminal KV 보정 중 heldout vector 오차를 줄인 것 (lkv)도 closed-loop KL은 개선하지 못했고, 대부분 악화시켰다. 예정대로 pilot 후 중단하고 **stale terminal bank (보정 없음)** 을 유지한다. `^K`가 남긴 headroom (no-refresh / `^K` ≈ 1.3)은 cache-only 보정으로 회수되지 않았다.

## 3. 독립 test 확인 (test split, 24 문제 × 256 토큰, 6144 토큰/cell; `results/corrop_v5/V5/ouro_test_*.{json,txt}`)

| 모델 | 정책 | s13_12 KL | MM | vs full | `^K` 같은 정책 KL | `nat|` 공유 단독 |
|---|---|---|---|---|---|---|
| 14t | full | 5.49e-3 | 2.3% | — | 3.42e-3 | 0 |
| 14t | f2l | 9.79e-3 | 3.1% | 1.78 [1.66,1.91], +0.8pp | 7.50e-3 | 3.67e-3 |
| 14t | fl | 1.61e-2 | 4.1% | 2.94 [2.64,3.23], +1.9pp | 2.12e-2 | 1.99e-2 |
| 26t | full | 2.28e-3 | 0.8% | — | 1.56e-3 | 0 |
| 26t | f2l | 4.01e-3 | 1.1% | 1.76 [1.56,1.98], +0.2pp (ns) | 2.85e-3 | 7.8e-4 |
| 26t | fl | 7.61e-3 | 1.6% | 3.35 [2.69,4.04], +0.7pp | 7.17e-3 | 5.11e-3 |

- no-refresh full / `^K` full: 14t 1.61, 26t 1.46. v4 결과 (1.59/1.60)와 같은 수준이다.
- fl에서는 no-refresh가 `^K`보다 오히려 낫거나 비슷하다 (14t 1.61e-2 vs 2.12e-2). 공유 손실이 지배하는 정책에서는 terminal refresh가 도움이 되지 않는다.
- dev 대비 test에서 공유 penalty가 더 크다 (14t fl 2.0→2.9×). 공유 정책은 문제 분포에 민감하다.

## 4. Free-running AR (사용자 승인된 bounded pilot; AR split, max_new 2048, greedy; `results/corrop_v5/V5/ar_ouro.{json,txt}`)

AR split 50 문제 / 모델 (gsm8ktr 25 + mmluprox 25; 1단계 20 + 2단계 30, 같은 arm 고정). greedy, max_new 2048, 모든 arm이 같은 cap과 채점을 쓴다. 모든 arm은 v3 ret + s13_12 이고 KV 정책만 다르다. `^K`는 quality control이다. TPOT은 격리 GPU B1 ctx2048 측정값이고, 추정 decode E2E = TPOT × 평균 생성 길이 (prefill 제외) 다. 전체 표: `results/corrop_v5/V5/ar_tables.md`.

| 모델 · arm | 정확도 (gsm / mmlu) | Δ vs native [95% CI] | flip −/+ | 같은 답 | 길이 평균 / 중앙 | len ratio | 2048 cap | core calls/tok | TPOT ms | 추정 E2E s/문제 |
|---|---|---|---|---|---|---|---|---|---|---|
| 14t · native | 0.72 (0.88 / 0.56) | — | — | — | 1017 / 652 | 1.00 | 24% | 4 | 25.8 | 26.3 |
| 14t · full (no-refresh) | 0.74 (0.92 / 0.56) | +0.02 [−0.04, +0.08] | −1/+2 | 86% | 1056 / 748 | 1.04 | 28% | 7 (3 seq.) | 23.3 | 24.6 |
| 14t · f2l | 0.70 (0.92 / 0.48) | −0.02 [−0.10, +0.04] | −2/+1 | 84% | 1040 / 715 | 1.02 | 26% | 7 | 23.3 | 24.2 |
| 14t · fl | 0.72 (0.88 / 0.56) | 0.00 [−0.08, +0.08] | −2/+2 | 84% | 1014 / 687 | 1.00 | 26% | 7 | 23.3 | 23.6 |
| 14t · `^K` | 0.68 (0.84 / 0.52) | −0.04 [−0.14, +0.04] | −4/+2 | 78% | 1059 / 700 | 1.04 | 28% | 8 (4 seq.) | 29.7 | 31.5 |
| 26t · native | 0.74 (0.92 / 0.56) | — | — | — | 976 / 687 | 1.00 | 16% | 4 | 51.6 | 50.4 |
| 26t · full (no-refresh) | 0.72 (0.96 / 0.48) | −0.02 [−0.10, +0.04] | −2/+1 | 82% | 937 / 653 | 0.96 | 20% | 7 (3 seq.) | 45.9 | 43.0 |
| 26t · f2l | 0.72 (0.92 / 0.52) | −0.02 [−0.10, +0.06] | −3/+2 | 82% | 929 / 650 | 0.95 | 10% | 7 | 45.9 | 42.6 |
| 26t · fl | 0.76 (0.96 / 0.56) | +0.02 [−0.04, +0.08] | −1/+2 | 82% | 951 / 660 | 0.97 | 16% | 7 | 45.9 | 43.7 |
| 26t · `^K` | 0.78 (0.96 / 0.60) | +0.04 [0.00, +0.10] | −0/+2 | 86% | 963 / 643 | 0.99 | 16% | 8 (4 seq.) | 58.7 | 56.5 |

- 모든 no-refresh arm (full / f2l / fl) 이 두 모델 모두에서 native 대비 정확도 ±2pp 안에 있다 (sign test p=1, CI는 ±8–10pp 폭). 계획의 "native 대비 ≤2pp point loss" 목표를 점추정으로는 만족한다. 다만 50 문제 pilot이라 동등성 증명은 아니다.
- **replay KL 순서 (full < f2l < fl, 2–3×) 가 AR 정확도에서는 보이지 않았다.** fl이 오히려 native와 같거나 높다. 50 문제로는 이 정도 KL 차이를 정확도로 분해할 수 없다.
- `^K`는 정확도가 일관되게 낫지 않았다 (14t −4pp, 26t +4pp). 그런데 B1 latency는 no-refresh보다 28% 느리다.
- 생성 길이는 native 대비 0.95–1.04로, 길어지는 drift는 없다. 2048 cap 비율도 native와 비슷하다 (14t 24–28%, 26t 10–20%).
- 추정 decode E2E (B1): no-refresh는 native 대비 14t −6% (fl −10%), 26t −15%. `^K`는 +12~20%다. B4 (ctx ≥2048) 와 B16에서는 step latency가 역전되므로 (§5) 이 E2E 이득은 B1 기준이다.
- 주의: 출력이 native와 완전히 같은 문제는 0% (26t f2l 2%) 다. 같은 최종 답 비율은 82–86%다. 정답 flip은 양방향으로 비슷하게 일어난다.


## 5. 비용 (H200 BF16, 격리 GPU; `results/corrop_v5/V5/bench_ouro*.json`)

격리 GPU 6, CUDA graph, decode step 1회 (prelude + body + coda + LM head + KV commit). ms median, 괄호 = native 대비 속도비. 전체 표: `results/corrop_v5/V5/timing_tables.md`.

| 모델 | B | ctx | native | s13_12 full (no-refresh) | s13_12 fl | s13_12 f2l | s13_12K (`^K`) | s112 |
|---|---|---|---|---|---|---|---|---|
| 14t | 1 | 512 | 18.5 | 16.2 (1.14×) | 16.2 | 16.2 | 20.7 (0.89×) | 14.8 (1.25×) |
| 14t | 1 | 2048 | 25.8 | 23.3 (1.11×) | 23.3 | 23.3 | 29.7 (0.87×) | 20.7 (1.25×) |
| 14t | 1 | 4096 | 36.0 | 32.6 (1.10×) | 32.6 | 32.6 | 41.6 (0.87×) | 28.8 (1.25×) |
| 14t | 4 | 2048 | 34.1 | 35.3 (0.97×) | 35.3 | 35.3 | 43.8 (0.78×) | 27.7 (1.23×) |
| 14t | 16 | 2048 | 60.3 | 86.7 (0.70×) | 86.7 | 86.7 | 101.7 (0.59×) | 55.7 (1.08×) |
| 26t | 1 | 512 | 36.8 | 31.5 (1.17×) | 31.6 | 31.5 | 40.7 (0.90×) | 29.1 (1.26×) |
| 26t | 1 | 2048 | 51.6 | 45.9 (1.12×) | 45.9 | 45.9 | 58.7 (0.88×) | 41.2 (1.25×) |
| 26t | 1 | 4096 | 71.7 | 64.6 (1.11×) | 64.6 | 64.6 | 82.5 (0.87×) | 57.4 (1.25×) |
| 26t | 4 | 2048 | 68.1 | 69.9 (0.98×) | 69.9 | 69.8 | 86.8 (0.78×) | 55.1 (1.24×) |
| 26t | 16 | 2048 | 120.5 | 172.4 (0.70×) | 172.6 | 172.5 | 202.5 (0.60×) | 111.0 (1.09×) |

- instrumentation:
  - core 호출 / 토큰: s13_12 = 3 (추가 backbone 호출 없음), `^K` = 4.
  - kernel parity (batched replica vs reference Method): 2e-8.
  - BF16 end-to-end body parity (batched vs per-depth 호출): 1.1e-2 (14t), 1.7e-2 (26t). BF16 noise 수준이다.
- **공유 정책 (fl / f2l) 의 latency는 full과 같다.** 공유가 full tensor 위 copy로 구현됐기 때문이다. 논리 KV (14t, 토큰 · 시퀀스당) 는 full 768 KB, first2_last 576 KB, first_last 384 KB이다 (ctx 2048이면 1.61 / 1.21 / 0.81 GB). 그러나 물리 할당은 줄지 않는다.
- no-refresh s13_12는 B1에서 native보다 10–17% 빠르다. `^K`는 B1에서 오히려 11–13% 느리다. batch가 커지면 lane batching 이득이 사라진다. B4는 ctx 512에서만 1.11–1.13×이고 ctx 2048–4096에서 0.89–0.98×다. B16은 0.64–0.89×로 native보다 느리다. policy 단계에서 batch 크기별 schedule 선택이 필요하다는 근거다.
- terminal 보정 lkv의 timing은 재지 않았다 (품질에서 기각).

## 6. 결정

- Ouro primary: **v3 `ret_a_lin_urxp` + `s13_12` + full KV + stale terminal (no refresh)**. 3 round / 7 eval이고, 추가 backbone 호출은 0이다 (instrumentation: core calls/token 3, `^K`는 4).
- first2+last는 논리 KV 3/4인 메모리 절감 대안이다 (KL 1.3~1.8×). first+last는 논리 KV 1/2이고 KL 2~3.4×다. AR 품질 결과는 §4에 있다. 물리 압축은 구현되지 않아 실제 메모리 이득은 아직 없다.
- `^K`는 quality 상한 control로만 남긴다 (배포 경로 아님, 4 round).
- terminal KV 보정 (sel/l0/sec/rid/lkv)은 모두 채택하지 않는다.
