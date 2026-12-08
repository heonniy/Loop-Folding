# CORROP-v3 V5 — fresh test, BF16, approximate-cache replay, H200 latency

Finalists, profiles, schedules and cascade thresholds frozen at 16:09:34 (`configs/corrop_v3_finalists.json`,
sha256 437e7a22…) on old cal + fresh policy, **before** any fresh-test job. Fresh test = 194 problems
(gsmsym 54 / mmlupro 70 / mmluprom 70; families disjoint from fit/cal/policy). Teacher-forced, FP32, exact prefix KV
unless stated. 95% CI = problem-group paired bootstrap (1000). Aggregates: `results/corrop_v3/V5/`.

## 1. Window rollouts (a0w{D}, constant init, K rounds)

Ouro (window 0:4, 1552 positions); ΔKL vs v2 `anchor_binned4_geom` (`win_*_test_vsanchor.json`):

| model | operator | K1 | K2 | K3 | rounds→1e-3 | ΔKL K2 vs v2 | ΔKL K3 vs v2 |
|---|---|---|---|---|---|---|---|
| Ouro14t | jac | 2.42 | 1.22 | 1.46 | 3.77 | | |
| | v2 anchor geom | 0.565 | 0.204 | 0.0146 | 2.83 | – | – |
| | `lin_u` | 0.612 | **0.0307** | 4.7e-3 | 2.84 | −0.173 [−0.203, −0.142] | −9.9e-3 [−0.012, −8.3e-3] |
| | `ret_b4_lin_urxp` | 0.617 | 0.0393 | **3.1e-3** | **2.76** | −0.165 [−0.193, −0.135] | −0.0115 [−0.013, −9.8e-3] |
| Ouro26t | jac | 2.36 | 1.75 | 1.94 | 3.50 | | |
| | v2 anchor geom | 0.763 | 0.107 | 9.96e-3 | 2.76 | – | – |
| | `lin_u` | 0.875 | **0.0238** | 2.9e-3 | 2.71 | −0.083 [−0.101, −0.067] | −7.1e-3 [−9.0e-3, −5.4e-3] |
| | `ret_b4_lin_urxp` | 1.11 | 0.0427 | **1.96e-3** | **2.67** | −0.064 [−0.084, −0.046] | −8.0e-3 [−0.010, −6.2e-3] |
| | `a_lin_urxp` (anchor experts) | 0.858 | 0.258 | 0.0777 | 2.87 | +0.151 [+0.10, +0.21] | +0.068 [+0.025, +0.12] |

- v3 선형·홀수 operator가 test에서 v2 대비 K2 KL 4.5–6.6배, K3 3–5배 낮음 (CI 모두 0 배제). V2 cal 결과가 재현됨.
- **anchor 전문가 operator (`a_lin_urxp`, `ret_a_lin_urxp`)는 Ouro26t에서 드문 폭주** (K3 mean 0.078 vs p90 0.011):
  anchor별로 쪼갠 적합은 데이터가 적은 전문가에서 과적합. 공유 계수 `lin_u` / 크기 구간 `ret_b4`가 안정.
- K1 (첫 라운드, 큰 d)에서는 v2 geom이 여전히 약간 낫다 (0.565 vs 0.61) — V1의 두 regime 그대로.

Huginn (window 0:32, 775 positions):

| operator | K2 | K4 | K8 | rounds→1e-3 | ΔKL K2 vs jac | ΔKL K8 vs jac |
|---|---|---|---|---|---|---|
| jac | 0.258 | 0.0557 | 8.43e-3 | 5.68 | – | – |
| v2 `binned4_geom` | 0.609 | 0.271 | 0.0768 | 7.51 | +0.351 [+0.30, +0.40] | +0.068 [+0.057, +0.081] |
| `rw_lin_urxp` | 0.252 | 0.0541 | 8.88e-3 | 5.64 | −6.5e-3 [−0.012, −8e-4] | +4.5e-4 [−4e-4, +1.5e-3] |
| `rw_lin_u` | 0.257 | 0.0553 | 8.41e-3 | 5.68 | −1.1e-3 [−1.7e-3, −5e-4] | −2e-5 [−1.5e-4, +1.2e-4] |
| `b4_lin_urxp` | 0.248 | 0.0578 | 8.41e-3 | 5.61 | −0.010 [−0.021, +6e-4] | −2e-5 [−1.2e-3, +8e-4] |

- v2 geom의 Huginn 발산 (K8 0.077)은 v3 선형 operator로 완전히 해소되지만, Jacobi 대비 이득은 K2에서 2–4%, K8에서 0.
  **Huginn에서 operator는 Jacobi와 통계적으로 구분되지 않는다** (V1: 관측 기저 상한 ≤ 23%).

Dory: `rw_lin_urxp` K3 ΔKL −8.6e-6 [−2.3e-5, −9e-7] — 유의하지만 무의미한 크기. Jacobi로 충분.

## 2. Schedule finalists (static, fresh test)

| model | rounds | item | evals | KL mean | KL p90 | mismatch |
|---|---|---|---|---|---|---|
| Ouro14t | 2 | `s13_11` ret_a_lin | 4 | 0.0221 | 0.057 | 4.7% |
| | 2 | `p02` (path) | 2 | 0.0252 | 0.066 | 5.0% |
| | 3 | **`s13_12` ret_a_lin** | 7 | **2.32e-3** | 6.7e-3 | 1.8% |
| | 3 | `s13_12` v2 anchor geom | 7 | 3.29e-3 | 8.5e-3 | 1.9% |
| | 3 | `s112` a_lin | 4 | 3.98e-3 | 0.011 | 2.3% |
| | 3 | `p013` = `s112` jac | 3 | 4.73e-3 | 0.013 | 2.3% |
| | 3 | `p023` = `s13_12` jac | 3 | 4.78e-3 | 0.012 | 1.8% |
| Ouro26t | 2 | `s13_11` ret_a_lin | 4 | 0.0117 | 0.032 | 2.8% |
| | 2 | `p02` | 2 | 0.0122 | 0.031 | 3.0% |
| | 3 | **`s13_12` ret_a_lin** | 7 | **1.49e-3** | 4.1e-3 | 1.0% |
| | 3 | `s112` a_lin | 4 | 1.73e-3 | 4.8e-3 | 1.3% |
| | 3 | `s13_12` v2 anchor geom | 7 | 2.01e-3 | 5.0e-3 | 1.1% |
| | 3 | `p013` = `s112` jac | 3 | 2.78e-3 | 7.9e-3 | 1.1% |
| Huginn | 8 | `E1` jac / rw_lin_urxp | 52 | 8.34e-3 / 8.27e-3 | 0.012 / 9.8e-3 | 2.2% |
| | 8 | `suf8` (path) | 8 | 8.43e-3 | 0.012 | 2.2% |
| | 10 | `suf10` | 10 | 3.26e-3 | 3.8e-3 | 1.2% |
| | 12 | `suf12` / `g12` | 12 | 1.58e-3 / 1.11e-3 | 1.2e-3 | 0.4% / 0.3% |
| | 14 | `E1ov` jac | 73 | 1.09e-3 | 3.9e-4 | 0.4% |
| | 16 | `suf16` | 16 | 8.17e-4 | 1.2e-4 | 0.3% |
| | 16 | `o8K2S4` jac | 120 | 2.85e-4 | 2.8e-4 | 0.1% |
| Dory | 2 | `p23` = `s31` jac | 2 | 3.24e-4 | 2.1e-4 | 0.2% |
| | 3 | `p023` | 3 | 3.05e-5 | 1.5e-5 | 0.06% |

Paired (사전 지정 비교, `policy_fresh_test.json`):

| 비교 | ΔKL (95% CI) |
|---|---|
| Ouro14t `s13_12` ret_a_lin − v2 anchor (같은 schedule) | −9.7e-4 [−1.36e-3, −6.2e-4] |
| Ouro26t 같은 비교 | −5.3e-4 [−7.9e-4, −3.0e-4] |
| Ouro14t `s13_12` ret_a_lin − `p023` (같은 3 rounds) | −2.45e-3 [−3.0e-3, −1.9e-3] |
| Ouro26t 같은 비교 | −3.10e-3 [−3.6e-3, −2.6e-3] |
| Ouro14t `s112` a_lin − `p013` (같은 3 rounds, evals 4 vs 3) | −7.5e-4 [−1.08e-3, −4.0e-4] |
| Ouro26t 같은 비교 | −1.05e-3 [−1.29e-3, −8.4e-4] |
| Huginn `suf8` − `E1` jac (8 vs 52 evals) | +9e-5 [−1.8e-4, +4.1e-4] |
| Huginn `E1` rw_lin_urxp − `E1` jac | −7e-5 [−1.8e-3, +1.4e-3] |
| Huginn `suf12` − `E1ov` jac (12 vs 14 rounds) | +4.9e-4 [+2.6e-4, +7.4e-4] |
| Huginn `suf16` − `E1ov` jac (16 vs 14 rounds) | −2.7e-4 [−5.4e-4, −8e-5] |
| Huginn `g8` (greedy) − `suf8` | −7e-6 [−3.6e-4, +2.9e-4] |
| Dory `p23` − `s31` jac | −3e-9 (동일) |

- **Ouro**: 3 rounds (native 4)에서 v3 operator가 같은 rounds의 최선 path 대비 KL을 0.49배 (14t) / 0.54배 (26t)로,
  v2 대비 0.70–0.74배로 낮춤. 2 rounds에서는 path와 거의 같다 (operator 이득 ≤ 12%).
- **Huginn**: `suf8` (8 evals) = `E1` (52 evals) — V3의 동치가 test에서 재현. operator는 이득 없음.
  test의 Huginn KL 평균은 policy split보다 2–4배 크고 heavy-tailed (mean > p90): 꼬리 위치 소수가 평균을 지배.
- **Dory**: 2-round path `p23`.

## 3. Confidence cascade (θ frozen on fresh policy)

| model | A > B | exit | rounds | KL | B 단독 (rounds, KL) |
|---|---|---|---|---|---|
| Ouro14t | `p0` > `s13_12` ret_a_lin (cont) | 0.29 | **2.41** | 2.56e-3 | 3, 2.32e-3 |
| Ouro14t | `p0` > `s112` a_lin (cont) | 0.34 | 2.33 | 5.04e-3 | 3, 3.98e-3 |
| Ouro26t | `p0` > `s13_12` ret_a_lin (cont) | 0.41 | **2.19** | 1.81e-3 | 3, 1.49e-3 |
| Ouro26t | `p0` > `s112` a_lin (cont) | 0.41 | 2.19 | 2.05e-3 | 3, 1.73e-3 |
| Huginn | `suf6` > `suf12` (restart) | 0.46 | 12.5 | 1.65e-3 | 12 (`suf12` 단독), 1.58e-3 |
| Huginn | `suf8` > `suf16` (restart) | 0.32 | 18.9 | 8.2e-4 | 16 (`suf16` 단독), 8.2e-4 |
| Dory | `p3` > `p123` (restart) | 0.37 | 2.89 | 1.02e-4 | 3, 9.8e-5 |

- frozen θ가 test에서 그대로 작동 (exit 비율 policy 0.25–0.35 → test 0.29–0.41, KL은 B의 1.1–1.2배).
  Ouro14t는 평균 2.41 rounds에서 `p023` (3 rounds)보다 KL 46% 낮음. 단 아래 §4의 approximate-cache 결과가 이를 뒤집는다.
- Huginn/Dory cascade는 static 단독보다 비싸고 같거나 나쁨 (restart 비용).

## 4. Approximate committed cache replay (AR-readiness 진단, `scripts/corrop_v3_replay.py`)

프롬프트는 native로 prefill (exact). 이후 frozen native 생성 토큰을 최대 128개 teacher-forced로 재생하면서 **각 item이
자기 근사 계산으로만 KV를 commit** (native / future / reference KV 사용 없음; path는 계산한 깊이만 KV 기록 — 고정 path는
건너뛴 깊이를 읽지 않음; W:K:S는 마지막 lane 평가가 그 깊이 KV를 확정 = 추가 호출 없음; cascade는 exit 시 건너뛴 깊이에
계산한 최심 깊이 KV를 복사). 대조 = 같은 토큰에서 exact native prefix 위의 같은 schedule (= §2의 측정 방식).
fresh test 앞 24문제 (Huginn 2차: 48문제), FP32. `results/corrop_v3/V5/replay_test.json`, `replay2_huginn_test.json`.

| model | item | rounds | KL exact-prefix | KL approx cache | 배율 | approx, k 64–128 | mismatch approx |
|---|---|---|---|---|---|---|---|
| Ouro14t | `s13_12` ret_a_lin | 3 | 2.93e-3 | **4.34e-3** | 1.48 | 5.5e-3 | 2.3% |
| | `s13_12` v2 anchor geom | 3 | 4.91e-3 | 6.41e-3 | 1.31 | 8.1e-3 | 2.5% |
| | `p023` | 3 | 4.56e-3 | 7.99e-3 | 1.75 | 1.05e-2 | 2.8% |
| | `p012` (= native depth 3, 자기 일관) | 3 | 1.07e-2 | 1.07e-2 | 1.00 | 1.28e-2 | 3.2% |
| | cascade `p0` > `s13_12` ret_a_lin | 2.44 | 3.21e-3 | **0.159** | 49.5 | 0.204 | 12.0% |
| Ouro26t | `s13_12` ret_a_lin | 3 | 1.69e-3 | **2.36e-3** | 1.40 | 2.7e-3 | 1.4% |
| | `p013` | 3 | 2.81e-3 | 3.69e-3 | 1.31 | 4.3e-3 | 1.8% |
| | `p012` | 3 | 4.22e-3 | 4.22e-3 | 1.00 | 4.7e-3 | 1.9% |
| | cascade | 2.26 | 2.07e-3 | **0.126** | 60.7 | 0.189 | 9.4% |
| Huginn | `suf8` | 8 | 5.75e-3 | 5.38e-2 | 9.4 | 6.2e-2 | 5.5% |
| | `E1` jac / rw_lin_urxp | 8 | 5.8e-3 | 3.5e-2 | 6.1 | 4.3e-2 | 4.6% |
| | `suf12` | 12 | 9.5e-4 | 1.40e-2 | 14.8 | 2.0e-2 | 2.7% |
| | `nat12` (첫 12 깊이) | 12 | 2.47e-2 | 2.80e-2 | 1.13 | 2.8e-2 | 4.4% |
| | `suf16` | 16 | 2.7e-4 | 4.47e-3 | 16.4 | 7.4e-3 | 1.4% |
| | `nat16` | 16 | 7.40e-3 | 8.52e-3 | 1.15 | 7.6e-3 | 2.5% |
| | `suf20` / `nat20` | 20 | 1.3e-4 / 2.5e-3 | 1.73e-3 / 2.92e-3 | 13 / 1.16 | **2.9e-3 / 2.4e-3** | 0.7% / 1.4% |
| | `suf24` / `nat24` | 24 | 8.4e-5 / 1.1e-3 | 1.02e-3 / 1.27e-3 | 12 / 1.15 | **1.7e-3 / 8.6e-4** | 0.4% / 1.1% |
| Dory | `p23` = `s31` jac | 2 | 9.9e-5 | 1.19e-3 | 12 | 2.1e-3 | 0.8% |
| | `p123` | 3 | 4.5e-5 | 5.8e-4 | 13 | 9.6e-4 | 0.6% |

(Huginn suf/nat 행은 48문제 2차 실행, suf8/E1은 24문제 1차 실행.)

- **exact-prefix 측정은 근사 schedule의 실제 품질을 과대평가한다.** 건너뛰거나 근사한 깊이의 KV가 이후 토큰에 누적되기
  때문 (approx/exact 배율 Ouro 1.3–1.75, Huginn suffix 9–16, Dory 12). 배율은 재생 거리 k와 함께 증가 (drift).
- **Ouro operator 이득은 살아남는다**: approx cache에서도 `s13_12` ret_a_lin이 같은 3 rounds의 최선 path보다 KL 0.54배
  (14t, vs `p023`) / 0.64배 (26t, vs `p013`), v2 anchor보다 0.68배 (14t). 자기 일관 native depth-3 (`p012`)와 비교하면 0.41 / 0.56배.
- **Ouro cascade는 approximate cache에서 붕괴** (KL ×50–60, mismatch 9–12%): exit한 토큰의 depth 1–3 KV를 depth-0 KV로
  채우면 이후 토큰의 깊은 loop가 오염된다. teacher-forced exact-prefix에서 보인 2.2–2.4 rounds 이득은 AR에서 그대로
  쓸 수 없다 — exit 토큰의 깊은 KV를 어떻게 채울지 (지연 재계산 비용 포함)가 선결 조건.
- **Huginn suffix path의 exact-prefix 우위 (같은 rounds에서 nat 대비 20–30배)는 대부분 사라진다.** approx cache에서 12–16
  rounds는 suffix가 아직 1.9–2.0배 낫지만, k 64–128 구간에서 20 rounds 이상은 **native-prefix (`nat r`)가 더 낫거나 같다**
  (suf24 1.7e-3 vs nat24 8.6e-4). native-prefix는 자기 일관 KV라 배율 1.15로 안정. 즉 Huginn의 "어느 깊이의 prefix KV를 읽는가"
  이득은 exact KV가 있을 때의 현상이고, 실제 decode에서는 drift로 상쇄된다. 128 토큰보다 긴 생성에서는 더 불리할 가능성.
- E1 (Jacobi lane이 모든 깊이 KV를 근사 기록) 도 6배 악화; operator (`rw_lin_urxp`)와 jac 차이 없음.
- Dory: approx cache로 KL 12배지만 절대값 ≤ 2e-3, mismatch ≤ 0.8% (BF16 floor 5e-4와 같은 자릿수).
- 한계: teacher-forced 토큰 (모델 자기 생성 경로 아님), 문제당 ≤128 토큰, 24–48문제, FP32.

## 5. BF16 parity and H200 latency

BF16 (fresh test 앞 100문제 × 4위치, 각 dtype의 native depth-D 기준, `bf16_parity_test.json`, 같은 위치 쌍):

| model | item | KL FP32 | KL BF16 | mismatch FP32 / BF16 |
|---|---|---|---|---|
| Ouro14t | `s13_12` ret_a_lin | 2.36e-3 | 2.56e-3 | 2.0% / 1.5% |
| | `p023` | 5.55e-3 | 6.01e-3 | 1.7% / 1.7% |
| Ouro26t | `s13_12` ret_a_lin | 1.22e-3 | 1.34e-3 | 0.7% / 1.5% |
| | `p013` | 2.21e-3 | 2.35e-3 | 0.2% / 0.7% |
| Huginn | `suf8` / `E1` jac | 1.11e-2 / 1.10e-2 | 1.12e-2 / 1.20e-2 | 2.8% / 2.8–3.3% |
| | `suf16` | 1.50e-3 | 1.88e-3 | 0.5% / 0.5% |
| Dory | `p23` | 1.26e-4 | 5.46e-4 | 0.0% / 0.7% |

- 순위와 operator 이득 (Ouro 0.43–0.57배 vs path)은 BF16에서 유지. BF16 자체 floor는 Dory에서 KL ≈ 5e-4 (FP32 1e-5–1e-4).
- 구현 차이 (기록): 품질 BF16은 window runner (후보 batch `cand_core`), 지연은 benchmark의 grouped engine 호출 (CUDA graph).
  같은 입력에서 grouped vs sequential 상태 상대오차 ≤ 2.6% (Ouro14t), 0.5% (Huginn), 1.8% (Dory) — BF16 GEMM batch-shape 반올림 차이.
  두 경로가 완전히 같은 코드는 아니므로 BF16 품질×지연 결합은 근사 비교다.

H200, BF16, 1 토큰 decode의 recurrent core만 (prelude/coda/head 제외), CUDA graph median, 128 step × 3 반복, 다른 job 없는 GPU
(`results/corrop_v3/V5/bench_*.json`, 요약 `bench_summary.json`). speedup = native depth D 순차 / item.

| model | item (rounds, evals) | KL test (FP32) | B1 ctx512 | B1 ctx2048 | B4 ctx2048 | B16 ctx2048 |
|---|---|---|---|---|---|---|
| Ouro14t (native 18.4 / 25.8 / 34.0 / 60.3 ms) | `p023` / `p013` path (3, 3) | 4.8e-3 / 4.7e-3 | 1.33× | 1.33× | 1.33× | 1.33× |
| | `s112` + ret kernel (3, 4) | 4.0e-3 (a_lin) | 1.26× | 1.25× | 1.23× | 1.08× |
| | `s13_12` + ret kernel (3, 7) | **2.3e-3** | 1.16× | 1.12× | 0.97× | 0.70× |
| | `w4K3` jac (3, 12) | 1.46 | 1.09× | 1.00× | 0.75× | 0.44× |
| Ouro26t (native 36.8 / 51.7 / 68.2 / 120.6 ms) | `p013` path (3, 3) | 2.8e-3 | 1.33× | 1.33× | 1.33× | 1.33× |
| | `s112` + ret kernel (3, 4) | 1.7e-3 (a_lin) | 1.27× | 1.26× | 1.24× | 1.09× |
| | `s13_12` + ret kernel (3, 7) | **1.5e-3** | 1.17× | 1.13× | 0.98× | 0.70× |
| Huginn (native 47.4 / 55.0 / 63.0 / 107.5 ms) | `suf8` path (8, 8) | 8.4e-3 | 4.00× | 3.99× | 3.97× | 4.00× |
| | `E1` jac (8, 52) | 8.3e-3 | 3.36× | 2.99× | 1.82× | 1.11× |
| | `E1` linb kernel (8, 52) | 8.3e-3 (rw_lin) | 2.64× | 2.47× | 1.60× | 1.02× |
| | `suf12` / `suf16` path | 1.6e-3 / 8.2e-4 | 2.67× / 2.00× | 2.66× / 1.99× | 2.65× / 1.99× | 2.67× / 2.00× |
| | `E1ov` jac (14, 73) | 1.1e-3 | 1.98× | 1.82× | 1.19× | 0.77× |
| Dory (native 24.9 / 32.2 / 33.8 / 37.1 ms) | `p23` path (2, 2) | 3.2e-4 | 2.00× | 2.00× | 2.00× | 2.00× |
| | `s31` jac (2, 4) | 3.2e-4 | 1.94× | 1.95× | 1.95× | 1.91× |

- **선택-깊이 path의 지연 이득은 정확히 D/|path|** (Ouro 3-path 1.33×, Huginn suf8/12/16 4.0/2.67/2.0×, Dory p23 2.0×) —
  batch·context와 무관 (순차 호출 수만 줄어듦).
- **W:K:S window는 lane을 batch로 묶어도 비용이 0이 아니다**: Ouro `s13_12` (3 rounds, 7 evals)는 B=1에서 1.12–1.19×,
  B=16에서 0.70–0.95× (native보다 느림). `s112` (4 evals)는 1.08–1.28×. Huginn `E1` (52 evals)는 B=1 3.0–3.4×이지만
  B=16 ctx 2048에서 1.0–1.1×. 같은 품질의 `suf8`은 모든 설정에서 4.0×.
- operator kernel 비용: Ouro는 jac 대비 1–7% (B=16 ctx512에서 최대), Huginn은 9–27% (lane 수가 많은 window의 기저 계산).
- 결론 (품질은 exact-prefix FP32 test 기준): Ouro에서 operator가 KL을 절반으로 낮추는 대가는 path 1.33× → `s13_12`
  1.12–1.17× (B=1) / `s112` 1.18–1.27× (KL 16% 감소). 큰 batch에서는 `s13_12`가 native보다 느려져 의미 없음.
