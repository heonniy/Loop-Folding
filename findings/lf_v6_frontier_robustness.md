# LF V6 — 같은 latency frontier와 robustness (test)

상태: 최종(2026-12-22). 품질은 동결 후 fresh test(96문서 × nat/sol, N=256)이다. latency는 exclusive H200(GPU 0–3) 측정이다. Bsz 1, 2, 4, 8, 16, 32 × ctx 512 / 2048 / 3328(Huginn) 또는 4096(Ouro, Dory).

자료:
- `analysis/lf_v6/frontier_test.json`, `frontier_test.txt`: `scripts/lf_v6_frontier.py --role test --aggs test`
- `results/lf_v6/bench/bench_{hmix,ouro14,ouro26,dory}.json`: timing
- `analysis/lf_v6/paired_test.json`: paired CI

## 1. 질문

V6 method 후보는 다음 두 조건을 모두 만족해야 한다.
- 같은 측정 latency에서 가장 강한 serial baseline(Huginn serial+lxe, Ouro depth path와 full KV, Dory r2/r3/seq)보다 낮은 KL을 낸다.
- 이 우위가 batch, context, 패널과 무관하게 유지된다.

## 2. 근거

V5에서 lane 방법은 dev와 일부 B에서는 이겼지만 B1에서 frontier 밖이었다. 그래서 V6는 모든 B × ctx 칸에서 확인한다. 판정 규칙(계획 §frontier)은 다음과 같다.
- (a) 측정점만으로 Pareto 집합을 구한다.
- (b) serial 측정점 사이를 log-KL 선형으로 보간해, 방법의 latency에서 serial KL을 얻는다. 보간값은 따로 표시한다.
- (c) ratio = KL_method / KL_serial@같은 ms를 계산한다.

## 3. 통제

- **serial 가족**
  - Huginn: r{R}+lxe, R = 6, 8, 10, 12의 test 품질. r7/r9는 test 품질이 없어서 보간 격자가 dev보다 성기다.
  - Ouro: path03 → path013 → fullt.
  - Dory: r2 → r3 → seq.
- **mix의 latency:** mix{R} timing을 동결 schedule mixw{R}에 쓴다. mw는 실행량을 바꾸지 않는다. mix와 serial의 측정 latency 차이는 0.5% 이내이다.
- **seq와 fullt:** Ouro seq(P3 map)와 fullt(full KV)의 latency 차이는 ≤0.3%이다. 표에서 seq가 가끔 Pareto로 표시되는 것은 이 측정 잡음 때문이다. fullt가 KL 11–15배 낮다.

## 4. 결과

### 4.1 Huginn: KL ratio vs serial+lxe@같은 ms, 모든 B × ctx 칸의 범위 (test)

| 방법 | nat | sol | Pareto 칸 |
|---|---|---|---|
| mix6 (mw .5) | 0.836–0.849 | 0.772–0.783 | 전부 |
| **mix8 (mw .5)** | **0.828–0.878** | **0.828–0.875** | 18칸 중 17 |
| mix10 (mw .5) | 0.922–0.956 | 1.023–1.052 | nat 전부, sol 일부 |
| mix12 (mw .6) | 0.988–1.010 | 0.982–0.997 | 대부분(serial과 동률) |
| l2qx8 (V5) | 0.846–1.110 | 0.816–1.054 | B에 따라 다름 |
| l2mx8 (V6 3-lane) | 0.892–1.207 | 0.862–1.146 | B에 따라 다름 |

lane 방법의 B별 ratio(ctx 범위):

| B | l2qx8 nat | l2qx8 sol | l2mx8 nat | l2mx8 sol |
|---|---|---|---|---|
| 1 | 1.057–1.110 | 1.006–1.054 | 1.076–1.110 | 1.028–1.059 |
| 2 | 0.879–0.938 | 0.846–0.899 | 0.914–0.941 | 0.882–0.907 |
| 4 | 0.914–1.010 | 0.877–0.964 | 0.897–0.963 | 0.866–0.927 |
| 8 | 0.957–0.987 | 0.916–0.944 | 0.928–0.970 | 0.894–0.933 |
| 16 | 0.846–0.853 | 0.816–0.822 | 0.892–0.942 | 0.862–0.907 |
| 32 | 0.924–1.029 | 0.886–0.981 | 0.990–1.207 | 0.951–1.146 |

- **mix8은 모든 B(1–32), ctx(512–3328), 두 패널에서 serial+lxe보다 12–17% 낮다.** ratio의 칸 간 폭은 5%뿐이다. 비용이 serial과 같으므로 B와 무관하다.
- **lane 방법은 B에 민감하다.**
  - B1에서는 추가 lane 비용(+6%)이 KL 이득보다 커서 frontier 밖이다.
  - B2–16에서는 mix8과 비슷하거나 낫다(l2qx8 B16 0.82–0.85).
  - B32 ctx512에서는 l2mx8이 1.21까지 나빠진다.
- 절대 speedup: mix8은 native 대비 B1 ctx2048에서 4.3×(13.87 vs 59.10 ms), B8에서 4.7×이다. native는 B16 ctx3328과 B32에서 OOM이다.

### 4.2 Ouro: 측정 Pareto 집합 (test, nat; sol도 같은 순서)

- 모든 B × ctx 칸에서 Pareto 집합은 {path03, path013, fullt, native}이다. 2.6B B32 ctx4096은 4-loop가 OOM이라 path03만 남는다.
- V2 s13_12(ret)는 모든 칸에서 Pareto 밖이다.
  - latency는 path013의 1.65–1.66배이다. 예: 14t B1 ctx2048에서 19.85 vs 11.94 ms.
  - KL은 path013과 같거나 높다(`lf_v6_ouro_corrector.md` §8).
- V5 2-round `c`는 test에서 다시 재지 않았다(dev에서 지배됨, 학습 gate 실패).
- fullt는 native 대비 1.4B에서 1.62×(B1)–3.69×(B32), 2.6B에서 1.75×(B1)–3.71×(B32) 빠르다(ctx2048). KL은 7.2e-4 / 7.5e-4(nat)이다.

### 4.3 Dory (test)

- serial 3점이 그대로 Pareto이다. 예: B1 ctx2048, nat.
  - r2: 19.16 ms, KL 5.86e-3
  - r3: 25.26 ms, KL 4.46e-3
  - seq: 31.38 ms, KL 4.39e-3
  - native: 36.76 ms
- r3는 seq와 KL이 거의 같고(1.5% 차이) 20% 빠르다. V6에서 Dory용 새 방법은 시험하지 않았다(계획 범위 밖).

### 4.4 다른 robustness 축

- **long 패널(prompt 2048, 24문서, dev만):** mix/ser = R6 0.813, R8 0.844, R10 0.854, R12 0.930 [0.860, 0.997]. 짧은 패널과 같거나 더 좋다. 이 24문서는 dev에서 이미 썼으므로 test로 세지 않는다.
- **dev → test 이동**
  - Huginn mix R6–8: dev 0.82–0.87 → test 0.83–0.85(nat), dev 0.74–0.76 → test 0.77–0.85(sol).
  - R10 sol만 dev 0.80 → test 1.04로 바뀌었다.
  - Ouro path 순서와 ret 효과는 그대로이다.

## 5. 해석

1. **mix가 robust한 이유는 비용 구조이다.** mix는 실행하는 work를 바꾸지 않고 시작점만 바꾼다. 그래서 batch에 따른 latency 비율이 serial과 같고, 품질 이득이 모든 B에 그대로 옮겨진다. lane 방법은 lane 수만큼 live slot이 늘어나서, 그 상대 비용이 B와 kernel 효율에 따라 달라진다.
2. **mix 이득은 R이 작을수록 크다.** 이것은 시작점 오차가 최종 오차에서 차지하는 몫(ρ^R)과 맞는다. 공격적인 stride(작은 R)일수록 mix의 가치가 크다.
3. **Ouro의 frontier는 "몇 개의 loop를 정확히 실행하는가"로 결정된다.** loop를 근사하거나 겹치는 방법(ret window, 2-round)은 같은 latency에서 정확한 loop subset을 넘지 못한다. 방향 corrector의 31–49% 이득도 window 구조의 추가 live slot 비용을 넘지 못한다.

## 6. Method 함의

- **Huginn:** mix + lxe(R6–10)를 기본 실행기로 쓴다.
  - R≥12에서는 serial과 같으므로 어느 쪽이든 된다.
  - B2–16처럼 여유 slot이 있으면 l2qx8 / l2mx8이 추가 이득을 줄 수 있다. 다만 B1과 B32에서는 지므로 B에 따라 정책을 나누어야 한다. 이 정책은 동결하지 않았다.
- **Ouro:** latency 예산에 따라 path03 / path013 / fullt(full KV)를 고른다. 2-round와 window corrector는 쓰지 않는다.
- **Dory:** r3가 seq를 대체할 수 있다(test에서 KL +1.5%, latency −20%).

## 7. 미해결

- B별 lane/mix 전환 정책은 측정만 했고 동결·test하지 않았다.
- free-running AR(생성 품질)과 task metric은 이번 범위 밖이다(별도 승인 필요).
- Huginn r14 / r16 timing은 측정하지 않았다. R≥14 frontier는 test 품질만 있다.
- long 패널은 dev만 있다(fresh long 문서 없음).
