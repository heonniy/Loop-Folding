# LF V6 — Ouro Approximate KV: exact 대 approximate KV에서의 회복과 corrector

상태: dev 결과(2026-12-22).
- O3: dev 16문서, N=128, bf16 own history.
- S0: dev 48문서.
- timing: exclusive H200.

## 1. 질문

Ouro에서 Approximate KV는 품질과 비용에 다음과 같이 들어온다.
- P3 map 0_1_3_3: loop 2가 loop 3의 이전 토큰 KV를 읽는다.
- 2-round executor: 자기 근사 상태로 KV를 만든다.

확인할 것은 세 가지이다.
1. 이 KV 오차는 K와 V 중 어디에 있고, 어느 layer에 있는가?
2. 오차가 corrector와 자기회복에 어떤 영향을 주는가?
3. 보정할 가치가 있는가?

## 2. 방법

**exact-conditional swap(`@kx=K|V|KV[:layers]`)**
- 같은 토큰, 같은 own history에서 같은 map의 순차 reference를 먼저 계산한다.
- 이번 토큰이 commit하는 bank의 K, V, 또는 둘 다를 그 reference 값으로 바꾼다.
- `@hx`는 최종 hidden을 reference 값으로 바꾼다.

**map 비교**
- full(fullt): loop마다 자기 bank를 가진다.
- P3(seq): loop 2와 3이 bank를 공유한다.

## 3. 결과

### 3.1 2-round `c`의 오차 분해 (O3, KL; c = 2-round, P3 map)

| arm | 1.4B nat | 1.4B sol | 2.6B nat | 2.6B sol |
|---|---|---|---|---|
| c | 0.156 | 2.92e-2 | 7.54e-2 | 2.20e-2 |
| c + 정확 K (cK) | 0.151 | 2.84e-2 | 7.34e-2 | 2.47e-2 |
| c + 정확 V (cV) | **0.108** | **2.42e-2** | **6.51e-2** | **1.91e-2** |
| c + 정확 KV (ckx) | 9.72e-2 | 1.93e-2 | 5.45e-2 | 1.49e-2 |
| c + 정확 hidden (chx) | 5.41e-2 | 1.57e-2 | 3.73e-2 | 1.12e-2 |
| c + 정확 hidden + KV (chk) | 1.24e-2 (= map floor) | 4.24e-3 | 9.91e-3 | 3.40e-3 |
| c, full map (fc) | 0.153 | 2.80e-2 | 7.29e-2 | 2.12e-2 |
| 3-round jac (j3) / + 정확 KV / + 정확 hidden | 4.16e-2 / 3.58e-2 / 1.85e-2 | 9.96e-3 / 8.59e-3 / 6.12e-3 | 3.16e-2 / 2.36e-2 / 1.71e-2 | 1.08e-2 / 8.76e-3 / 5.79e-3 |

- **V 비중:**
  - 1.4B nat에서는 KV 오차 이득(c → ckx, 0.059)의 81%를 V가 설명한다(c → cV, 0.048).
  - 1.4B sol 51%, 2.6B nat 49%이다.
  - 2.6B sol에서는 K만 바꾸면 오히려 나빠진다(2.20 → 2.47e-2). 2.6B에서 K와 V를 섞어 바꾸면 불일치가 생기는 것으로 보인다.
- **layer group(4등분, KV swap):**
  - 1.4B nat: g0(첫 1/4 layer) 0.133, g1 0.140, g2 0.140, g3 0.142.
  - 2.6B nat: g3 6.64e-2, g1 6.71e-2, g0 7.48e-2.
  - 한 group만으로는 전체의 40% 이하만 회수된다. 오차가 layer 전체에 퍼져 있어, "deep layer만" 또는 "first layer만" 보정하는 방식으로는 부족하다.
- **2-round에서 KV는 주 원인이 아니다.** hidden을 정확히 바꾸면(chx) KL이 1/3로 줄지만, KV를 정확히 바꾸면(ckx) 2/3만 남는다. 2-round의 주 손실은 최종 hidden의 정보 부족이다(`lf_v6_ouro_corrector.md`).

### 3.2 P3 map(공유 bank) 자체의 비용 (S0, dev 48, 4-loop 순차)

| | fullt (full KV) | seq (P3) | 비율 |
|---|---|---|---|
| 1.4B nat KL | 7.6e-4 | 1.12e-2 | 15× |
| 1.4B sol | 4.5e-4 | 5.5e-3 | 12× |
| 2.6B nat | 7.4e-4 | 1.06e-2 | 14× |
| 2.6B sol | 4.1e-4 | 3.4e-3 | 8× |
| B1 / B32 ms (1.4B, ctx 2048) | 15.92 / 32.45 | 15.90 / 32.42 | 같음 |
| KV 메모리 (1.4B, B1 ctx512) | 0.77 GB | 0.58 GB | 0.75× |

- 3-round(V2 s13_12 ret): P3 2.69e-2, full map(v2s13_12) 1.72e-2 (1.4B nat). sol은 8.9e-3 / 4.9e-3이다.
- V3(`findings/lf_v3_informative_probes.md`)는 zero-memory 선형 bank adapter로 P3 오차를 보정하려 했다. held-out V 상대오차는 0.536 → 0.494로만 줄었고, 순차 품질은 오히려 나빠졌다.

### 3.3 회복과 KV (O1, `lf_v6_ouro_direction_recovery.md`)

- 자기회복 이득은 history가 근사여도 정확할 때와 같다(d1 tan 0.13–0.14).
- 반대로 history가 없으면 모든 방향이 증폭된다(0.85–2.7).
- 근사 history의 K/V를 정확히 바꾸면 arm KL이 줄어든다: pa 0.148 → paV 0.106 → paKV 0.0945. 이 감소의 78%가 V에서 온다.

## 4. 해석

1. **Approximate KV 오차는 회복 메커니즘을 깨지 않는다.** 대신 최종 KL에 직접 더해진다. P3 map의 손실(4-loop 순차에서 14배 KL)은 loop 오차가 아니라, 이전 토큰의 loop-2 attention이 loop-3 K/V를 읽는 데서 생기는 직접 오차이다. 이 결론은 V3와 같다.
2. **오차의 주성분은 V이고, layer 전체에 분산되어 있다.** 가장 큰 단일 layer group도 전체 이득의 40% 이하만 회수한다. 따라서 일부 layer만 정확히 저장하거나 보정하는 방식으로는 비용 대비 이득이 작다.
3. **이 engine에서 P3 map은 시간을 줄이지 않는다.** latency는 loop 수(live slot)로 결정되고, bank 수와는 무관하다. 그래서 P3 map의 이득은 KV 메모리 25%뿐이고, 그 대가로 KL이 8–15배 커진다.

## 5. Method 함의

- **Ouro V6 기본값은 full KV(fullt)이다.** 두 가지 기본값이 다 바뀐다.
  - V2/V5의 P3 map 기본값을 바꾼다. 이 결정의 KL 이득이 4-loop 순차와 3-round 모두에서 가장 크다.
  - 3-round의 기본값을 path013에서 full KV path로 바꾼다. path013은 loop 2의 KV를 만들지 않으므로 map이 사실상 full이다.
- **KV 메모리가 제약인 배치(긴 ctx, 큰 B)에서만 approximate KV를 쓴다.** 그 경우 다음 순서로 고려한다.
  - (a) 정확한 V를 보존하고 K만 공유하는 split map. 근거는 oracle에서 V가 50–80%를 설명한다는 것이다. 메모리는 full의 87.5%이다. engine 변경이 필요하며 구현하지 않았다.
  - (b) loop 수를 줄이는 path013. 측정 frontier상에서 메모리와 시간을 같이 줄인다.
- Approximate KV corrector(선형 adapter, lxe류)는 Ouro에서 이득이 확인되지 않았다(V3). V6에서도 새로 이득을 보인 Ouro KV corrector는 없다.

## 6. 미해결

- split-KV map(V full, K shared)의 실제 품질. 여기서는 oracle(cV, paV)로만 상한을 확인했다.
- 2.6B sol에서 K만 바꾸면 나빠지는 현상의 원인.
