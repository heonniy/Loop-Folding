# LF V6 — Huginn Approximate KV (lxe) 분석과 개선

상태:
- H3: dev 16문서, N=128, bf16 own history. 완료.
- H4(lxe gain sweep, dev 48): 실행 중. 결과는 §3.2에 추가한다.

## 1. 질문

Huginn serial+lxe는 32-loop 중 앞 32−R loop를 건너뛰고 R loop만 실행한다. 이때 KV는 last map 하나에 마지막 loop 입력의 K/V를 저장한다. lxe는 그 K/V를 최종 상태 쪽으로 선형 보정한다.

V5까지 lxe는 "작지만 일관된" 이득을 보였다. V6에서는 다음을 확인한다.
- 남은 KV 오차는 얼마인가?
- 그 오차는 K와 V 중 어디, 어느 layer에 있는가?
- lxe를 더 개선할 수 있는가?

## 2. 방법

**exact-conditional swap**
- `@kx=K|V|KV[:layer]`: 같은 own history에서 같은 map의 32-loop reference를 계산한다. 이번 토큰이 commit하는 last bank의 K/V를 그 reference 값으로 바꾼다.
- `@hx`: 최종 hidden을 reference 값으로 바꾼다.
- `@hx@kx`(serhk): 둘 다 바꾼다. 결과는 map floor와 같다.

**lxe 정의**
- K/V += c_{l} · (P_l(x_final) − P_l(x_last_input)).
- P_l은 layer l의 K/V 사영이다.
- 계수는 lx_uni이며, depth와 무관하다.

| | layer 0 | layer 1 | layer 2 | layer 3 |
|---|---|---|---|---|
| K 계수 | 0.82 | 0.65 | 0.52 | 0.43 |
| V 계수 | 0.83 | 0.68 | 0.55 | 0.45 |

## 3. 결과 (H3, R=8, KL)

| arm | nat | sol |
|---|---|---|
| serial (lxe 없음) | 2.82e-2 | 1.99e-2 |
| serial + lxe | 2.46e-2 | 1.77e-2 |
| + 정확 K | 2.45e-2 | 1.75e-2 |
| + 정확 V | **2.05e-2** | **1.45e-2** |
| + 정확 KV (모든 layer) | 1.81e-2 | 1.22e-2 |
| + 정확 KV, layer 0만 / 1 / 2 / 3 | **2.27** / 2.31 / 2.66 / 2.59 e-2 | **1.48** / 1.68 / 1.84 / 1.67 e-2 |
| + 정확 hidden | 1.32e-2 | 9.52e-3 |
| + 정확 hidden + KV (map floor) | 2.81e-3 | 1.20e-3 |
| lane(l2q) / + lxe / + 정확 hidden / + 정확 KV | 2.33 / 2.13 / 1.06 / 1.52 e-2 | 1.63 / 1.46 / 0.87 / 0.96 e-2 |

- **lxe가 회수하는 몫:** serial → 정확 KV 이득 중 nat 36%(0.36/1.01), sol 29%(0.22/0.77).
- **V 비중:** 정확 KV 이득 중 V가 nat 76%, sol 70%이다. K는 37% / 31%이다(둘의 합이 1을 넘으므로 상호작용이 있다).
- **layer 0 비중:** layer 0 하나가 정확 KV 이득의 nat 54%, sol 66%를 설명한다.
- **R12:** ser 6.6e-3 → lxe 6.5e-3. 정확 KV 효과도 CI가 겹친다(dev 16).
- **hidden 대 KV:** 정확 hidden은 KV보다 이득이 크다(nat 2.82 → 1.32e-2). 그러나 hidden과 KV를 둘 다 정확히 해야 floor(2.8e-3)에 도달한다. 두 오차는 서로 증폭한다(hidden 오차 → 다음 토큰 KV 오차 → 다음 토큰 hidden 오차).

### 3.1 secant K/V 응답 보정 (H2, s0+pf lane, R8)

| arm | nat | sol |
|---|---|---|
| lane(aaL) | 1.98e-2 | 1.80e-2 |
| + secant(sec) | 1.94e-2 | 1.77e-2 |
| + secant + lxe 잔여 사영(secx) | 1.77e-2 | 1.58e-2 |
| + lxe만(l2qx8, S0) | 1.78e-2 | 1.58e-2 |

- lane이 실제로 낸 K/V 응답으로 secant 보정을 해도 lxe를 넘지 못한다. secx와 lxe가 같다.

## 4. 해석

1. **lxe는 맞는 방향을 보정하지만 1/3만 회수한다.** 남은 KV 오차의 3/4은 V에 있고, 절반 이상이 첫 recurrent layer에 있다.
   - lxe는 "마지막 입력 → 최종 상태" 변위의 선형 사영이다. 그래서 최종 상태 자체의 오차(hidden 오차)를 KV에 그대로 옮긴다.
   - 정확 hidden이 정확 KV보다 큰 이득을 내는 것과 같은 이유로, lxe의 상한은 최종 hidden의 품질에 묶여 있다.
2. **이득이 layer 0과 V에 몰려 있다는 점이 lxe 계수 조정의 근거가 된다.**
   - lx_uni 계수는 layer가 깊을수록 작아지고(0.82 → 0.43), R과 무관하다.
   - R이 작을수록 최종 상태의 오차가 크므로 최적 shrink가 달라질 수 있다. H4에서 이를 확인한다.
3. **secant 응답 보정이 lxe를 넘지 못하는 이유.** lane이 보는 K/V 응답 방향은 lxe가 이미 쓰는 P(x_final) − P(x_last) 방향과 거의 같다. 새 정보를 추가하지 못한다.

## 5. Method 함의

- Huginn KV 보정은 계속 lxe 하나로 둔다. secant, 3-lane 응답 보정은 비용 대비 이득이 없다.
- 개선 여지는 다음 둘이다.
  - (a) R과 K/V에 맞춘 lxe 계수(H4).
  - (b) 시작점 개선(mix)으로 최종 hidden 자체를 좋게 만드는 것. lxe의 상한이 hidden 품질에 묶여 있기 때문이다.
- (b)는 `lf_v6_huginn_predictor.md`의 mix 결과로 확인됐다. mix + lxe는 serial + lxe 대비 KL을 nat 12–18%, sol 25–28% 줄인다(R6–9).

## 6. 미해결

- H4 결과(§3.2에 추가 예정).
- layer 0 V만 별도 bank로 정확히 저장하는 방식의 메모리-품질 trade-off는 측정하지 않았다(engine 변경 필요).
