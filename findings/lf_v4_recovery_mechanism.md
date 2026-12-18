# LF V4 Phase 1 — looped transformer는 왜 self-recover 하는가 (실측)

**정의.** history C를 고정한 상태에서 depth d의 hidden에 섭동 δ를 주고, 같은 token·같은 map으로 이어서 계산한다.
- G(d, r, δ; C) = ‖h̃_{d+r} − h_{d+r}‖ / ‖δ‖
- G < 1은 sampled state에서 관찰한 경험적 회복이다. 수축(contraction)의 증명은 아니다.

**실험 조건.**
- 데이터: fit split 16문서(nat, sol), 8번째 scored token마다 분석.
- 정밀도: 주 결과는 FP32. BF16도 측정했다.
- 섭동 크기: ε = 0.01, 0.1 (‖h_d‖ 대비).
- 방향:
  - act: 실제 배포 arm의 오차 방향
  - tan: native update 방향
  - rad: 반경 방향
  - rnd: 등방
  - orth: 위 방향들에 직교
  - dom: F_d의 우세 응답 방향(유한차분 power iteration)
- 개입(intervention): 입력 주입 e를 0.5배 또는 0으로 바꾸거나(`inj`), attention이 자기 token의 K/V만 보게 한다(`nohist`).
- history: 배포 arm 자신의 approximate KV(`apx`)와 exact same-map KV(`exa`)를 모두 측정했다.
- 원자료와 집계:
  - 회복: `analysis/lf_v4/p1_recovery.json` (43 stores, `scripts/lf_v4_recover.py`, `scripts/lf_v4_recagg.py`)
  - KV: `analysis/lf_v4/p1_kv2x2.json` (`scripts/lf_v4_kv2x2.py`, `scripts/lf_v4_kvagg.py`)

**수치 바닥(floor).**
- BF16에서는 Huginn d ≤ 16일 때 G가 0.13–0.14에서 포화한다. BF16 rounding 바닥 때문이다.
- FP32에서는 같은 위치에서 G가 0.00–0.01이다.
- 따라서 메커니즘 결론은 모두 FP32 수치에서 낸다.

## 1. 모델별 요약

| 모델 | loop당 수축률 ρ (FP32, act 방향) | 방향 의존성 | 회복의 원천 (개입 실험) | KV 오차 위치 |
|---|---|---|---|---|
| Huginn (D=32) | **0.73** (모든 d에서 0.72–0.75) | 거의 없음. act/tan/dom 0.72–0.75, rnd 0.64–0.73 | **입력 주입 e**. inj0이면 G가 1을 넘는다(d0에서 6.3). inj0.5이면 약해진다. nohist는 영향이 없다. | hidden과 KV가 비슷하게 기여. V가 K보다 해롭다. |
| Ouro (D=4) | act·tan **0.41**, rnd 0.77–0.79, dom **0.90** | **강함** | **history attention**. nohist이면 G가 0.17에서 0.78–1.5로 오른다. | 공유된 마지막 bank(depth 2/3)의 **V** |
| Dory (D=4) | **0.06–0.16** | 약함 | 입력 주입과 history가 모두 기여. loop 진입 normalization이 첫 단계에서 섭동을 약 0.1배로 줄인다. | 거의 둔감 |

### Huginn

- **G_final (nat, FP32, act / rnd / tan / dom):**
  - d24 (남은 loop 8): 0.08 / 0.06 / 0.10 / 0.08
  - d28 (4): 0.28 / 0.23 / 0.32 / 0.28
  - d31 (1): 0.73 / 0.64 / 0.75 / 0.72
- **수축률:** d0–d16에서 G는 0.00–0.01이다. 수축률 ρ = G^(1/r)은 d와 방향에 관계없이 0.72–0.75로 일정하다. sol도 같다(d31 0.76).
- **입력 주입이 원천이다.**
  - e를 0으로 하면 회복이 사라지고 오차가 증폭된다: d0 6.3, d16 1.56, d24 1.02, d31 0.84.
  - e를 절반으로 하면 회복이 약해진다: d24 0.38, d28 0.60.
  - history를 끊어도(nohist) 회복은 그대로이고 오히려 약간 강하다: d24 0.03.
  - 결론: Huginn의 loop는 token마다 주입되는 e가 고정점을 정하는 **전역 수축 사상**이다. 회복은 history에 의존하지 않는다.
- **품질과의 연결:**
  - last map에서 serial r loop만 돌릴 때 dev KL은 loop 하나당 0.67–0.73배로 감소한다(r8 → r14: 2.36e-2 → 2.98e-3).
  - 이는 ρ≈0.73과 일치한다. 즉 안전한 depth는 측정한 ρ로 예측할 수 있다.
- **arm 오차 방향은 특별하지 않다.** act와 dom의 KL은 같은 크기의 rnd보다 1.5–2배 크다. 그러나 감쇠율은 같으므로, 복잡한 방향별 corrector가 얻을 여지는 작다.
- **Huginn은 history가 수렴 경로를 지탱한다.**
  - 실제 KV 대조(§2)에서 exact hidden에 approximate KV를 쓰면 1.49e-2, approximate hidden에 exact KV를 쓰면 1.88e-2가 나온다.
  - 둘 다 ee(5.65e-3)보다 나쁘다.
  - 같은 depth의 native truncation(native depth 8: 9.8e-2)이 last-map r8(2.36e-2)보다 4배 나쁜 이유도 여기에 있다. 수렴된 last-bank history가 얕은 계산을 고정해 주기 때문이다(history anchoring).

### Ouro

- **G_final (ouro14t nat, FP32):**

  | d | 남은 loop | act | rnd | tan | dom |
  |---|---|---|---|---|---|
  | 2 | 2 | 0.17 | 0.59 | 0.18 | 0.83 |
  | 3 | 1 | 0.42 | 0.79 | 0.50 | 0.90 |

  - ouro26t는 더 극단적이다. rnd가 오히려 **증폭**된다(d2 1.11, d3 1.54). 반면 act는 0.14와 0.47로 줄어든다.
- **trajectory를 벗어난 섭동은 남는다.**
  - dom 섭동은 끝까지 방향을 유지한다(cos 0.98).
  - 같은 크기에서 KL은 off-trajectory(rnd 1.0e-2, dom 1.25e-2)가 trajectory 방향(act 2.6e-3)의 4–5배다(d3).
- **회복의 원천은 history attention이다.**
  - nohist에서 회복이 사라진다: d2 act 0.17 → 0.78 (14t), 0.53 (26t). rnd는 2.7–2.9로 증폭된다.
  - submodule trace를 보면, 섭동은 L0 출력에서 2–3배로 커진다. 이후 attention sublayer를 지나며 trajectory 방향은 0.64까지 줄지만 무작위 방향은 1.2에 머문다. MLP의 기여는 작다.
  - 결론: Ouro의 회복은 **수렴된 history K/V를 향한 attention이 trajectory 위의 state만 되돌리는 방향 선택적 anchoring**이다.
- **d=0(embedding 직후)에서는 G > 1이다(1.1–2.3).** 다만 ‖h0‖이 작아 KL은 2e-4 수준에 그친다.
- **Phase 3의 직접적 귀결(dev, 48문서):**
  - Round-1 정보로 h3를 선형 예측해 L2 잔차를 줄여도(fit holdout 0.90–0.81배), 예측이 trajectory 밖 성분을 더하기 때문에 KL이 크게 나빠진다.
  - 결과: Hc 0.48, ALLc 1.28, Tc 5.1. zero predictor는 0.15다.
  - Tc는 이전 token의 p3가 다시 feature로 들어가는 feedback 때문에 발산한다.
  - 단순 외삽도 소용없다. h3→h4 외삽 최적 계수가 약 0(−0.01 – 0.004)이다. Ouro의 loop update는 직선 위의 기하 수렴이 아니라 **회전**한다.

### Dory

- **G_final (nat, FP32, act / rnd / tan / dom):**
  - d1: 0.00 / 0.00 / 0.00 / 0.01
  - d2: 0.01 / 0.01 / 0.02 / 0.03
  - d3: 0.13 / 0.06 / 0.15 / 0.16
  - 수축률 ρ는 0.06–0.16이다.
- **Loop가 거의 멱등이다.** fit trace에서 ‖h1−h4‖/‖h4‖ = 0.015, ‖h2−h3‖ = 0.004다. Loop 1 이후 사실상 고정점에 있다.
- **개입 결과:**
  - inj0: d3 0.46, d1 0.13–0.24
  - nohist: d3 0.31
  - 입력 주입과 history가 모두 기여하지만, 어느 하나를 없애도 회복은 남는다.
- **Trace:** loop에 들어서는 normalization에서 섭동이 즉시 ‖δ‖의 0.08–0.10배로 줄고, layer를 지나며 0.03까지 감쇠한다.
- **구조적 원인:**
  - 모든 Dory decoder layer는 nGPT 계열 구조다.
    - 입력에 `L2Norm`을 적용한다.
    - h ← h + α_attn·(L2Norm(attn) − h), 이어서 h ← h + α_mlp·(L2Norm(mlp) − h)로 보간한다.
    - q/k와 sub-layer 출력에도 `L2Norm`이 붙는다.
    - loop 입력은 norm(h) + e다.
  - 즉 state는 매 layer 구면 위로 다시 정규화되고, 매 sub-layer에서 새 출력 쪽으로 보간된다.
  - 그래서 반경 방향과 대부분의 접선 방향 섭동이 첫 layer에서 대부분 사라진다.
  - "loop 1 이후 거의 고정점"이라는 관찰은 이 구조의 결과다.

## 2. 실제 approximate KV의 오차와 회복 (hidden × KV 2×2, fit 16문서, KL vs native)

| 모델 / arm | ee | ea (exact hidden / approx KV) | ae (arm hidden / exact KV) | aa (arm) | V만 approx | K만 approx | 마지막 bank만 | 단일 위치 stale (sw) |
|---|---|---|---|---|---|---|---|---|
| Huginn nat, r8 (8:2+) | 5.65e-3 | 1.49e-2 | 1.88e-2 | 2.74e-2 | 1.22e-2 | 7.4e-3 | (bank 하나) 1.26e-2 | 6.0e-3 |
| Huginn sol | 6.4e-4 | 1.46e-2 | 1.27e-2 | 2.49e-2 | 1.18e-2 | 3.8e-3 | — | 9.6e-4 |
| Ouro14t nat, 1:1/3:1 | 1.13e-2 | 5.46e-2 | 8.32e-2 | 1.44e-1 | 4.44e-2 | 2.06e-2 | **bank2 5.45e-2**; bank0/1 1.13e-2 | 1.21e-2 |
| Ouro26t nat | 1.01e-2 | 3.80e-2 | 5.27e-2 | 7.37e-2 | 3.21e-2 | 1.66e-2 | bank2 3.80e-2 | 1.09e-2 |
| Dory nat, w4k2 | 2.90e-3 | 3.46e-3 | 3.46e-3 | 3.89e-3 | 3.45e-3 | (1.02e-2*) | 3.18e-3 | 2.79e-3 |

- **오차는 위치를 따라 누적되지만 지속(persist)되지는 않는다.**
  - 한 위치만 stale K/V로 두면 KL이 ee와 구별되지 않는다.
  - Ouro의 stale 위치 이후 거리별 KL 곡선도 평평하다(0.009–0.02, 잡음 수준).
  - 따라서 KV 오차는 개별 위치의 큰 오류가 아니라, 모든 위치의 작은 V 편향이 합쳐진 것이다.
- **Ouro:**
  - KV 오차는 전부 공유된 마지막 bank의 V에서 온다. 앞쪽 bank 0과 1은 exact와 같다.
  - Exact conditional K/V를 commit해도(ac)는 ae와 같다. 즉 KV 오차는 그 token 마지막 lane의 stale 입력에서 생기고, history를 따라 복리로 불어나지 않는다.
- **Huginn:** V 오차가 K 오차보다 해롭다(1.22e-2 vs 7.4e-3). hidden 오차와 KV 오차가 비슷한 크기로 섞인다.
- **Dory:** approximate KV의 영향이 거의 없다(aa 3.89e-3 vs ee 2.90e-3).
  - *K만 approx인 mix는 서로 다른 경로의 K와 V를 섞은 비일관 쌍이다. 그래서 오히려 나쁘다(1.02e-2). 해석에서 제외한다.

## 3. 설계에 주는 결론

1. **Huginn**
   - 회복은 입력 주입이 만드는 방향 무관 전역 수축(ρ≈0.73/loop)이다.
   - 따라서 **depth 축소(serial r loop, last map)** 가 자연스러운 방법이다. 필요한 r은 ρ로 예측할 수 있다.
   - 복잡한 corrector는 선택 사항이다. 수정한 `lxe` KV 보정은 r ≤ 12에서 8–12% 이득이 있고, r ≥ 14에서는 이득이 없다.
2. **Ouro**
   - 회복은 방향 선택적이고 history에 기대며, trajectory 위의 오차만 줄인다.
   - 따라서 사용할 수 있는 근사는 **실제 loop state를 그대로 쓰는 것**뿐이다. 예: loop 건너뛰기(path), 같은 state의 재사용.
   - 학습된 선형 predictor와 외삽은 실패한다(위 §1).
   - 남은 loop 1개의 회복(0.42)은 마지막 loop를 대체하기에 부족하다. 따라서 **2 round로 4-loop 품질을 보존하는 것은 불가능하다(negative)**.
3. **Dory**
   - Loop가 거의 멱등이고 ρ≈0.1이다. 따라서 **2 round(serial 2 loop)** 로 4-loop 품질을 보존한다.
   - 1 round는 부족하다. dev KL은 3.4e-2와 9.0e-2(nat/sol)다.
