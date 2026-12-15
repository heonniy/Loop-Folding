# CSR V1 — KV Cache Mechanism (CSR3-KV)

> 목적: 새 KV 압축 알고리즘을 만드는 것이 아니라, **Loop Folding(병렬 recurrent depth 근사)에서 KV cache가 어떻게 오차를 만들고, 전달하고, 회복하지 못하는지**를 연구자가 단계별로 따라갈 수 있게 정리한다.
> 모든 수치는 csr-v1 fresh test 문서(`configs/csr_v1/splits/docs.json`, test role; nat = HotpotQA 문맥, sol = GSM8K 정답 풀이), 문서당 prompt 256 token + 채점 token 128개(BF16, own committed cache)에서 측정했다. raw row는 `$LF_RAW/csr_v1/*/<model>/kv_*`(커밋하지 않음), 집계는 `results/csr_v1/KV/kv_mechanism.json`.

---

## 1. 배경: recurrent-depth 모델에서 "KV cache"는 무엇인가

일반 Transformer는 layer마다 KV cache가 1개 있다. Recurrent-depth 모델(Huginn, Ouro, Dory)은 **같은 core block을 depth i = 0..D−1 번 반복**한다. 이때 반복마다(= loop마다) attention이 다시 일어나므로 **loop마다 별도의 KV bank**가 생긴다.

```
token t 의 처리 (native, 순차):
  x_0 = embed/prelude(t)
  for i in 0..D-1:
      x_{i+1} = F_i(x_i ; KV_i[ <t ])      # F_i 는 core block, KV_i[<t] 는 bank i 에 저장된 과거 token 들의 K/V
      KV_i[t] = (W_K · n(x_i), W_V · n(x_i))   # bank i 에 token t 의 K/V 를 "쓴다" — 입력 x_i 로 계산
  logits = head(x_D)
```

| 모델 | D (loop 수) | core 안의 layer | per-loop KV bank 의 의미 |
|---|---|---|---|
| Huginn-3.5B | 32 | 4개 sandwich block (+ adapter cat[x,e]) | bank i = i번째 반복의 4개 layer K/V. prelude/coda 는 별도 bank(Kpre/Kpost) |
| Ouro-1.4B / 2.6B (thinking) | 4 | 24/48 layer 전체가 1 loop | bank i = i번째 반복에서 모든 layer 의 K/V |
| Dory | 4 | 40 recurrent layer (nGPT, 단위구 정규화) | bank i = i번째 반복의 recurrent layer K/V. 입력/출력 layer 는 별도 bank |

핵심: **bank i 에 기록되는 K/V는 그 token의 depth-i 입력 x_i 로 계산된다.** 그러므로 x_i 가 틀리면 KV_i[t] 도 틀리고, 이 값은 **이후 모든 token 이 attention 으로 읽는다.**

## 2. Loop Folding이 KV를 바꾸는 방식 — 네 가지 구분

Loop Folding(W/K/S schedule)은 depth 창(window) W 개를 한 번에 **병렬로** 계산한다. 창 안의 lane j 는 이전 round 의 추정값 X_j 를 입력으로 받아 Y_j = F_{a+j}(X_j) 를 계산하고, K round 동안 X 를 갱신(Jacobi 또는 corrector)한 뒤 S 개 depth 를 commit 한다.

### 2.1 Native vs Approximate KV
- **Native KV**: 순차 계산의 정확한 x_i 로 만든 K/V.
- **Approximate KV**: Loop Folding 이 commit 한 근사 상태 x̂_i 로 만든 K/V. 오차 = W_K·n(x̂_i) − W_K·n(x_i).

### 2.2 Stale vs Refreshed KV
병렬 window 에서 lane 의 attention 은 **마지막으로 평가된 lane 입력**으로 K/V 를 쓴다. 그런데 commit 되는 상태는 그 평가 *이후* 갱신된 값이다.

```
round K 에서 lane j 평가:   Y_j = F_{a+j}(X_j^{(K)})      → KV_{a+j}[t] ← X_j^{(K)} 로 계산됨  (stale)
commit:                     x̂_{a+j} = X_j^{(K+1)} = Y_{j-1} + (corrector)          (≠ X_j^{(K)})
```
- **Stale KV**: bank 의 K/V 가 commit 된 상태가 아니라 그 직전 평가 입력에서 나온 것. staleness = ‖X^{(K)} − x̂‖/‖x̂‖.
- **Refreshed KV**: commit 된 x̂_i 로 F_i 를 한 번 더 호출해 K/V 를 다시 쓴 것(cache 만 갱신, hidden 은 그대로).
  - **terminal refresh (APX_RT)**: 마지막 bank D−1 만 다시 씀 (Policy V1 의 "+" 옵션과 같은 위치).
  - **all-bank refresh (APX_RA)**: 모든 bank 를 commit 상태로 다시 씀 (병렬 1 round 추가 비용).

refresh 는 "stale 오차"만 없앨 수 있고, **commit 상태 자체의 오차(approximate)는 없앨 수 없다.** 즉 APX_RA 의 남은 KV 오차 = 순수 approximate-state 오차.

### 2.3 Full vs Shared KV
- **Full**: D 개 bank 를 전부 저장 (메모리 D 배).
- **Shared**: 여러 loop 가 하나의 bank 를 공유 (예: `last` = 모든 loop 가 마지막 bank 를 읽음, `fl`/`f2l` = 첫(두) loop + 마지막 loop). 공유 자체가 native 와 다른 attention 을 만든다 → **NAT|map** 이 공유만의 오차, **APX|map** 이 공유+근사의 결합.

### 2.4 Hidden 오차 vs KV 오차
token t 의 최종 출력 오차는 두 경로에서 온다.
1. **hidden 경로**: token t 자신의 상태 x̂_D(t) 가 틀림 → 그 token 의 logit 만 틀림 (다음 token 은 새로 시작하므로 hidden 은 이어지지 않는다).
2. **KV 경로**: token t 가 쓴 KV_i[t] 가 틀림 → **t 이후 모든 token** 의 attention 입력이 틀림.

> 그러므로 "hidden state 가 다음 token 에서 회복된다"는 것과 "오차가 사라진다"는 것은 다르다. hidden 은 매 token 새로 계산되지만 KV 는 남는다.

## 3. 실험 설계 (K0–K6)

같은 문서·같은 teacher-forced token 열을 여러 cache row 에 동시에 흘려보내고(엔진 batch row = 독립 cache), 각 row 가 자기 규칙으로 depth 를 계산하고 자기 K/V 를 쓴다. 비교 기준은 모두 NAT.

| ID | row | 무엇을 분리하는가 |
|---|---|---|
| K0 | NAT | native 순차 + full native KV (기준) |
| K1 | NAT\|map | 공유 bank 만의 효과 (근사 없음) |
| K2 | 2x2:hid_only | **hidden-only**: NAT history 위에서 근사 token 1개 (KV 는 native) |
| K3 | APX | 실제 rollout: 근사 hidden + 자기 근사·stale KV (refresh 없음) |
| K4 | APX_RT / APX_RA | terminal / all-bank refresh 로 stale 성분 제거 |
| K5 | APX\|map | 근사 + 공유 |
| K6 | 2x2:kv_only_APX(_RT/_RA) | **KV-only**: APX history 위에서 native 순차 token (hidden 은 정확) |
| — | SW | 앞부분 근사 → 이후 native: 누적 history 오차의 지속성 |
| — | FK, FK_* | **단 하나의 token k\*(=49번째)** 만 근사. 그 KV 가 이후에 얼마나 오래 영향을 주는가. FK_NKV(k\* 의 KV 를 native 로 교체 → 이후 정확히 0 이어야 함; 검증), FK_B0/BM/BL/POST(특정 bank 만 native 로 교체 → 어느 bank 의 오차가 지속성을 만드는가) |

2×2 분해 (token 별, 짝지은 비교):

|  | KV native | KV approximate |
|---|---|---|
| hidden native | NAT (0) | KV-only |
| hidden approximate | hidden-only | joint (= APX) |

상호작용(interaction) = joint − hidden-only − KV-only + base (NLL 기준). 0 에 가까우면 두 경로가 **가산적**.

## 4. 단계별 계산 예시 (W/K/S → 어떤 bank 가 어떤 오차를 갖는가)

### 예시 A — Ouro (D=4), schedule `1:1/3:2` (Policy V1 의 s13_12), ret_a corrector
```
window 1: a=0, W=1, K=1  → depth 0 을 정확히 1번 호출: x_1 = F_0(x_0)          bank0 ← x_0  (정확)
window 2: a=1, W=3, K=2  → lane j=0,1,2 가 depth 1,2,3 을 병렬 계산
   round 1: X = [x_1, x_1, x_1]  (cold: 아직 모르는 입력은 x_1 로 초기화)
            Y = [F_1(x_1), F_2(x_1), F_3(x_1)]
            bank1 ← x_1 (정확),  bank2 ← x_1 (틀림),  bank3 ← x_1 (틀림)
            X ← [x_1, Y_0 + c, Y_1 + c]                  (c = corrector 항)
   round 2: Y = [F_1(x_1), F_2(X_1), F_3(X_2)]       (X_1 = F_1(x_1) = x_2 : 정확)
            bank1 ← x_1 (정확), bank2 ← X_1 = x_2 (정확),
            bank3 ← X_2 = F_2(x_1)+c  (stale: round-1 추정값. 정확한 x_3 = F_2(x_2) 와 다름)
   commit S=3: x̂_2 = x_2, x̂_3 = Y_1 = F_2(x_2) = x_3 (정확),  x̂_4 = Y_2 = F_3(X_2) (근사 — 최종 출력)
```
→ 이 schedule 에서는 **commit 된 입력 x_0..x_3 는 모두 정확**하고, 오차는 (i) 최종 출력 x̂_4 (hidden 경로)와 (ii) stale 입력으로 쓰인 bank 3 (KV 경로) 두 군데뿐이다. terminal refresh 는 bank 3 을 x̂_3 = x_3 로 다시 쓰므로 **native KV 를 정확히 복원**한다. smoke 에서 kv_only_APX_RT = 0 이 정확히 나온 이유가 이것이다(§5 에서 test 로 확인). corrector(ret_a)는 lane 0 이 정확하므로 x̂_2, x̂_3 에는 영향이 없고, 최종 x̂_4 와 bank 3 의 stale 값에만 작용한다.

### 예시 B — Huginn (D=32), schedule `8:3+` (W=8, K=3, terminal refresh), Jacobi
```
window (a, W=8): lane j 의 입력 X_j 는 round k 에서 "앞 lane 의 round k−1 출력".
Jacobi 에서 round k 이후 lane j 의 오차는 j ≥ k 인 lane 에서만 남는다 (앞쪽 k 개 lane 은 정확해짐).
K=3 이면 lane 0..2 는 정확, lane 3..7 은 근사.  →  bank a..a+2 정확, bank a+3..a+7 근사(+stale).
```
→ Huginn 은 window 마다 **앞 3개 bank 만 정확**하고 나머지 5개가 오차를 가진 KV 를 쓴다. 측정된 bank 별 K 오차(§5 Fig6)는 정확히 이 톱니(sawtooth) 모양을 보인다: depth 0–2 = 0, 3–7 에서 0.2–0.33, 다음 window 의 첫 3개에서 다시 감소.

### 예시 C — 왜 hidden 은 회복되는데 KV 는 회복되지 않는가
token t 에서 depth b 에 오차 e 가 commit 되었다고 하자.
- **hidden**: 남은 loop b+1..D−1 을 지나며 ‖e_l‖ ≈ ρ^l ‖e‖ 로 줄어든다(ρ = 층당 축소율; Huginn ≈ 0.74, Ouro ≈ 0.6–0.85, Dory 매우 작음; CSR3). 최종 x̂_D(t) 는 거의 정확해질 수 있다.
- **KV**: 그러나 bank b..D−1 에는 **축소되기 전의** 오차 입력으로 계산된 K/V 가 이미 기록되었다. token t+1, t+2, … 는 그 K/V 를 attention 으로 읽는다. **이 기록은 다시 계산되지 않는 한 영원히 남는다.**

즉, CSR3 의 "self-recovery"는 **현재 token 의 hidden 경로**에만 적용되고, KV 경로에는 적용되지 않는다. 이 문서의 §5 측정이 이를 정량화한다.

## 5. 측정 결과 (모델별)

> 표기: KL = token 평균 KL(NAT‖row), relPPL = exp(평균 ΔNLL) [문서 단위 bootstrap 95 % CI], "bank K 오차" = 해당 bank 에 기록된 K 의 NAT 대비 상대오차 중앙값. 전체 표: `results/csr_v1/tables.md` T4, 그림 `results/csr_v1/figs/fig6_kv_mechanism.png`. 수치는 마감 시점 coverage (문서 수는 표에 명시).

### 5.1 Huginn — `8:3+` (W=8, K=3, terminal refresh), Jacobi (15 문서, 1655 token)
| row | 의미 | KL | relPPL [95 % CI] |
|---|---|---|---|
| APX (K3) | 실제 rollout | 9e-3 | 1.007 [0.998, 1.018] |
| 2x2 hidden-only (K2) | KV 정확, 그 token 의 hidden 만 근사 | 2e-3 | 0.997 [0.994, 1.002] |
| 2x2 KV-only (K6) | hidden 정확, 과거 KV 만 근사 | 6e-3 | 1.008 [1.000, 1.019] |
| KV-only, terminal refresh | bank 31 만 다시 씀 | 5e-3 | 1.005 |
| KV-only, all-bank refresh | stale 성분 제거 후 남는 KV 오차 | 4e-3 | 1.004 |
| NAT\|last (K1) | 근사 없이 공유 bank 만 | 1e-3 | 0.999 |

- **KV-only 가 hidden-only 의 약 3 배** (KL 6e-3 vs 2e-3; ΔNLL +0.008 vs −0.003). joint ≈ 두 성분의 합(상호작용 ΔNLL +0.002 ≈ 0) → **두 경로는 거의 가산적**.
- bank 별 K 오차는 예시 B 의 톱니 모양 그대로: window 마다 앞 3 bank(정확한 lane) 0, 나머지 5 bank 0.2–0.33, 깊어질수록(뒤 window) 0.04 까지 감소. → **앞쪽 window 의 근사 lane 들이 가장 큰 KV 오차를 쓴다.**
- terminal refresh 는 bank 31 하나만 고치므로 KV-only 를 거의 줄이지 못한다(6e-3 → 5e-3). all-bank refresh 도 4e-3 이 남는다: **Huginn 의 KV 오차는 stale 이 아니라 commit 된 근사 상태 자체에서 온다.**
- **단일 근사 token (FK)**: 그 token 자체의 KL 6e-3 → 다음 token 5e-4 → **+64 token 에서도 3e-4, 90 % 의 token 에서 KL > 1e-6** (감쇠하지 않음). 같은 token 의 KV 를 native 로 바꾸면(FK_NKV) 다음 token 부터 **정확히 0**. 어느 한 bank 군(첫/중간/마지막 loop, coda)만 native 로 바꿔서는 지속성이 사라지지 않는다 — 오차가 여러 bank 에 분산되어 있다.
- 즉 Huginn 에서 **hidden 은 24 loop 뒤 1e-3 으로 회복되지만(CSR3), 그 동안 쓰인 KV 는 이후 모든 token 에 남는다.** 다만 크기는 작아서 PPL 로는 +0.7 % (CI 가 1 을 포함).

### 5.2 Ouro-1.4B / 2.6B — Policy V1 기본 `1:1/3:2` (s13_12), Jacobi (15 문서, 1693 token)
| row | 1.4B KL | 1.4B relPPL | 2.6B KL | 2.6B relPPL |
|---|---|---|---|---|
| APX | 1.9e-2 | 1.000 [0.991, 1.010] | 1.5e-2 | 0.999 [0.990, 1.007] |
| hidden-only | 1.4e-2 | 1.002 | 1.0e-2 | 0.999 |
| KV-only | 6e-3 | 0.997 | 5e-3 | 0.999 |
| KV-only, refresh (RT = RA) | **0 (정확)** | 1.000 | **0 (정확)** | 1.000 |
| NAT\|f2l / NAT\|fl (근사 없이 공유만) | 6e-3 / 2.6e-2 | 0.999 / **1.018** [1.006, 1.030] | 4e-3 / 1.6e-2 | 1.000 / 1.005 |

- 예시 A 의 예측대로 **bank 0–2 의 K 오차 = 0, bank 3 만 0.08** (stale). terminal refresh 1 회로 KV-only 가 **정확히 0** 이 된다. 남는 오차는 전부 hidden(최종 출력) 경로: hidden-only 가 KV-only 의 2 배.
- 단일 근사 token: FK 는 이후 token 에서 KL 2e-4–1e-3 이 지속되지만, FK_RA(그 token 만 refresh)는 다음 token 부터 정확히 0.
- 공유 KV: `fl`(첫+마지막 loop 공유)은 근사 없이도 1.4B 에서 PPL +1.8 % (CI 가 1 을 제외) — **공유 자체가 이 schedule 의 근사보다 비싸다.** `f2l` 은 거의 무료.

### 5.3 Ouro — 공격적 `4:2` (W=4, K=2) : 오차가 커지면 경로가 상호작용한다
| row | 1.4B KL | 1.4B relPPL | 2.6B KL | 2.6B relPPL |
|---|---|---|---|---|
| APX | 2.35 | **9.14** [4.6, 17.3] | 1.36 | **3.46** [2.2, 5.2] |
| hidden-only | 1.27 | 3.31 | 0.71 | 1.94 |
| KV-only | 0.63 | 1.76 | 0.31 | 1.30 |
| KV-only, terminal refresh | 0.56 | 1.66 | 0.29 | 1.26 |
| KV-only, all-bank refresh | 0.32 | 1.32 | 0.15 | 1.11 |
| SW (앞 48 token 근사 → 이후 native) | 0.79 | 2.10 | 0.47 | 1.48 |

- bank 2, 3 K 오차 0.55–0.56 (lane 2,3 근사 + stale). all-bank refresh 후에도 bank 3 에 0.42 가 남는다(근사 상태로 다시 쓰므로) → refresh 는 KV-only 를 절반만 줄인다.
- 상호작용 ΔNLL = +0.45 nat (1.4B), +0.32 nat (2.6B): **joint 가 합보다 크다** — 틀린 KV 위에서 계산된 hidden 이 더 틀린다(초가산).
- **SW**: 근사를 멈추고 native 로 돌아가도 이후 token 들에서 KL 0.1–0.3 이 남는다. 오차 KV 가 쌓인 history 는 **native 계산으로도 회복되지 않는다.**

### 5.4 Dory — `4:2` (W=4, K=2), Policy V1 기본 (14 문서, 1624 token)
| row | KL | relPPL |
|---|---|---|
| APX | 7e-3 | 0.997 [0.983, 1.007] |
| hidden-only | 3e-3 | 0.997 |
| KV-only | 5e-3 | 1.000 |
| KV-only, terminal refresh | 3e-3 | 1.000 |
| KV-only, all-bank refresh | 2e-3 | 0.998 |
| NAT\|last (근사 없이 공유만) | 6e-3 | 0.995 |

- bank 2, 3 의 K 오차 0.022–0.026 (Huginn·Ouro 대비 10 배 작음: 강한 수축). all-bank refresh 로 절반만 줄어든다(근사 상태 오차).
- 단일 근사 token: 이후 token 에서 1e-4–1e-3, 감쇠하지 않음. FK_NKV 는 정확히 0.
- 공유 `last` 가 근사 전체(APX)와 비슷한 크기의 KL 을 만든다. `s13_12`(3 rounds)는 APX KL 4e-3, KV-only 2e-3.

### 5.5 corrector on/off — 같은 W/K/S 에서 corrector 만 바꾼다 (kv_csr, 4–8 문서)
| 모델 · schedule · 공유 | corrector | APX KL / relPPL | hidden-only KL | KV-only KL | 상호작용 ΔNLL | 마지막 bank K 오차 |
|---|---|---|---|---|---|---|
| Huginn `8:3+` · full | Jacobi (kv_jac) | 9e-3 / 1.007 | 2e-3 | 6e-3 | +0.002 | 0.04 |
| Huginn `8:3+` · full | structural S1 (감쇠 없음) | **1.18 / 3.11** | 0.42 | 0.54 | **+0.23** | **0.52** |
| Ouro-1.4B `1:1/3:2` | Jacobi → combined CS (7 문서) | 1.9e-2 → 1.5e-2 / 1.000 → 1.004 | 1.4e-2 → 1.1e-2 | 6e-3 → 4e-3 | ≈ 0 | 0.08 → 0.08 (stale; refresh 로 둘 다 0) |
| Ouro-2.6B `1:1/3:2` | Jacobi → combined CS | 1.5e-2 → 8e-3 / 0.999 → 0.993 | 1.0e-2 → 6e-3 | 5e-3 → 3e-3 | ≈ 0 | – |
| Dory `4:2` | Jacobi → common C1 | 7e-3 → 6e-3 / 0.997 → 0.994 | 3e-3 → 4e-3 | 5e-3 → 4e-3 | ≈ 0 | 0.026 → 0.027 |

- Huginn: 감쇠 없는 structural corrector 는 own cache 에서 **뒤쪽 loop(bank 24–31)의 K 오차를 0.04 → 0.5 로 12 배 키운다**. Jacobi 에서는 깊어질수록 오차가 줄었는데(자기회복), corrector 는 lane 간 교정 전파로 오히려 뒤 loop 에 오차를 쌓는다. 그 결과 KV-only 와 hidden-only 가 모두 커지고 초가산(+0.23 nat)이 된다. CSR4 의 rollout 붕괴(relPPL 3.4)와 같은 현상이다.
- Ouro: 안정적인 corrector 는 hidden 성분과 KV 성분을 **함께 20–40 % 줄인다** (근사 lane 의 상태가 더 정확해지므로). 하지만 PPL 차이는 CI 안이다. stale bank(3)은 corrector 와 무관하다.
- Dory: 차이 없음.

## 6. 질문별 답 (i–vii)

1. **hidden 이 회복되어도 KV 오차가 이후 token 으로 전파되는가?** — 그렇다, 네 모델 모두. 단일 근사 token 의 영향이 +64 token 까지 감쇠 없이 1e-4–1e-3 수준으로 남고, 그 token 의 KV 를 native 로 교체하면 정확히 0 이 된다(인과 확인). Huginn 은 hidden 이 1e-3 까지 회복되는 모델인데도 KV-only 성분이 hidden-only 의 약 3 배다.
2. **hidden-only / KV-only / joint 분리** — 작은 오차 영역(모든 권장 schedule)에서는 가산적(상호작용 ≈ 0). 큰 오차 영역(Ouro 4:2, 감쇠 없는 Huginn corrector)에서는 초가산(+0.23–0.45 nat).
3. **stale vs approximate** — Ouro s13_12 의 KV 오차는 100 % stale(terminal refresh 로 0). Huginn 8:3+ 와 Dory 4:2 는 대부분 approximate(근사 commit 상태 자체) — refresh 는 30–50 % 만 줄인다.
4. **full vs shared** — 공유는 근사와 독립적인 별도 비용이다. Ouro `fl` 은 근사 없이 +1.8 %, `f2l` 은 무료; Huginn `last` 1e-3 (근사 KV-only 의 1/6); Dory `last` 는 근사 전체와 비슷.
5. **corrector 의 효과** — 같은 W/K/S 에서 corrector 는 hidden 성분과 (근사 lane 의) KV 성분을 함께 줄인다: Ouro s13_12 에서 ret_a 는 hidden-only 1.4e-2 → 1.1e-2, KV-only 6e-3 → 5e-3 (bank 3 stale 값은 corrector 와 무관하게 남는다). 반대로 Huginn 에서 감쇠 없는 csr structural arm 은 뒤 loop bank 의 K 오차를 12 배 키워 KV-only·hidden-only 모두를 키운다(§5.5). **corrector 는 KV 오차를 줄일 수도, 새로 만들 수도 있다**: 결과는 corrector 가 rollout 에서 안정적인지에 달려 있다.
6. **stride/schedule 의 효과** — Ouro 에서 s13_12 → 4:2 로 가면 KV 오차가 "bank 3 stale 하나"에서 "bank 2,3 의 근사+stale" 로 바뀌고 KL 이 100 배 이상 커진다. schedule 이 **어느 bank 에 근사 lane 이 쓰이는가**를 결정한다.
7. **모델 차이** — Huginn: 많은 bank 에 중간 크기 오차, hidden 은 회복·KV 는 누적 → KV 가 지배. Ouro: 권장 schedule 에서는 stale 1 bank → refresh 로 해결, hidden 이 지배. Dory: 모든 오차가 작고 hidden ≈ KV.

## 7. 결론
- "self-recovery" 는 **현재 token 의 hidden 경로**에 대한 성질이다. KV 는 기록 시점의 오차를 그대로 보존하고, 이후 token 들이 그것을 계속 읽는다.
- 따라서 Loop Folding 의 실제 비용 = (그 token 의 hidden 오차) + (과거 모든 token 이 남긴 KV 오차의 누적). 후자는 window-local 지표(CSR2 safe stride)로는 보이지 않는다.
- 실무적 함의 (새 알고리즘 제안이 아님):
  - **stale 성분**은 terminal / all-bank refresh 로 정확히 제거된다(Ouro s13_12 가 최선의 예).
  - **approximate 성분**은 refresh 로 없앨 수 없고, 근사 lane 이 쓰는 bank 의 수와 위치(= schedule)로만 통제된다.
  - KV 공유는 근사와 별개의 비용 항이며, 모델과 map 에 따라 근사보다 클 수 있다.
