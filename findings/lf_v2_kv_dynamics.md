# LF V2 · Phase 1 · KV가 왜 틀리는가 (KV dynamics)

> 대상: Huginn(32 loop), Ouro 1.4B / 2.6B(4 loop), Dory(4 loop). 모두 자기 cache를 계속 쓰는 실제 closed-loop 평가입니다.
> 표기: `W:K` = 창 크기 W, round K. `8:2+` = 같은 창을 끝까지 반복. `1:1/3:2` = 첫 loop는 정확히, 나머지 3 loop는 2 round.
> KL 비율은 "보정하지 않은(stale) KV" 대비 값입니다. 1보다 작으면 좋아진 것입니다.

## 1. 무슨 문제인가

한 token을 계산할 때 각 loop(lane)는 자기 입력 `x`로 K/V를 만들어 cache에 저장합니다. 병렬로 풀면 입력은 처음에 **추측값**이고, round가 끝나면 hidden state는 새 값으로 고쳐집니다. 하지만 **이미 저장한 K/V는 고치기 전 입력으로 만든 것**입니다. 이 차이를 stale이라고 부릅니다. 이 K/V는 이후 모든 token이 계속 읽습니다.

Cache에는 세 종류가 섞입니다(그림 1, 설명용 그림).

| 종류 | 뜻 | 예: `1:1/3:2` |
|---|---|---|
| exact | 정확한 입력으로 만든 K/V | loop 1, 2, 3 |
| stale | 나중에 고쳐진 입력으로 만든 K/V | loop 4 |
| approximate | 시작점 자체가 이미 근사인 K/V | 앞 창이 근사로 끝난 뒤의 모든 창 |

![fig1](../results/lf_v2/figs/fig1_bank_provenance.png)

## 2. 얼마나 손해인가 (oracle, 배포 불가)

저장된 K/V를 native 값으로 바꿔 넣으면 얼마나 좋아지는지 쟀습니다(`results/lf_v2/phase1/headroom.json`, dev 64~96문서).

![fig2](../results/lf_v2/figs/fig2_kv_headroom.png)

- **Huginn**: 전체 KL의 60~78%가 KV 때문입니다(8:2 → ×0.22, 8:3 → ×0.29, 16:4 → ×0.40).
- **Ouro**: 25~49%입니다(1:1/3:2 → ×0.71~0.75, 1:1/3:1 → ×0.54~0.65, 4:2 → ×0.51~0.55).
- **Dory**: 비율은 크지만(×0.29~0.64) 원래 오차가 작아 PPL 변화는 4:1을 빼면 1% 미만입니다.
- **K보다 V가 훨씬 중요합니다.** 8:2에서 V만 고치면 ×0.29, K만 고치면 ×0.62입니다. V만 고쳐도 거의 다 회복합니다.
- **위치**: 4-loop 모델은 손해가 거의 마지막 loop의 bank 하나에 몰려 있습니다. Huginn은 모든 깊이에 퍼져 있습니다. Layer로는 core block 안의 앞쪽(0, 1)이 중요합니다.

![fig3](../results/lf_v2/figs/fig3_kv_depth.png)

## 3. 예상과 달랐던 점: 정확한 KV가 오히려 해로운 경우

Ouro `2:1/2:1`, `3:1/1:1`, `2:1/1:1/1:1`처럼 **근사 상태에서 다음 창을 시작하는** schedule에서는 native KV를 넣으면 KL이 **4~14배 나빠집니다**.

| 모델, schedule | native KV 전체 | loop 2만 | loop 4만 |
|---|---|---|---|
| Ouro 2.6B `2:1/2:1` | ×7.7 | ×10.6 | **×0.59** |
| Ouro 1.4B `2:1/2:1` | ×4.1 | ×6.5 | **×0.44** |

이유: 현재 token의 query는 근사 hidden에서 나옵니다. 과거 bank도 **같은 방식으로 근사**돼 있으면 둘이 서로 맞습니다. 한쪽만 정확하게 바꾸면 이 짝이 깨집니다. 같은 schedule에서 hidden을 먼저 고치면 native KV가 다시 이득이 됩니다(Ouro 1.4B: hidden 보정만 ×0.33 → hidden 보정 + native KV ×0.18, test).

**교훈**: "KV를 native에 가깝게" 만드는 것이 목표가 될 수 없습니다. **현재 hidden과 bank가 서로 일관되게** 만드는 것이 목표입니다. 기존 KV 보정이 local 오차를 줄이고도 실패한 이유 중 하나입니다.

## 4. KV가 품질을 제한하는 영역

현재 token의 hidden을 **완벽하게** 풀어도(oracle `T`: 순차 계산) 과거 bank가 근사로 남으면 얼마나 손해가 남는지 쟀습니다(stale 대비 KL, dev).

| Schedule | Ouro 1.4B | Ouro 2.6B | 해석 |
|---|---|---|---|
| `1:1/3:2` (3 round) | 0.04 | 0.04 | 거의 hidden 오차 문제 |
| `1:1/3:1` (2 round) | 0.37 | 0.49 | 절반 가까이가 KV |
| `2:1/2:1` (2 round) | 0.20 | 0.53 | 〃 |
| `3:1/1:1` (2 round) | 0.48 | 1.55 | 완벽한 hidden이 근사 bank와 안 맞아 더 나쁨 |
| `4:1` (1 round) | 0.49 | 1.28 | 〃 |

따라서 Ouro에서 **3 round 이상이면 hidden이, 2 round 이하면 KV가 벽**입니다.
