# LF V2 · Phase 1 · Refresh 없는 KV 보정 방법

> 추가 Backbone 호출은 없습니다. 모든 방법은 token을 확정(commit)할 때 한 번만 적용됩니다.

> **정정 (2026-12-17).** 이 문서의 Huginn 비교에는 CORROP V4의 “마지막 loop bank 공유”가 빠져 있습니다. 그 baseline은 dev `8:2`에서 KL ×.375로, 3절의 방법(×.574)보다 좋습니다. 최종 권장안은 [integration](lf_v2_integration.md)을 보십시오.

## 1. 기존 방법은 왜 실패했나

| 방법 | Local K/V 잔차 (1 = stale) | 실제 closed-loop | 실패 이유 |
|---|---|---|---|
| round 사이의 변화량(secant) | 0.88~1.00 | ×0.9~1.1 | K=1이면 이전 round가 없고, K≥2에서도 마지막으로 고쳐진 방향이 직전 round의 변화 방향과 거의 무관합니다 |
| 다른 loop의 bank (cross-loop) | Ouro 0.12~0.98 | Huginn ×0.5~1.0, Ouro ×0.6~**21** | 국소 오차는 크게 줄지만 Ouro에서는 §3(kv_dynamics)의 query–bank 짝을 깨뜨립니다 |
| 평균 offset(mu) | 0.82~1.00 | 대부분 악화 | 문서와 무관한 치우침이 모든 token에 쌓입니다 |
| loop 사이 bank 공유, 첫 layer만 재계산(l0) | – | 공유: 대부분 ×1.0~1.5 (`2:1/2:1`은 ×8~18) / l0: Huginn ×0.66~0.96, Ouro ×1.0(`2:1/2:1` ×8~27) | Ouro·Dory는 loop마다 bank가 실제로 다릅니다 |

## 2. 새로 찾은 정보: 그 lane이 보지 못한 입력 변화

저장된 bank는 입력 `x_in`으로 만들었고 최종 확정 입력은 `x_c`입니다. 두 값은 **이미 알고 있습니다**. 그래서 각 layer의 norm과 K/V projection만 다시 통과시켜 차이를 구합니다.

```
xp_l = P_l(x_c) − P_l(x_in)        (P_l = layer l의 norm + K/V projection)
bank_l ← bank_l + c_l · xp_l
```

Attention, MLP, 추가 F 호출이 없습니다. Layer 0에서는 정의상 정확합니다(4개 모델 모두 잔차 0.000 확인). 뒤쪽 layer에서는 앞 layer들이 이 변화를 바꾸므로 계수 `c_l < 1`이 필요합니다.

![fig4](../results/lf_v2/figs/fig4_local_vs_closed.png)

## 3. Huginn: 계수 4개로 되는 보정

학습된 계수는 layer 0~3에서 **약 0.82 / 0.65 / 0.52 / 0.43**이고 K와 V가 거의 같습니다. Layer 하나를 지날 때마다 약 0.8배입니다. Schedule을 바꿔도 거의 변하지 않습니다.

독립 test(128문서, 처음 보는 문서, dev에서 고정한 뒤 1회 실행):

| Schedule | round | stale relPPL | 보정(`uni`, 고정 계수) relPPL | KL 비율 [95% CI] | 전체 refresh(진단용) |
|---|---|---|---|---|---|
| 8:1 | 4 | 1.529 | 1.358 | 0.73 | 0.65 |
| 16:2 | 4 | 1.484 | 1.258 | 0.61 | 0.52 |
| **8:2** | 8 | **1.051** | **1.020** | **0.59** | 0.50 |
| 16:4 | 8 | 1.018 | 1.013 | 0.81 | 0.76 |
| 8:3 | 12 | 1.001 | 0.999 | 0.77 | 0.69 |
| 4:2 | 16 | 0.999 | 0.999 | 0.75 | 0.68 |

(CI와 나머지 지표: `results/lf_v2/phase1/test1_tables.md`)

- **추가 F 없이 전체 refresh가 주는 이득의 약 80%**를 얻습니다(8:2: refresh ×0.50, 보정 ×0.59).
- **Schedule마다 다시 맞출 필요가 없습니다.** 해당 schedule을 빼고 구한 계수(leave-one-schedule-out)도 결과가 같습니다(dev 8:2 0.575 대 0.572). 8:1만 조금 나쁩니다(0.714 대 0.676).
- 모든 정보를 다 쓴 큰 모델(`kf2`)은 더 나아지지 않거나 0.01~0.07 차이입니다. 단순한 쪽을 권합니다.
- 계수를 모두 1로 두면(“그냥 다시 projection”) 8:1에서 ×1.26으로 나빠집니다. 감쇠 계수가 꼭 필요합니다.
- 비용(단독 H200, BF16, B=1): **+0.9~1.0 ms/token**(8:2 context 512에서 16.3 → 17.2 ms, native 48.9 ms). Batch 16에서는 +3.5 ms입니다.

**남은 문제**: native KV를 쓰면 ×0.22까지 내려갑니다. 남은 차이의 대부분은 stale이 아니라 **근사 시작점에서 만든 bank(approximate)**입니다. 전체 refresh도 이것은 못 고칩니다(×0.50).

## 4. Ouro와 Dory: KV만 고치는 보정은 채택하지 않음

- Ouro: `1:1/3:2`에서 KV 보정만 쓰면 ×0.91~0.95, 2-round schedule에서는 4~12배 악화되기도 합니다.
- Hidden 보정과 함께 쓰면(`h2k5`) 해롭지는 않지만, 이득이 0~2%이고 비용은 **+2~5 ms/token**입니다(hidden 보정만: +0.1~0.3 ms). **탈락**입니다.
- Dory: 이득이 없습니다(×0.9~1.5). 원래 오차가 작아 stale 그대로를 권합니다.
