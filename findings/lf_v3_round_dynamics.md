# LF V3 — round별 동역학과 round-specific 보정의 상한 (C2 세부)

상태: **실측**. trace는 C2와 같습니다 (`analysis/lf_v3/c2_ceiling.json`의 `summary` 키 `<양>/w<window>_k<round>`).
값은 lane×token median입니다. err는 round 입력 lane의 상대 오차 ‖X − Z‖/‖Z‖이고, ρ는 그 오차가 한 loop를 지나 남는 비율입니다.
η는 이번 round 응답 span에 들어가는 필요 보정의 비율입니다.

## Huginn `8:2+` (nat dev)

| window, round | 입력 오차 | ρ | η (이번 round span) |
|---|---:|---:|---:|
| w0 k0 | 1.159 | 0.91 | 0.157 |
| w0 k1 | 1.018 | 0.74 | 0.122 |
| w1 k0 | 0.763 | 0.74 | 0.037 |
| w1 k1 | 0.528 | 0.74 | 0.047 |
| w2 k0 | 0.399 | 0.74 | 0.013 |
| w2 k1 | 0.275 | 0.74 | 0.054 |
| w3 k0 | 0.218 | 0.74 | 0.017 |
| w3 k1 | 0.144 | 0.74 | 0.095 |

Huginn `4:2+`도 같은 모양입니다. w0k0의 η는 0.149이고, 이후 window는 0.015~0.157 사이에서 round 1 쪽이 높습니다.
Huginn `8:3+`에서는 같은 window 안에서 round가 진행될수록 η가 올라갑니다 (w2: 0.015 → 0.089 → 0.133).

## 해석

1. **오차 전달률은 window와 round에 거의 무관하게 ρ≈0.74입니다** (첫 loop만 0.91). Huginn의 core는 거의 일정한 수축 사상이고,
   cold Jacobi의 한 round는 정확히 loop 한 번만큼 오차를 줄입니다. 이것이 "fold = serial"의 동역학적 표현입니다.
2. **round-specific 보정의 상한도 작습니다.** (window, round)마다 다른 계수를 쓰는 oracle-최적 선형 보정조차 필요 보정의 최대
   16%(w0k0)까지만 설명합니다. 대부분의 round에서는 2~10%입니다.
3. **정보가 가장 많은 곳은 첫 window**입니다 (η 0.12~0.16). 이후 window의 입력은 이미 수렴 궤적 근처에 있고, 남은 오차는 관측
   span과 거의 직교하는 방향입니다. 이 관찰이 C4에서 첫 window에만 정보를 넣는 arm(`*.first`)을 고른 근거입니다.
   그 결과 Huginn `pfs`(첫 window warm start + secant)만 dev에서 양의 결과를 냈습니다 (`lf_v3_informative_probes.md`).
4. Dory는 첫 round 뒤 오차가 1%대로 떨어집니다 (w0k1 err 0.007). 이후 보정할 것이 거의 없습니다.
   Ouro는 ρ≈0.4로 수축이 강하지만, 손실 대부분이 loop 오차가 아니라 bank 공유에서 오므로(C1) round 보정이 품질을 바꾸지 못합니다.
