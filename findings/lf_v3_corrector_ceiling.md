# LF V3 — 기존 corrector는 왜 실패하는가: oracle 상한과 feature-space 상한 (C1, C2)

상태: **실측**. primary map, own-cache teacher forcing, dev 32 docs/panel. 표의 수치는 nat와 sol을 token 가중 평균한 값입니다
(`analysis/lf_v3/tables.md`의 C1 절, `analysis/lf_v3/c1_dev.json`). C2는 cold-Jacobi arm의 lane×round trace(FP16 저장, FP32 분석)를
사용했습니다. 측정량은 다음과 같습니다.
- 4 docs × 16 token 간격 × 모든 window/round/lane
- 같은 anchor에서 시작한 oracle 연속값 Z (`analysis/lf_v3/c2_ceiling.json`, `analysis/lf_v3_c2_ceiling.py`)

## 1. 질문

V2의 corrector(ret / lin / h2)는 국소 residual을 줄였습니다. 그런데도 실제 반복 근사의 품질은 거의 바꾸지 못했습니다.
V3 계획은 local residual이 아니라 **실제 own-cache 품질**로 판단하라고 요구합니다.
그래서 (a) 정보를 완벽히 가진 corrector가 얼마나 벌 수 있는지(oracle 상한)와 (b) deployable한 정보만으로는 얼마까지
가능한지(span 상한)를 분리해서 측정했습니다.

## 2. Oracle 상한 (C1)

`T`는 매 round 각 lane 입력을 같은 anchor에서 시작한 **정확한 순차 연속값**으로 바꾸는 oracle입니다 (추가 F 호출, 배포 불가).
`Tw0`은 첫 window에서만 쓰는 oracle입니다.

| 실행 (KL vs native full, nat+sol token 가중) | jac (배포 가능, = serial) | 최강 old corrector | T (oracle) | same-map 전체 loop 순차 (K1, 같은 가중) |
|---|---:|---:|---:|---:|
| Huginn `8:2+` (F=8) | 2.40e-2 | lin 2.85e-2 | 3.38e-3 | 3.37e-3 (F=32) |
| Huginn `4:2+` (F=16) | 4.41e-3 | lin 5.03e-3 | 3.38e-3 | |
| Ouro14t `1:1/3:2` (F=3) | 3.51e-2 | ret 3.69e-2 | 3.91e-2 | 3.90e-2 (F=4) |
| Ouro26t `1:1/3:2` (F=3) | 3.13e-2 | ret 3.27e-2 | 3.27e-2 | 3.23e-2 (F=4) |
| Ouro14t `2:1/2:1` (F=2) | 4.13 | ret 1.56e-1 | 3.24e-2 | |
| Dory `4:2` (nat만, F=2) | 7.05e-3 | ret 2.25e-1 | 3.80e-3 | 3.70e-3 (F=4, nat) |

해석:
- **Huginn**: oracle이 벌 수 있는 차이는 큽니다 (F=8에서 7배). 그러나 그 차이는 정확히 "빠진 24 loop를 실제로 돈 효과"입니다.
  T는 F=8 schedule 안에서 F=32 순차 결과(KLm 3.3e-4)를 만들어 냅니다. 상한이 크다는 것은 "정보가 있으면 좋다"는 뜻일
  뿐이고, 그 정보가 deployable 신호에 들어 있는지는 별개 문제입니다 (§3).
- **Ouro**: F=3 schedule에서는 oracle T가 KLm(same-map 기준)을 2e-2 → 6e-4로 줄입니다. 그러나 **native full 대비 KL은
  오히려 나빠집니다** (3.51e-2 → 3.91e-2). 공유 map에서는 3 loop 결과가 4 loop 순차 결과보다 full-KV native에
  가깝기 때문입니다 (같은 가중: 4 loop same-map 3.90e-2 > fold 3.51e-2, nat만: 4.86e-2 > 4.32e-2). T는 정확히 same-map 순차
  결과(3.90e-2)를 재현합니다. 즉 **Ouro의 오차는 loop 근사 오차가
  아니라 bank 공유 자체가 주는 오차**이고, in-loop corrector는 정의상 이것을 줄일 수 없습니다.
- **Ouro `2:1/2:1`**: cold Jacobi는 붕괴합니다 (4.13). 첫 window의 loop 1이 bank 0이 아닌 bank 3을 읽고, cold 입력(임베딩)을
  받기 때문입니다. ret prior가 1.56e-1까지 살리지만, 같은 F=2의 `1:1/3:1` jac(1.20e-1)보다 못합니다.
- **Dory**: 상한 자체가 작습니다 (7.05e-3 → 3.80e-3). V2 prior(ret)는 공유 map에서 30배 악화됩니다.

## 3. Feature-space 상한 (C2): 필요한 보정이 관측 가능한 span에 있는가

각 round의 Jacobi update 뒤에 남는 **필요 보정** e = Z_{j+1} − Xn_{j+1}을 분해했습니다.
배포 가능한 corrector가 볼 수 있는 정보는 세 가지입니다.
1. 이번 round lane들의 응답 {F(x_m) − x_m}
2. 여기에 이전 round 응답을 더한 것
3. 여기에 lane 입력 차이까지 더한 것

각 span에 e가 들어가는 비율 η = 1 − ‖e − P e‖²/‖e‖²을 계산했습니다. 이 값은 **token마다 oracle로 최적 계수를 고른 상한**입니다.
학습된 선형 corrector는 이 값을 넘을 수 없습니다. 대조군은 같은 차원의 random span입니다.

| 모델 / 실행 (median) | ρ: loop당 오차 전달 | η 이번 round | η +이전 round | η 전부 | η random |
|---|---:|---:|---:|---:|---:|
| Huginn `8:2+` nat / sol | 0.750 / 0.744 | 0.060 / 0.059 | 0.060 / 0.060 | 0.061 / 0.061 | 0.003 |
| Huginn `4:2+` nat / sol | 0.768 / 0.766 | 0.059 / 0.064 | 0.059 / 0.065 | 0.060 / 0.065 | 0.001 |
| Huginn `8:3+` nat / sol | 0.752 / 0.755 | 0.086 / 0.090 | 0.087 / 0.091 | 0.088 / 0.092 | 0.003 |
| Ouro14t `1:1/3:2` nat / sol | 0.409 / 0.376 | 0.010 / 0.008 | 0.011 / 0.008 | 0.012 / 0.009 | 0.002 |
| Ouro26t `1:1/3:2` nat / sol | 0.396 / 0.351 | 0.008 / 0.010 | 0.009 / 0.010 | 0.010 / 0.011 | 0.002 |
| Ouro14t `2:1/2:1` nat / sol | 0.703 / 0.589 | 0.023 / 0.019 | 0.023 / 0.019 | 0.023 / 0.019 | 0.001 |
| Dory `4:2` nat / sol | 0.107 / 0.126 | 0.042 / 0.113 | 0.051 / 0.114 | 0.054 / 0.114 | 0.003 |

결론:
1. **필요 보정 중 deployable 정보로 설명되는 비율은 Huginn 6~9%, Ouro 1% 안팎, Dory 5~11%입니다.** 오차 에너지로
   환산하면, 최적 선형 corrector도 잔여 오차 norm을 Huginn 약 3~5%, Ouro 약 0.5% 이상 줄일 수 없습니다.
   random span 대비로는 20~60배 의미 있는 신호입니다. 하지만 절대량이 작아서 품질을 바꿀 수 없습니다.
2. **이전 round와 lane 입력을 더해도 거의 늘지 않습니다** (+0.001~0.01). 이유는 구조적입니다. cold lane은 입력이 중복이라
   응답이 서로 다른 벡터를 K개 이하로만 만들고, 필요한 보정은 남은 (j−k) loop 궤적이라는 고차원 비선형 방향이기 때문입니다.
3. ρ < 1인데도 상한이 작습니다. 즉 오차는 수축하지만, **수축 방향이 관측된 응답 방향과 거의 직교합니다.** V2에서 corrector가
   국소 residual을 줄였는데도 실제 반복 근사가 바뀌지 않은 이유가 이것입니다. residual 측정이 쓰는 방향과 품질을
   결정하는 방향이 다릅니다.
4. Ouro `2:1/2:1`의 same-function 지표가 0이 아닌 것은 정상입니다 (1.3~2.3). 첫 window의 두 lane이 서로 다른 bank(0과 3)를
   읽어 다른 함수이기 때문입니다. 같은 bank를 읽는 lane 쌍은 모든 실행에서 정확히 같은 출력을 냈습니다.

## 4. 배포 가능한 개선의 한계 (모델별)

- **Huginn**: 품질을 결정하는 것은 serial 깊이입니다. 같은 F에서 jac(=serial)을 넘는 deployable 방법은 찾지 못했습니다
  (정보 lane, Anderson, secant 모두 §informative_probes). 상한 추정은 다음과 같습니다.
  F=8에서 선형 corrector로 줄일 수 있는 hidden 오차는 최대 약 3% (η≈0.06)입니다. 이는 KL 2.4e-2 → 약 2.3e-2 수준으로,
  oracle 차이(3.4e-3)의 5% 미만입니다.
- **Ouro**: 손실의 대부분(full 대비 4e-2)이 **KV 공유 자체**입니다. same-map 순차 모델과의 차이(KLm)를 0으로 만드는
  oracle도 full 대비 품질은 개선하지 못합니다. KV 쪽 보정(bank adapter, §informative_probes 5)도 bank 3에서 bank 1/2를
  선형으로 거의 복원하지 못합니다 (held-out K 상대오차 0.295 → 0.282). 남는 개선 수단은 **bank를 하나 더 저장하는 것**뿐입니다
  (first2+last, P=3: 4.86e-2 → 1.17e-2). 이것은 primary 계약 밖입니다.
- **Dory**: 공유 손실과 fold 손실이 모두 작습니다 (KL < 1e-2, PPL 배율 ≤ 1.001). 개선 여지 자체가 작습니다.
