# LF V3 — Informative Parallel Lanes, 실제 backbone 응답 기반 보정, bank adapter (C4)

상태: **실측**. dev 32 docs/panel, primary map, own-cache teacher forcing, nat+sol 각각 보고합니다.
C4 계획의 상한(후보 family 최대 3개)에 맞춰 다음 세 family만 시험했습니다.
- (A) 정보 lane: lane 입력을 상수 anchor 대신 예측값으로 채웁니다.
- (B) 실제 응답 기반 갱신: secant / Anderson.
- (C) KV 쪽 bank adapter.

원 결과는 `analysis/lf_v3/c1_dev.json`(exp c1)과 `analysis/lf_v3/c4b_dev.json`(exp c4b)에 있습니다.

## 1. 동기

공유 map에서 cold lane은 같은 함수의 같은 입력이라 중복입니다 (fold = serial). 병렬 lane이 정보를 가지려면 **입력이 달라야**
합니다. 그래서 lane j의 입력을 "j loop 뒤의 state"에 대한 deployable 예측으로 채우는 방법들을 시험했습니다.
online에서는 oracle도 native feature도 쓰지 않습니다.

| arm | lane 입력 예측 | 갱신 |
|---|---|---|
| ext / ext2 / ext5 / exts | 이전 window 마지막 lane에서 측정한 F-step u = F(x) − x의 기하 외삽 anchor + Σβ^j u | jac / secant |
| pt (ptj) | 이전 token의 loop 궤적 증분: anchor + (prev[a+j] − prev[a]) | jac |
| pw / pw0 | 이전 token의 같은 depth state (전체 / 첫 window만) | jac |
| pf / pf0 | 이전 token의 최종 state (전체 / 첫 window만) | jac |
| **pfs** | 이전 token의 최종 state, **첫 window만** | **secant (trust-region cap)** |
| cs | V2 aform / curvature-secant (prior 없음) | — |
| and (a2, a3, a3b) | 이번 token에서 commit된 (x, F(x)) 쌍의 Anderson mixing (memory 2~3, β) | — |
| adaptKV / adaptV | Ouro: bank 3에서 bank 1/2의 K(주파수별 복소 scale), V(affine)를 선형 복원 | — |

## 2. 결과: KL vs native full (괄호 안은 same-map 순차 기준 KLm)

Huginn (`8:2+` = p8, F=8):

| arm | nat dev | sol dev | hidden 오차 nat / sol |
|---|---:|---:|---:|
| jac (= serial 8 loop) | 2.61e-2 | 1.83e-2 | 0.172 / 0.196 |
| **pfs** | **2.25e-2** | **1.38e-2** | **0.154 / 0.168** |
| pf0 | 2.82e-2 | 1.74e-2 | 0.172 / 0.182 |
| pw0 | 2.84e-2 | 1.86e-2 | 0.178 / 0.194 |
| pf (모든 window) | 9.17e-1 | 8.18e-1 | 붕괴 |
| a2 / a3 / a3b (Anderson) | 3.48e-2 / 3.81e-2 / 6.92e-2 | 2.42e-2 / 2.88e-2 / 5.92e-2 | 악화 |
| C1 (nat+sol pooled): ext2 / exts / ext5 / extj | 4.28e-2 / 1.38e-1 / 3.86e-1 / 1.53 | | 악화~붕괴 |
| C1: lin / cs | 2.85e-2 / 2.51e-2 | | 중립~악화 |

Huginn F=16 (`4:2+`)에서는 exts5가 4.32e-3으로 jac(4.41e-3)과 같은 수준이고, 나머지는 모두 악화입니다.

Ouro (`1:1/3:2`, F=3):

| arm | ouro14t nat / sol | ouro26t nat / sol |
|---|---:|---:|
| jac | 4.33e-2 / 1.44e-2 | 3.88e-2 / 1.21e-2 |
| pf0 = pw0 | jac와 동일 | jac와 동일 |
| pw (모든 window) | 8.27 / 8.75 (붕괴) | 8.49 / 8.69 (붕괴) |
| a2 (Anderson) | 1.62e-1 / 1.90e-2 | 8.66e-2 / 1.33e-2 |
| adaptKV / adaptV | 4.32e-2 / 4.26e-2 (nat), 1.47e-2 / 1.46e-2 (sol) | — |
| seq + adaptKV / adaptV (F=4) | 8.07e-2 / 7.43e-2 (nat; adapter 없는 seq 4.86e-2) | — |

Ouro의 첫 window는 loop 0 하나뿐입니다 (`1:1`). 그래서 `*.first` arm은 정의상 jac와 같습니다.

Dory: C1의 `4:2`에서는 ext/cs/ptj가 모두 jac ±5% 안이었고, ret prior는 30배 악화됐습니다.
`4:1`(F=1)에서만 ptj가 6.37e-2로 jac 1.03e-1보다 나았습니다. 그래도 F=2 jac(8.4e-3)에는 크게 못 미칩니다.

## 3. 원인

1. **궤적 밖 입력은 증폭됩니다.** 외삽(ext*), 전체 window warm start(pf, pw), 큰 Anderson step은 lane 입력을 F의 수렴 궤적
   manifold 밖으로 보냅니다. 첫 loop의 ρ≈0.9를 지나 다음 loop들이 그 오차를 증폭하거나 보존합니다 (Huginn pf 9e-1, Ouro pw 8.3).
   C2에서 본 대로 필요한 보정은 관측 span과 거의 직교하므로, 관측된 응답으로 만든 step은 방향이 틀린 경우가 많습니다.
2. **유일한 양의 결과(pfs)는 이 두 조건을 모두 피합니다.**
   - 이전 token의 최종 state는 실제 궤적의 수렴점이고, Huginn의 core 입력 manifold 위에 있습니다.
   - 정보가 가장 많은 첫 window에서만 씁니다 (round 동역학 문서의 η 0.12~0.16).
   - secant 갱신은 trust-region으로 제한됩니다.
   - 이후 window는 cold Jacobi라 오차가 정상 수축합니다.

   같은 warm start를 secant 없이 쓰면(pf0) 효과가 없습니다. 모든 window에 쓰면(pf) 붕괴합니다.
3. **Ouro는 loop 오차가 아니라 KV 오차가 지배합니다.** 선형 bank adapter는 held-out K 상대오차를 0.295 → 0.282(V 0.536 → 0.494)로만
   줄입니다. 순차 경로에서는 오히려 품질을 떨어뜨립니다 (4.86e-2 → 7~8e-2). 학습되지 않은 미세 보정이 attention 분포를 흔들기 때문입니다.
   bank 1/2는 bank 3의 선형 함수가 아닙니다.

## 4. 결정

- Huginn `8:2+` + `pfs`를 **보조 finalist**로 동결했습니다 (`configs/lf_v3/finalists/finalists_supp.json`, dev만 근거, 동결 시점에
  이 arm의 test 결과는 없었습니다). 같은 F=8에서 live lane은 8 → 22개로 늘어납니다. 비용은 S0b bench로 측정합니다.
- Ouro와 Dory의 C4 후보는 모두 기각했습니다.
