# LF V3 — 통합 frontier: fresh test 품질 × 실측 시스템 비용 (S4, C6)

상태: **실측**.
- 품질: fresh test role. 동결된 finalist만 사용했고 test에서 조정하지 않았습니다.
  - `finalists.json`: sha256 본문 `3d215a05…610c`
  - 보조 `finalists_supp.json`: `a4da1572…7f35a`, Huginn pfs
  - 참조 `finalists_supp2.json`: `d0f1593f…64ff`, Ouro P=3
- panel 구성: nat_test 64 docs×256 token, sol_test 64 docs(5285~5825 token), nat_long(2048-token prompt, 32 docs 요청).
  long 조건을 만족하는 문서가 적어 579~1555 token만 채점됐으므로 참고용입니다.
- 비용: 전용 H200 bench (`results/lf_v3/bench`).

그림은 `analysis/lf_v3/figs/t_frontier.png`이고, 전체 표는 `analysis/lf_v3/tables.md`의 C6 절에 있습니다.

## 1. 모델별 test 결과 (KL vs native full; 괄호는 PPL 배율)

### Huginn (native 32 loop, last map: core KV 1/32)

| 경로 | F | nat_test | sol_test | nat_long | ms B8 c3072 |
|---|---:|---:|---:|---:|---:|
| native | 32 | 0 | 0 | 0 | 98.8 |
| V2 full-KV fold w8k2 | 8 | 5.77e-2 (×1.052) | 5.89e-2 | 5.65e-2 | 95.5 |
| V2 full-KV fold w4k2 | 16 | 4.57e-3 (×1.001) | 4.03e-3 | **2.59e-3** | 110.7 |
| V3 seq (same map, 32 loop) | 32 | 1.62e-3 (×1.001) | 1.12e-3 | 3.31e-3 | 71.0 |
| V3 p16 | 16 | **2.65e-3** (×1.001) | **1.92e-3** | 3.25e-3 | 37.0 |
| V3 p8 (jac) | 8 | 2.36e-2 (×1.014) | 2.18e-2 | 2.12e-2 | 20.1 |
| V3 p8 + lx | 8 | 2.17e-2 (×1.014) | 1.92e-2 | 1.91e-2 | 20.1 |
| **V3 p8 + pfs** | 8 | **2.05e-2** (×1.012) | **1.78e-2** | **1.65e-2** | 23.3 |

- **pfs는 test에서 재현됐습니다.** 같은 F=8에서 jac 대비 nat −13%, sol −19%, long −22%이고, hidden 오차는 0.168 → 0.150입니다.
  비용은 latency +16%(B8 c3072)이고, lx보다 큰 개선입니다. 계획에서 요구한 Huginn의 "실제 개선"입니다. 다만 크기는
  serial depth 한 단계(F 8 → 16, KL 약 1/9)에 비하면 작습니다.
- 같은 F=8에서 V3 p8은 V2 full-KV fold보다 KL이 2.4~2.8배 작습니다. latency는 1/4.7이고 KV는 1/16입니다.
- F=16에서는 test nat/sol에서 p16이 V2 w4k2보다 낫지만, long에서는 반대입니다. dev nat에서도 반대였습니다 (5.56e-3 vs 3.0e-3).
  **우열이 panel마다 바뀌므로 품질은 비슷하다고 봐야 합니다.** 비용은 p16이 1/3입니다.

### Ouro (first+last map: KV 1/2)

| 경로 | F | 14t nat / sol | 26t nat / sol | ms B8 c4096 (14t / 26t) |
|---|---:|---:|---:|---:|
| native | 4 | 0 | 0 | 66.4 / 132.7 |
| V2 full-KV s13_12 jac | 3 | 2.20e-2 / 6.60e-3 | 1.64e-2 / 5.20e-3 | 92.4 / 184.5 |
| V2 full-KV s13_12 h2 | 3 | 1.72e-2 / 5.00e-3 | 1.19e-2 / 3.23e-3 | 92.4 / 184.5 |
| V3 seq (primary) | 4 | 4.63e-2 / 2.36e-2 | 3.82e-2 / 1.57e-2 | 24.2 / 48.1 |
| V3 s13_12 pruned (jac; ret/h2는 이득 없음) | 3 | 4.17e-2 / 1.90e-2 | 3.77e-2 / 1.59e-2 | 18.2 / 36.1 |
| 참조: V3 seq, P=3 map 0_1_3_3 (KV 3/4) | 4 | **1.14e-2 / 6.32e-3** | **1.06e-2 / 3.71e-3** | 24.2 / 48.3 |
| 참조: 공유 없는 같은 엔진 (fullt) | 4 | ≈ 0 (map_kl 3~8e-4) | ≈ 0 | 24.2 / 48.3 |

- primary map에서 Ouro는 **품질 개선에 실패**했습니다. 손실(PPL ×1.01~1.02)은 bank 공유에서 나옵니다. 어떤 corrector도 이를 줄이지
  못했습니다 (oracle 포함, `lf_v3_corrector_ceiling.md`).
- bank 하나를 더 저장한 P=3 map은 test에서도 손실을 1/3~1/4로 줄였습니다 (원인 확인).
- Ouro 시스템 이득의 대부분은 엔진과 kernel 효과입니다. 공유 없는 같은 엔진(fullt)이 native와 같은 품질에 2.7배 빠릅니다.

### Dory (last map = native last_loop: core KV 1/4)

| 경로 | F | nat_test | sol_test | ms B8 c4096 |
|---|---:|---:|---:|---:|
| native | 4 | 0 | 0 | 54.6 |
| V2 full-KV w4k2 | 2 | 5.70e-3 (×0.999) | **8.00e-3** | 33.3 |
| V3 seq (primary) | 4 | 4.75e-3 (×1.000) | 7.27e-3 | 37.2 |
| V3 w4k2 pruned | 2 | 5.45e-3 (×1.000) | 1.05e-2 | 23.3 |
| V3 w4k1 pruned | 1 | 3.48e-2 (×1.014) | 1.01e-1 (×1.18) | 16.3 |

- Dory에서는 V3 w4k2가 V2 full-KV w4k2와 품질이 비슷하고(nat는 우세, sol은 열세), 30% 빠르며 KV는 1/2.7입니다.

## 2. Batch-aware execution (S4)

`analysis/lf_v3_select.py`가 품질 예산 τ(dev nat KL) 아래에서 각 (B, ctx) 격자의 가장 빠른 설정을 고릅니다. 결과는
`analysis/lf_v3/s4_policy.json`에 있습니다.
- **τ가 작을 때 batch에 따라 선택이 바뀝니다.**
  - Huginn τ=0.005: B≤8에서는 공유 없는 엔진(fullt, native 품질), B≥16에서는 공유 map seq입니다. 같은 B에서 latency는 같고,
    full KV가 OOM이 되는 지점에서 공유로 넘어갑니다.
  - Ouro14t τ=0.02: P=3 map과 fullt 사이에서 선택합니다.
- **τ가 크면 정적 선택으로 충분합니다.** Huginn τ=0.05에서 w8k2 pruned를 고정해도 최적 대비 최대 1.01배이고 OOM 격자가 없습니다.
  Ouro14t s13_12 pruned도 1.00배입니다. Ouro26t는 s13_12 pruned가 B128 c1024 한 격자에서 OOM이라 그 격자만 seq로 넘어갑니다.
  즉 batch-aware 선택의 실질 가치는 "품질 예산이 빡빡할 때 메모리가 허락하는 한 덜 공유하는 것"입니다.
- 한계: 품질은 batch와 무관하다고 가정합니다 (teacher-forced 품질). bench 격자 밖은 외삽하지 않습니다.
