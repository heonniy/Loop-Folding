# LF V3 — S3: Dependency-aware Lane Pruning

상태: **실측**. 구현은 `src/loopfold/lf_v3_rig.py::Rig3.run_pruned`, 검증은 `tests/test_lf_v3_pruning.py`, 시간 측정은 `results/lf_v3/bench/s0_*.json`에 있습니다.

## 1. 원리

lane j의 round k 계산은 (읽는 bank, 입력)으로 완전히 결정됩니다. 모든 모델에 depth conditioning이 없기 때문입니다.
- schedule의 window×round DAG를 **기호적으로** 펼칩니다. 입력은 "anchor"나 "F_b(이전 입력 id)" 같은 id로 나타냅니다.
- (bank, 입력 id) key가 이번 token에서 처음 나올 때만 F를 실행합니다.
- 중복 lane은 이미 계산된 출력을 그대로 씁니다. commit할 때는 그 출력을 만든 slot의 scratch K/V를 alias로 복사합니다.

이 과정은 **정확**합니다. 같은 bank, 같은 입력이면 같은 F 호출이기 때문입니다. DAG는 schedule마다 정적이어서
host 동기화가 없고, CUDA graph로 캡처할 수 있습니다.

공유 map에서 cold W-lane K-round window는 살아 있는 lane이 **K개**뿐입니다. 즉 fold의 비용이 serial 경로와 같아집니다.
- Huginn `8:2+`: 64 lane 평가 → 8
- Huginn `4:2+`: 64 → 16
- Ouro `1:1/3:2`: 7 → 3
- Dory `4:2`: 8 → 2

정보를 가진 lane(예측기, secant)은 입력이 서로 달라 pruning되지 않습니다. 첫 window만 정보 lane인 arm(`ps.*.first`, 예: Huginn
`pfs`)을 위해 **hybrid executor**를 추가했습니다. 첫 window는 W lane 전체를 예측 입력과 secant로 실행하고, 이후 window는 cold DAG로
pruning합니다. Huginn `8:2+`에서 live lane은 8×2 + 3×2 = 22개입니다.
`test_pruned_hybrid_first_window`로 unpruned rig와 같다는 것을 확인했습니다. 그 밖의 정보 lane arm은 pruned executor가 거부(assert)하고
전체 rig(`run`)로 실행합니다.

## 2. 정확성

실제 checkpoint, 실제 prompt를 same-map으로 순차 prefill한 뒤 decode token 하나로 비교했습니다:

| 비교 (logit 상대 최대오차) | Huginn fused | Huginn triton | Ouro14t fused | Ouro14t triton | Dory |
|---|---:|---:|---:|---:|---:|
| pruned vs 전체 fold | 0 | < 2e-2 | < 2e-2 | < 2e-2 | < 2e-2 |
| fold vs serial (`8:2+` vs `s24/1:1+`) | 0 | < 2e-2 | — | — | — |

(test 기준선 2e-2. Huginn fused는 bit 단위로 같습니다.) bench 안 parity check에서도 B=1에서는 0, B≥8에서는 ≤1.6e-2였습니다.
batch GEMM tiling이 달라 생기는 bf16 차이입니다.

## 3. 측정 (ms, 전용 H200, triton attention)

| 모델 / schedule | B | ctx | 전체 fold | pruned | serial 경로 | 살아 있는 lane |
|---|---:|---:|---:|---:|---:|---:|
| Huginn `8:2+` | 1 | 3072 | 15.1 | **13.8** | 13.9 (p8) | 8/64 |
| Huginn `8:2+` | 32 | 1024 | 30.9 | **22.6** | 22.7 (p8) | 8/64 |
| Huginn `8:2+` | 32 | 3072 | 45.8 | **37.0** | 37.0 (p8) | 8/64 |
| Huginn `4:2+` | 32 | 3072 | 73.0 | **67.0** | — | 16/64 |
| Ouro14t `1:1/3:2` | 128 | 1024 | 37.1 | **34.1** | — | 3/7 |
| Ouro26t `1:1/3:2` | 1 | 4096 | 26.7 | **24.3** | — | 3/7 |

- pruning 이득은 B가 클수록 커집니다 (Huginn 8:2+: B1에서 1.09×, B32에서 1.37×). 작은 B에서는 W lane을 한 번에 처리해도
  latency가 거의 같고, 큰 B에서는 compute와 memory가 lane 수에 비례하기 때문입니다.
- pruned fold와 serial 경로의 시간이 같다는 것은 §1의 동치(fold = serial)를 시스템 차원에서 확인한 것입니다.
  공유 map에서는 "lane을 병렬로 돌린다"는 것 자체가 이득이 아니고, 중복 계산을 없애는 것이 이득입니다.
