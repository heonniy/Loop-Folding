# LF V3 — S0: batch와 context에 따른 kernel 병목, 그리고 속도 향상의 출처 분해

상태: **실측**. 전용 H200(GPU 7, 다른 process 없음), BF16, 한 token 전체 decode를 CUDA graph로 replay했습니다.
- 지연: `results/lf_v3/bench/s0_*.json`, `s0c_*.json`
- kernel 분해: torch.profiler, `s0k2_*.json`(Triton kernel 분류 수정 후 재측정), `s0k_dory.json`
- pod에 nsys/ncu가 없어 torch.profiler의 CUDA kernel 시간을 이름 규칙으로 분류했습니다. 분류: gemm / attention(aten) / attention_triton /
  copy_index / norm_reduce / elementwise_other.

## 1. kernel 분해: 무엇이 병목인가 (ms/token)

| 모델, B, ctx, 경로 | 전체 | gemm | attention | copy/index | 기타 |
|---|---:|---:|---:|---:|---:|
| Huginn B1 c3072 native (32 loop) | 62.9 | 30.1 | 18.1 | 4.1 | 7.1 |
| Huginn B1 c3072 V3 seq + triton | 49.3 | 30.4 | 4.4 | 3.4 | 7.2 |
| Huginn B1 c3072 V3 p8 (pruned) | 14.0 | 8.4 | 1.5 | 1.0 | 2.0 |
| Huginn B32 c3072 V3 seq + fused(aten) | 230.8 | 30.4 | **168.8** | 8.0 | 20.1 |
| Huginn B32 c3072 V3 seq + triton | 127.1 | 30.4 | **75.2** | 4.8 | 14.4 |
| Huginn B32 c3072 V3 p8 | 37.0 | 8.4 | 22.6 | 1.4 | 4.0 |
| Huginn B32 c3072 gather (S1만) | 1674.2 | 12.5 | 321.9 | **1373.1** | 6.8 |
| Ouro14t B32 c4096 native (HF cache) | 191.7 | 6.4 | 48.6 | **128.4** | 7.5 |
| Ouro14t B32 c4096 V2 logical fold | 313.2 | 5.0 | 83.8 | **222.2** | 5.9 |
| Ouro14t B32 c4096 V3 seq + triton | 45.2 | 6.4 | 25.1 | 2.3 | 7.4 |
| Ouro26t B32 c4096 V3 s13_12 pruned | 66.7 | 9.6 | 37.6 | 3.5 | 11.0 |
| Dory B32 c4096 native | 60.7 | 8.8 | 25.7 | 4.7 | 14.8 |
| Dory B32 c4096 V3 w4k2 pruned | 27.6 | 5.2 | 7.5 | 2.4 | 8.6 |

병목의 이동:
- **B=1**: gemm(weight 읽기)이 지배합니다. 비용은 실행한 loop 수에 비례합니다 (Huginn 32 loop 30 ms, 8 loop 8.4 ms).
  attention kernel 교체 효과는 작고, 속도는 **실행 loop 수**가 결정합니다.
- **B와 context가 커지면 attention이 지배**합니다. Huginn B32 c3072에서 aten fused는 169 ms 중 73%입니다. Triton shared attention이 이를
  75 ms로 줄이지만, 여전히 전체의 59%입니다.
- **HF native Ouro의 실제 병목은 attention이 아니라 cache 관리(copy/index)**입니다. B32 c4096에서 128 ms로 67%를 차지합니다.
  V2 logical fold는 이 비용을 더 키웁니다 (222 ms). 이것이 V2가 큰 B에서 native보다 느렸던 직접 원인입니다.
- S1만 쓴 gather 구현은 copy가 폭증해서(1.37 s) 쓸 수 없습니다.

## 2. 속도 향상의 출처 분해 (중요)

구현을 맞춘 기준선(`fullf`, `fullt`)을 따로 측정했습니다. 같은 PhysEngine(사전 할당 bank, CUDA graph)에서
**full map(공유 없음, loop마다 자기 bank)**을 쓴 경로입니다.

| 경로 (ms) | Huginn B8 c3072 | Ouro14t B32 c4096 | Ouro26t B8 c4096 | Dory B32 c4096 |
|---|---:|---:|---:|---:|
| native (원 구현) | 98.8 | 189.3 | 132.4 | 57.4 |
| full map, PhysEngine, fused | 104.2 | 74.7 | 81.8 | 63.1 |
| full map, PhysEngine, **triton** | 71.2 | 43.7 | 48.3 | 41.8 |
| **primary map**(공유), triton, 순차 | 71.0 | 43.4 | 48.1 | 41.7 |
| primary map, fold pruned | 20.1 (p8) | 32.7 (s13_12) | 36.1 (s13_12) | 27.6 (w4k2) |
| KV (GiB): full → primary | 69.3 → 4.2 | 104.3 → 53.2 | 51.6 → 26.1 | 51.1 → 19.2 |

결론:
1. **같은 batch에서 KV 공유 자체는 latency를 바꾸지 않습니다** (`fullt` = `seqt`, 모든 격자에서 ±0.5% 이내).
   각 loop는 자기 bank든 공유 bank든 같은 길이의 history를 한 번 읽기 때문입니다.
2. **고정 batch latency 이득은 엔진과 kernel에서 나옵니다.**
   - 엔진: 사전 할당 bank와 CUDA graph입니다. HF cache의 cat/copy를 없애며, Ouro에서 가장 큽니다 (189 → 75 ms).
   - kernel: Triton shared attention입니다 (75 → 44 ms).
   - Huginn과 Dory의 native는 이미 사전 할당형이라 엔진 이득이 없고 kernel 이득만 있습니다 (1.2~1.5×).
3. **fold의 latency 이득은 실행 loop 수 감소**입니다 (Huginn 32 → 8, Ouro 4 → 3, Dory 4 → 2). 이 이득은 품질과 교환하는 것입니다 (K1).
   pruning은 공유 map에서 그 교환을 serial 비용 그대로 실현합니다.
4. **KV 공유의 시스템 이득은 메모리 → 최대 batch → 처리량**입니다 (`lf_v3_physical_kv.md`). 품질 측면의 이득은 Huginn의 저예산
   schedule에서만 있습니다 (`lf_v3_kv_contract.md` §4).

V2와 비교하면, V2 logical fold의 "속도 향상"은 B=1에서 loop를 줄인 효과뿐이었습니다. 큰 B에서는 full KV와 HF cache 관리 때문에
native보다 느렸습니다 (Huginn B32 0.80×, Ouro B32 0.68×).
