# LF V3 — S1: Physical KV Sharing의 메모리·용량·처리량

상태: **실측**. 전용 H200(141 GB, GPU 7), BF16, CUDA graph를 썼습니다. 측정 파일은 `results/lf_v3/bench/s1_*.json`입니다. batch를 늘리다가 할당이나 capture에서
OOM이 나는 지점이 용량입니다. 처리량은 B × 1000 / (token당 ms)입니다.
고정 context는 Huginn 3072(native 한계 4096 미만), Ouro와 Dory 4096입니다.

## 1. KV 메모리 (실제 할당 bytes)

| 모델 | ctx | B | native KV | V3 primary KV | 비율 |
|---|---:|---:|---:|---:|---:|
| Huginn | 3072 | 8 | 69.3 GiB | 4.2 GiB | 1/16.4 |
| Ouro14t | 4096 | 32 | 104.3 GiB | 53.2 GiB | 1/1.96 |
| Ouro26t | 4096 | 16 | 103.3 GiB | 52.2 GiB | 1/1.98 |
| Dory | 4096 | 64 | 102.2 GiB | 38.3 GiB | 1/2.67 |

이론 비율(core KV만)은 Huginn 1/32, Ouro 1/2, Dory 1/4입니다. Huginn의 prelude/coda layer KV는 공유 대상이 아닙니다.
Dory의 sliding-window layer도 원래 window 크기만큼만 저장합니다. 그래서 실측 비율이 이론보다 작습니다.

## 2. 최대 batch와 처리량

| 모델 | 경로 | 최대 B (OOM 없이) | 그때 ms/token | 처리량 tok/s | native 최대 처리량 대비 |
|---|---|---:|---:|---:|---:|
| Huginn c3072 | native (32 loop) | 8 | 99.3 | 81 | 1.0× |
| | V2 logical fold w8k2 | 8 | 95.5 | 84 | 1.04× |
| | V3 seq (32 loop, 같은 품질 계약) | 128 | 348.5 | 367 | 4.5× |
| | V3 p8 = w8k2 pruned | 128 | 104.5 | **1225** | **15.1×** |
| Ouro14t c4096 | native | 32 | 189.4 | 169 | 1.0× |
| | V2 logical s13_12 | 32 | 311.8 | 103 | 0.61× |
| | V3 seq | 64 | 67.4 | 949 | 5.6× |
| | V3 s13_12 pruned | 64 | 50.7 | **1262** | **7.5×** |
| Ouro26t c4096 | native | 16 | 208.5 | 77 | 1.0× |
| | V2 logical s13_12 | 16 | 326.5 | 49 | 0.64× |
| | V3 seq | 32 | 86.5 | 370 | 4.8× |
| | V3 s13_12 pruned | 32 | 65.1 | **492** | **6.4×** |
| Dory c4096 | native | 64 | 66.7 | 959 | 1.0× |
| | V2 logical w4k2 | 64 | 77.5 | 825 | 0.86× |
| | V3 seq | 128 | 63.7 | 2011 | 2.1× |
| | V3 w4k2 pruned | 128 | 39.8 | **3217** | **3.4×** |

출처 분해(`lf_v3_system_bottleneck.md` §2)를 반영하면 다음과 같습니다.
- 최대 batch가 늘어난 것(Huginn 16×, Ouro 2×, Dory 2×)은 **물리적 KV 공유**의 효과입니다.
- 같은 batch에서의 속도는 엔진과 Triton kernel의 효과입니다.
- fold/pruned와 seq의 차이는 loop 수 감소의 효과로, 품질과 교환한 것입니다.
- 예: Huginn seq(32 loop)는 공유 없는 같은 엔진(fullt)과 latency가 같습니다. 그러나 fullt는 B=32 c3072에서 OOM이고, 공유 map은 B=128까지 갑니다.

## 3. 해석

- **Huginn은 KV 공유의 효과가 가장 큰 모델**입니다. 32 loop × core 4 layer의 KV를 1 bank로 줄이면 같은 GPU에 16배의 sequence를
  올릴 수 있습니다. 공유 손실은 KL 4.4e-3(nat)/6.3e-4(sol), PPL ×1.003 이하입니다.
- Ouro는 first+last 계약(P=2)이라 메모리가 1/2입니다. B≥32에서는 같은 B의 native보다 3.6~6.5배 빠른데, 대부분은 HF cache 관리 비용 제거 덕분입니다.
  품질 비용은 KL 4~5e-2(nat), PPL ×1.02~1.03으로 세 모델 중 가장 큽니다.
- Dory는 native가 이미 효율적입니다 (sliding window, 사전 할당). 그래서 이득이 가장 작고, 품질 비용도 가장 작습니다.
