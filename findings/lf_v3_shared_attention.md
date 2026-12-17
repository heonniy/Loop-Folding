# LF V3 — S2: Cross-lane Shared-KV Attention

상태: **실측**. 전용 H200 한 장(다른 job 없음), BF16, 한 token 전체 decode를 CUDA graph로 캡처해 replay했습니다
(임베딩/prelude → round → 보정 → coda/head → KV commit 전부 포함). 값은 30회×2 반복의 median이고, p95는
`results/lf_v3/bench/s0_*.json`에 있습니다. 전체 표는 `analysis/lf_v3/tables.md`의 S0 절입니다.

## 1. 세 가지 구현 (같은 물리적 bank, 같은 수학)

| impl | 내용 |
|---|---|
| `gather` (S1만) | 공유 bank를 lane마다 materialise(복사)한 뒤 lane별 native SDPA를 호출합니다. "물리적 공유만 하고 attention은 그대로" 둔 구현입니다. |
| `fused` (S1+S2, aten) | 같은 bank를 읽는 W lane × GQA head를 **query 행으로 접어** aten memory-efficient attention 한 번으로 history를 읽습니다 (LSE 반환). 그 뒤 lane 고유의 self term을 split-softmax로 정확히 합칩니다. history mask는 bias 텐서로 만듭니다. |
| `triton` (S1+S2, 새 kernel) | `src/loopfold/kernels/lf_v3_shared_attention.py`. (batch 행, kv head, key split)마다 program 하나가 W·g개 query 행을 한 tile로 처리합니다. history K/V tile은 **한 번만 읽어** 모든 lane/head가 재사용합니다. mask는 position에서 바로 계산하므로 bias 텐서가 없고 q 재배치도 없습니다. split-K partial (m, l, acc)을 두 번째 kernel이 합치면서 lane별 자기 K/V를 정확히 더합니다. |

정확성 (`tests/test_lf_v3_attention.py`, 20개 통과): 세 head 구성 (55/55/96 Huginn, 16/16/128 Ouro, 16/4/256 Dory GQA) × W∈{1,3,8} × sliding window
조건에서 lane별 native SDPA 참조와 비교했습니다. 추가로 다음을 확인했습니다.
- 빈 history 행
- 3000-token split-K
- k와 v의 stride가 서로 다른 실제 layer 배치
- bank adapter의 항등성

모델 단위로는 `test_lf_v3_engine.py`(full map = native)와 `test_lf_v3_pruning.py`를 triton으로도 통과합니다.

**발견하고 고친 버그**: 처음 kernel은 self V에 self K의 stride를 썼습니다. W=1에서는 lane stride가 쓰이지 않아 단위 test를
통과했지만, Huginn fold(W=8)에서 logit 상대오차가 0.12였습니다. 실제 모델 parity test가 이를 잡았고, 고친 뒤에는 0입니다.

## 2. 측정 (ms, 괄호는 native 대비 속도)

Huginn, last map, fold `8:2+` (8 lane × 2 round × 4 window):

| impl | B1 c1024 | B8 c3072 | B32 c1024 | B32 c3072 |
|---|---:|---:|---:|---:|
| native (full KV, 순차 32 loop) | 52.4 | 98.9 | 118.1 | OOM |
| V2 logical fold (full KV) | 18.9 (2.78×) | 95.5 (1.03×) | 146.9 (0.80×) | OOM |
| gather | 38.3 (1.37×) | 698.8 (0.14×) | 1077.5 (0.11×) | 1674.3 |
| fused | 17.6 (2.98×) | 31.2 (3.17×) | 44.1 (2.67×) | 72.8 |
| **triton** | **14.5 (3.62×)** | **21.7 (4.56×)** | **30.9 (3.82×)** | **45.8** |

Ouro26t, first+last map, fold `1:1/3:2`:

| impl | B1 c4096 | B8 c4096 | B32 c1024 | B32 c4096 |
|---|---:|---:|---:|---:|
| native | 73.4 | 132.3 | 139.9 | OOM |
| V2 logical fold | 65.4 (1.12×) | 184.5 (0.72×) | 205.7 (0.68×) | OOM |
| gather | 87.6 (0.84×) | 356.1 (0.37×) | 409.8 (0.34×) | 1305.6 |
| fused | 57.5 (1.28×) | 63.5 (2.09×) | 60.5 (2.31×) | 113.0 |
| **triton** | **26.7 (2.75×)** | **37.3 (3.55×)** | **38.9 (3.59×)** | **65.8** |

순차 경로(같은 map, 같은 품질)에도 kernel 효과가 그대로 나타납니다:

| 경로 | Huginn B32 c1024 | Ouro14t B32 c4096 | Ouro26t B8 c4096 |
|---|---:|---:|---:|
| native | 118.1 | 189.3 | 132.3 |
| 물리 + fused | 127.1 (0.93×) | 74.3 (2.55×) | 81.7 (1.62×) |
| 물리 + triton | 79.0 (1.49×) | 43.4 (4.36×) | 47.9 (2.76×) |

## 3. 해석

- **물리적 공유만으로는 오히려 느려집니다.** gather는 B와 context가 커질수록 복사량이 W×B×T로 늘어 재앙적입니다
  (Huginn B32 c3072에서 1.67 s). profiler 기준으로 copy/index kernel이 1373 ms였습니다. S1과 S2는 반드시 같이 가야 합니다.
- **fused(aten)는 bias 텐서 생성과 q 재배치가 부담입니다.** 순차 경로(W=1)에서는 native보다 느린 경우도 있습니다
  (Huginn 0.9×). aten kernel이 query 행 1개에도 큰 tile을 쓰기 때문입니다.
- **triton kernel은 모든 격자에서 fused보다 빠릅니다** (1.2~2.5×). 이점은 context와 batch가 클수록 커집니다.
  history attention이 memory-bound이고 K/V tile 재사용과 split-K 병렬화가 그 영역에서 효과를 내기 때문입니다.
- V2 logical fold는 B가 커지면 native보다 느려집니다 (Huginn B32 0.80×, Ouro B32 0.68×). V2 시스템의 이점은 B=1
  latency에 한정되어 있었고, V3에서는 그 한계가 사라졌습니다.
