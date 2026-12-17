# LF V3 — KV 계약: 물리적 공유 map과 공유만의 손실 (K0/K1/K2)

상태: **실측**. dev role, panel별 32 docs, scored 256 tokens/doc (nat 8192, sol 3014~3284 tokens). 전체 표는
`analysis/lf_v3/tables.md`, 원 집계는 `analysis/lf_v3/k1_dev.json`, `k2_dev.json`입니다.

## 1. 구현한 것 (논리적 흉내가 아닌 물리적 공유)

- `src/loopfold/lf_v3_engine.py::PhysEngine`: core layer마다 **P개의 bank만 할당**합니다. P는 map이 실제로 저장하는 depth 수로, Huginn 1 / Ouro 2 / Dory 1입니다.
  현재 token의 각 loop K/V는 작은 scratch `[L, D, B, nkv, hd]`에만 둡니다. token이 끝나면 `bank p ← scratch[src[p]]`
  한 번만 commit합니다. 공유되지 않는 per-loop bank는 **존재하지 않습니다** (`Kcore = None`).
- 각 lane은 자기 map의 bank 하나에서 history(< pos)를 읽고, 자기 현재 K/V(self term)와 split-softmax로 합칩니다.
- 검증 (`tests/test_lf_v3_engine.py`, 실제 checkpoint):
  1. full map에서는 기존 native Engine과 같습니다 (fused / triton / math / gather 모두).
  2. primary map에서는 "native engine + 매 token 뒤 bank 덮어쓰기"의 논리적 구현과 같습니다. 메모리 비율은 정확히 P/D입니다.
  3. Dory의 물리적 last map은 저자 HF 구현의 `recurrent_kv_cache_mode="last_loop"`와 같습니다.

## 2. Primary protocol

prompt도 **같은 map으로 token마다 순차 처리**합니다 (`mapseq`). 그래서 decode history는 같은 map의 실제 실행 결과입니다.
기준은 두 가지입니다.
- N: native full-KV 모델. KL, PPL, top-1, hidden은 모두 N 대비입니다.
- M: native same-map 순차 모델. 같은 map에서 정확히 D loop를 돈 결과입니다.

`map_kl` = KL(N‖M)이 **공유만의 손실**(sharing-only loss)입니다.

| 모델 | primary map | P/D (core KV) | 공유만의 손실 nat KL (PPL 배율) | sol KL (PPL 배율) |
|---|---|---|---|---|
| Huginn | last [31]*32 | 1/32 | 4.42e-3 (×1.0029) | 6.30e-4 (×1.0013) |
| Ouro-1.4B-thinking | first+last [0,3,3,3] | 2/4 | 4.86e-2 (×1.0273) | 1.51e-2 (×1.0102) |
| Ouro-2.6B-thinking | first+last [0,3,3,3] | 2/4 | 4.07e-2 (×1.0225) | 1.14e-2 (×1.0112) |
| Dory | last [3,3,3,3] | 1/4 | 3.70e-3 (×1.0010) | 7.29e-3 (×0.9993) |

## 3. 공유 map에서 fold는 정확히 serial이다

세 모델 모두 loop별 depth conditioning이 없습니다. 그래서 **같은 bank를 읽는 loop는 같은 함수 F**입니다.
cold(상수) lane에 Jacobi를 쓰면 round k가 끝났을 때 앞의 k개 lane만 정확하고, 나머지 lane은 모두 `F^k(anchor)`입니다.
따라서 W lane, K round window의 commit 결과는 **K loop를 serial로 돈 것과 같은 함수**입니다. 실측으로 확인됐습니다.

| Huginn, last map, nat dev | F/token | KL vs full |
|---|---:|---:|
| `8:2+` (fold) | 8 | 2.61e-2 |
| `s24/1:1+` (마지막 8 loop serial) | 8 | 2.61e-2 |
| `s16/4:2+` | 8 | 2.61e-2 |
| `4:2+` (fold) | 16 | 5.56e-3 |
| `s16/1:1+` (16 loop serial) | 16 | 5.56e-3 |

- Dory도 `4:2` = `s2/1:1+`입니다 (5.50e-3 / 5.46e-3, 차이는 bf16 잡음 수준).
- C2 trace에서는 같은 입력을 받은 lane의 출력 차이가 **정확히 0**이었습니다 (`same_function_maxrel = 0`, `analysis/lf_v3/c2_ceiling.json`).
- 이것이 V2에서 Huginn W8K2가 suffix8과 같았던 이유(V2 비율 .999)의 직접적인 설명입니다.

## 4. full KV보다 공유 map이 나은 구간 (Huginn)

같은 F 예산에서 V2의 full-KV fold와 비교합니다. full-KV에서는 건너뛴 loop의 bank에 근사 state의 K/V가 쌓입니다.
last map에서는 모든 loop가 가장 수렴한 lane이 쓴 bank를 읽습니다.

| Huginn F=8 | nat KL | sol KL |
|---|---:|---:|
| V2 full-KV `8:2+` | 6.05e-2 | 4.87e-2 |
| V3 last map `8:2+` (= p8) | **2.61e-2** | **1.79e-2** |

- F=8에서는 KL이 2.3~2.7배 줄고, core KV는 1/32입니다.
- F=16에서는 반대입니다. full-KV `4:2+`가 3.0e-3으로 last map의 5.56e-3보다 낫습니다.
- 즉 공유 map이 언제나 품질 손해인 것은 아니고, **저예산 schedule에서는 이득**입니다.

## 5. Ouro: 같은 메모리에서 읽기 배정 바꾸기 (K2, 부정적)

first+last는 bank {0,3}만 저장하면 됩니다. 그래서 loop 1,2가 어느 bank를 읽을지는 메모리 비용 없이 고를 수 있습니다.

| ouro14t seq, nat dev | KL vs full |
|---|---:|
| [0,3,3,3] (primary) | **4.86e-2** |
| [0,0,3,3] | 7.10e-2 |
| [0,0,0,3] | 2.38e-1 |
| [1,1,3,3] | 3.16 (붕괴) |
| [3,3,3,3] (last only) | 4.30 (붕괴) |
| 참고: [0,1,3,3] (P=3) | 1.17e-2 |

- **primary가 P=2 안에서 최적의 읽기 배정**입니다.
- loop 0은 반드시 자기 bank가 필요합니다 (first를 빼면 붕괴합니다).
- bank 1을 하나 더 저장하면(P=3) 손실이 1/4로 줄어듭니다.
- ouro26t도 같은 순서입니다.

## 6. Prefill 규약의 영향

natx는 chunk prefill에서 loop마다 자기 K/V를 쓰고 source depth만 저장하는 방식으로, Dory native와 같습니다.
mapseq(primary)와 비교합니다.

| 실행 | natx KL | mapseq KL |
|---|---:|---:|
| Huginn `8:2+` nat | 2.10e-2 | 2.61e-2 |
| Ouro26t `1:1/3:2` nat | 3.43e-2 | 3.86e-2 |

natx가 조금 낙관적입니다. 보고는 계획대로 mapseq를 기준으로 합니다.
과거 V2 방식(`natfull`, K0 wave)은 prompt에 loop별 bank를 쓰므로 decode 공유 손실만 측정합니다. historical control로만 보존합니다.

## 7. V2 corrector를 V3 map에서 쓰면

V2 corrector(`ret`, `h2`)는 full-KV 궤적에서 보정된 것입니다. primary map에서는 효과가 0이거나 음수입니다.

| ouro26t `1:1/3:2` nat | jac | ret | h2 |
|---|---:|---:|---:|
| full KV | 1.62e-2 | 1.20e-2 | 1.22e-2 |
| primary map | 3.86e-2 | 4.05e-2 | 3.88e-2 |

Dory의 `ret` prior는 primary map에서 7.05e-3 → 2.25e-1로 크게 악화됩니다 (C1).
