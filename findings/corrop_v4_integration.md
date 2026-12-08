# corrop-v4 A3/C4/C5/A1 — 통합: 품질 × 실제 BF16 지연 × AR pilot

## 1. 실제 BF16 timing (C5; `scripts/corrop_v4_benchmark.py`, `results/corrop_v4/C/bench_*.json`)

**측정 방법**

- 하드웨어 / 소프트웨어: H200 단독 GPU (다른 job과 co-location 없음, GPU 3 / 6 전용), torch 2.6, bf16, CUDA graph.
- 반복: 128 decode step × 3 rep, warm 16.
- total은 한 decode token의 전체 비용이다: embedding / prelude + body + coda / final norm + LM head.
- body는 실제 품질 평가와 같은 구현이다.
  - `BMethod` 등을 batched replica로 다시 구현했다.
  - parity: Huginn은 body / kernel 모두 0.0이다. Ouro는 kernel 2e-8, body ≈ 1%다. Dory body는 1.1%다.
  - Ouro / Dory body 차이는 grouped와 sequential bf16 수치 차이다.
- timing은 depth별 bank를 가진 engine에서 측정했다.
  - 공유 KV도 같은 attention 연산량을 읽으므로 지연은 같다.
  - 메모리는 정책별로 해석적으로 계산한다 (kv_bytes_per_token).

**Huginn** (native graph: ctx 512 B1 49.1 ms, B16 70.4 ms; ctx 2048 B1 57.5 ms, B16 110.4 ms)

native 대비 속도:

| item | 순차 depth | ctx512 B1 | B4 | B16 | ctx2048 B1 | B4 | B16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| suf12 | 12 | 2.52 | 2.52 | 2.53 | 2.53 | 2.53 | 2.53 |
| suf16 | 16 | 1.93 | 1.93 | 1.94 | 1.94 | 1.94 | 1.94 |
| suf18 | 18 | 1.73 | 1.73 | 1.73 | 1.73 | 1.73 | 1.73 |
| suf20 | 20 | 1.57 | 1.57 | 1.57 | 1.57 | 1.57 | 1.57 |
| suf24 | 24 | 1.32 | 1.32 | 1.32 | 1.32 | 1.32 | 1.32 |
| t16 (≡ suf18 품질) | 18 | 1.65 | 1.55 | 1.24 | 1.58 | 1.31 | **0.98** |
| t12b (≡ suf14 품질) | 14 | 2.03 | 1.83 | 1.33 | 1.90 | 1.44 | **0.98** |
| E1R | 9 | 2.84 | 2.38 | 1.60 | 2.61 | 1.69 | 1.06 |
| t8 | 11 | 2.54 | 2.30 | 1.72 | 2.39 | 1.83 | 1.27 |

- **suffix path는 B와 context에 무관하게 거의 32/L배다.** 병렬 lane 비용이 없다.
- grouped 일정 (t16, t12b, E1R)은 B와 ctx가 커지면 grouped call 비용이 커져 이득이 사라진다 (B16 ctx2048에서 t16 0.98×).
  - 품질은 같은 순차 depth의 suffix와 정확히 같다 (`findings/corrop_v4_cache.md` §3).
  - 따라서 **Huginn에서 parallel window / protected-tail 일정은 같은 품질의 suffix path에 모든 B / ctx에서 지배된다.**
- KV 메모리 (bf16, Huginn, per token):

  | 정책 | bytes / token | ctx 2048 × B16 |
  |---|---:|---:|
  | full | 2.79 MB | 91.4 GB |
  | first2_last | 0.34 MB | |
  | first_last | 0.25 MB | |
  | last | 0.17 MB | 5.5 GB (1/16.5) |

- ctx 4096은 Huginn native context 한계 (4096) 때문에 ctx 4000으로 실행했다 (§RUN_STATUS 실패 기록).

  **ctx 4000** (`bench_huginn_c4000.json`, native B1 67.9 ms, B4 79.8 ms; B16은 full per-loop KV engine OOM):

  | item | B1 | B4 |
  |---|---:|---:|
  | suf12 | 2.53 | 2.53 |
  | suf16 | 1.94 | 1.94 |
  | suf20 | 1.57 | 1.57 |
  | suf24 | 1.38 | 1.32 |
  | t16 | 1.52 | 1.17 |
  | t12b | 1.77 | 1.23 |
  | t8 (Jacobi) | 2.25 | 1.56 |
  | t8w (WhdOp, 실제 적합 계수) | 2.12 | 1.49 |

  - 긴 context에서도 결론은 같다. suffix는 32/L배를 유지하고, grouped 일정은 B가 커지면 이득을 잃는다.
  - 실제 적합 WhdOp의 operator 비용은 같은 일정 Jacobi 대비 B1에서 6%, B4에서 5%다 (kernel / body parity 0.0).
  - 다만 WhdOp는 A2에서 품질로 이미 탈락했으므로, 이 수치는 계획의 "실제 operator timing" 기록용이다.

(Ouro / Dory timing은 아래 §3에 기록)

## 2. Huginn 통합 판단

**품질 (C4 test, last KV)과 지연 (ctx 512, B1)**

| 선택 | 속도 | mm | p95 KL | AR same-pred |
|---|---:|---:|---:|---:|
| nat\|last | 1.00× (메모리만 1/16.5) | 0.26% | 6.2e-4 | 0.90 |
| suf20\|last | 1.57× | 0.30% | 7.5e-4 | 0.88 |
| suf16\|last | 1.93× | 0.51% | 1.6e-3 | 0.90 |
| suf14\|last | ≈ 2.2× (suf12 / 16 사이, 미측정) | 0.73% | 3.1e-3 | 0.92 |
| suf12\|last | 2.52× | 1.12% | 7.1e-3 | 0.86 |

- operator (WhdOp)는 A2에서 탈락했다. Jacobi 계열 일정은 shared KV에서 suffix path로 환원되고 실제 지연은 더 나쁘다.
- 따라서 Huginn의 품질-지연 frontier는 **"last KV 공유 + suffix depth 수 선택"**이다.
- 계획의 경고대로, 이것은 KV 공유와 depth 축소 (기존 기법)의 조합이다. 새로운 correction 기법이라는 주장은 하지 않는다.
- correction 연구 관점의 결론:
  - Huginn은 관측 가능한 정보로 Jacobi를 이기는 cheap operator가 발견되지 않았다 (B1 / A2).
  - shared KV에서는 병렬 lane 자체가 무의미해진다.

## 3. Ouro / Dory

### 3.1 Ouro 지연 (`bench_ouro14t.json`, `bench_ouro26t.json`; native 대비 속도)

| item | 순차 round | 14t B1 c2048 | 14t B16 c2048 | 26t B1 c2048 | 26t B16 c2048 | 26t B1 c4096 | 26t B16 c4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| native (ms) | 4 | 25.9 | 60.3 | 51.6 | 120.5 | 71.8 | 200.3 |
| s13_12 + ret | 3 | 1.11 | 0.70 | 1.13 | 0.70 | 1.11 | 0.64 |
| s13_12K + ret (unfused) | 4 | 0.87 | 0.59 | 0.88 | 0.59 | 0.87 | 0.55 |
| s112 + ret | 3 | 1.25 | 1.08 | 1.25 | 1.09 | 1.25 | 1.05 |
| 3-loop path (p023) | 3 | 1.33 | 1.33 | 1.33 | 1.33 | 1.33 | 1.33 |

- 두 모델의 지연 구조는 같다. 3-lane grouped call이 B와 ctx에 따라 비싸진다.
- **fused deferred refresh (비용 proxy, `--fuse_refresh`)**: `^K`의 refresh를 다음 token의 첫 W=1 call과 2-lane grouped call로 합친다. 순차 round는 3으로 돌아간다.

  (`bench_ouro{14t,26t}_fuse.json`, `bench_ouro{14t,26t}_fuse_s112.json`; ctx 2048, native 대비 속도; 품질은 test replay KL / mm)

  | item | 품질 14t | 14t B1 | B4 | B16 | 품질 26t | 26t B1 | B4 | B16 |
  |---|---|---:|---:|---:|---|---:|---:|---:|
  | p023 (3-loop path) | 1.05e-2 / 3.32% | 1.33 | 1.33 | 1.33 | 6.17e-3 / 2.38% | 1.33 | 1.33 | 1.33 |
  | s13_12 + ret (gate 실패) | 6.12e-3 / 2.31% | 1.11 | 0.97 | 0.70 | 3.44e-3 / 1.64% | 1.13 | 0.97 | 0.70 |
  | s13_12K + ret, unfused | 3.86e-3 / 1.82% | 0.87 | 0.78 | 0.59 | 2.15e-3 / 1.39% | 0.88 | 0.78 | 0.60 |
  | **s13_12K + ret, fused proxy** | (= 위) | **1.06** | 0.92 | 0.62 | (= 위) | **1.08** | 0.92 | 0.64 |
  | s112 + ret | 1.11e-2 / 3.23% | 1.25 | 1.23 | 1.08 | 4.71e-3 / 1.96% | 1.25 | 1.23 | 1.08 |
  | s112K + ret, unfused | 6.49e-3 / 2.32% | 0.95 | 0.94 | 0.85 | 2.95e-3 / 1.52% | 0.95 | 0.94 | 0.85 |
  | **s112K + ret, fused proxy** | (= 위) | **1.19** | **1.15** | 0.92 | (= 위) | **1.19** | **1.15** | 0.92 |

  - fused proxy는 unfused 대비 B1에서 +0.2× 정도를 회복한다.
    - s13_12K: B1 1.06–1.10× (ctx 512–4096), B4 0.83–1.09×.
    - s112K: B1 1.19–1.20×, B4 1.10–1.22×.
    - B16에서는 grouped call 비용 때문에 native보다 느리다.
  - parity: fused body는 unfused 대비 1.9–3.0% (bf16 grouped 수치). refresh 값 자체는 같다.
  - 품질-지연 해석 (B1–B4):
    - s13_12K-fused는 native보다 약간 빠르면서 (1.06–1.08×) test KL이 exact-prefix 수준이다. 26t는 AR에서도 native와 같다 (0.48).
    - s112K-fused는 1.15–1.19×로 더 빠르다. 26t replay gate는 통과했지만 AR 점추정이 −12 pp다 (§4). 14t는 KL 기준 (.006)을 넘는다.
    - 3-loop path는 1.33×이지만 품질이 가장 나쁘다.
  - **한계:** 이것은 같은 shape의 2-lane grouped call로 비용을 잰 proxy다 (bank a, a+1을 읽음). 실제 구현에는 비연속 bank (0, D−1) group context가 필요하고, 그 구현과 측정은 하지 않았다.
  - s112 측정의 B1 ctx 512 행 (26t)은 같은 행의 p023이 1.18×로 다른 모든 행 (1.33×)과 달라 측정 잡음으로 보고 표에서 제외했다. 원 JSON에는 그대로 있다.

### 3.2 Dory 지연 (`bench_dory.json`)

| item | loops | B1 c512 | B16 c512 | B1 c2048 | B16 c2048 | B1 c4096 | B16 c4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| native (ms) | 4 | 29.5 | 35.8 | 38.1 | 44.6 | 49.4 | 55.9 |
| p23 (= s31 = t1 품질) | 2 | 1.71 | 1.71 | 1.71 | 1.71 | 1.71 | 1.71 |
| s31 (Jacobi window) | 2 round | 1.66 | 1.68 | 1.68 | 1.66 | 1.68 | 1.64 |
| w4K2 | 2 round | 1.61 | 1.64 | 1.63 | 1.57 | 1.64 | 1.52 |
| p123 | 3 | 1.26 | 1.26 | 1.26 | 1.26 | 1.26 | 1.26 |

- Dory도 같은 품질의 Jacobi window (s31)가 path (p23)보다 약간 느리다. path가 지배한다.
- 장문 (1024 tokens) 품질 기준으로는 p123 (1.26×)이 필요하다 (`findings/corrop_v4_cache.md` §4.1).

## 4. A1 bounded AR pilot (free-running, greedy, `scripts/corrop_v4_ar.py`)

**공통**

- 입력: v4 ar split (MMLU-Pro / MMLU-Pro-M 각 25).
- 생성: 같은 prompt, max_new 1024, 같은 grader.
- native full arm은 같은 engine의 row 0이다. native 대 저장된 reference의 prefix 일치를 sanity로 기록한다.
- eager per-row loop on shared GPU이므로 지연 측정이 아니다. 지연은 §1의 benchmark를 쓴다.

### Huginn (50 problems; tags pilot + pilotx + knee)

| arm | 정확도 | Δacc vs native | flips (−/+) | identical | same pred | 첫 분기 중앙값 | 길이 | cap 비율 | calls/token |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| native (full) | 0.120 | | | | | | 319 | 0.14 | 32 |
| nat\|last | 0.120 | 0.000 | 1 / 1 | 0.44 | 0.90 | 79.5 | 311 | 0.12 | 32 |
| suf20\|last | 0.140 | +0.020 | 1 / 2 | 0.34 | 0.88 | 66 | 328 | 0.14 | 20 |
| t16\|last | 0.120 | 0.000 | 1 / 1 | 0.30 | 0.90 | 46 | 326 | 0.18 | 48 |
| suf16\|last | 0.100 | −0.020 | 1 / 0 | 0.40 | 0.90 | 68 | 324 | 0.16 | 16 |
| suf14\|last | 0.180 | +0.060 | 0 / 3 | 0.32 | 0.92 | 44.5 | 315 | 0.16 | 14 |
| suf12\|last | 0.100 | −0.020 | 1 / 0 | 0.22 | 0.86 | 42 | 331 | 0.16 | 12 |
| suf16\|full | 0.140 | +0.020 | 0 / 1 | 0.18 | 0.86 | 29.5 | 310 | 0.14 | 16 |

- **한계: Huginn native의 MMLU-Pro free-running 정확도가 12%로 10지선다 chance 근처다.**
  - 정확도 차이 (모두 ±2 pp, suf14 +6 pp는 3 flip)는 방법 비교에 정보가 거의 없다.
  - 계획 목표 (≤ 2 pp point loss)는 형식상 모든 arm이 만족하지만, 이것을 품질 보존의 근거로 쓰지 않는다.
- 정보가 있는 지표는 native 대비 일관성이다:
  - **identical 비율**: last KV suf16 0.40 vs full KV suf16 0.18. AR에서도 last KV가 full보다 native 궤적을 훨씬 잘 유지한다 (replay 결과와 일치).
  - 공유만 한 nat|last도 44%만 완전히 같고, 최종 답은 90%가 같다.
  - depth를 줄이면 identical이 단조롭게 감소한다 (suf20 0.34, suf14 0.32, suf12 0.22).
  - 최종 답 일치는 0.86–0.92에서 큰 차이가 없다.
- 길이 / truncation (cap 0.12–0.18)은 native (0.14)와 비슷하다. 반복이나 퇴화의 증거는 없다.

### Dory (50 problems; tags pilot + pilotx + pilotx2 + pilotp123)

| arm | 정확도 | Δacc vs native | flips (−/+) | same pred | 첫 분기 중앙값 | cap 비율 | calls/token |
|---|---:|---:|---|---:|---:|---:|---:|
| native (full) | 0.620 | | | | | 1.00 | 4 |
| p23 \| full | 0.640 | +0.020 | 1 / 2 | 0.86 | 95 | 1.00 | 2 |
| nat \| first2_last | 0.660 | +0.040 | 2 / 4 | 0.82 | 135 | 1.00 | 4 |
| p123 \| full | 0.680 | +0.060 | 3 / 6 | 0.76 | 102.5 | 1.00 | 3 |

- **모든 출력이 1024 cap에 닿는다.** Dory의 추론이 1024 tokens보다 길다 (reference도 1536 cap).
  - 정답 추출은 잘린 출력의 마지막 선택지 표기로 한다.
  - 따라서 정확도는 약한 신호이고, 차이는 모두 ±2 flip 수준이다.
- identical 비율은 모든 arm에서 0이다. 1024 tokens 안에서 native와 완전히 같은 생성은 없다.
- replay의 장문 drift (p23 256 이후 KL 4–6e-3)가 AR 최종 답 일치 (0.86)를 크게 해치지는 않았다.
- p123은 replay KL이 p23의 0.27배인데도 same-pred가 0.76으로 더 낮다.
  - cap에서 잘린 출력의 마지막 선택지 표기를 비교하므로, 분기 후 몇 token의 차이로 최종 답 추출이 바뀐다.
  - 따라서 이 AR 지표로는 p23과 p123의 우열을 가릴 수 없다. 장문 판단은 replay (§cache 4.1)를 따른다.

### Ouro14t (50 problems; `^K` 품질 gate 통과 후 실행; tags pilotK + pilotKx + pilotKp)

| arm | 정확도 | Δacc vs native | flips (−/+) | same pred | 첫 분기 중앙값 | 길이 | cap 비율 | evals/token |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| native (full) | 0.340 | | | | | 887 | 0.66 | 4 |
| p023 (3-loop path) | 0.340 | 0.000 | 2 / 2 | 0.86 | 34.5 | 884 | 0.64 | 3 |
| **s13_12K + ret** | 0.380 | +0.040 | 2 / 4 | 0.84 | 42 | 880 | 0.60 | 8 (3 + 4 lanes, refresh 1) |

- 계획 목표 (≤ 2 pp point loss)를 형식상 만족한다. 50문제 pilot이므로 품질 보존의 증거로 쓰지 않는다.
- 첫 분기 위치는 `^K`가 p023보다 늦다 (42 vs 34.5). replay KL 순서 (0.37배)와 같은 방향이다.
- 지연: `^K`는 현재 실행기에서 native보다 느리다 (B1 0.87×). fused proxy는 §3.1에 있다.
- flip 10건 (s13_12K 6, p023 4)은 모두 한쪽이 1024 cap에 닿은 경우다. 아래 Ouro26t 점검과 같은 truncation 효과다.
- Ouro의 계획 후보 (no-K s13_12)는 cache gate에 실패해 AR을 실행하지 않았다.

### Ouro26t (50 problems; `^K` cal gate 통과 후 실행; tags pilotK50 + pilots112K)

| arm | 정확도 | Δacc vs native | flips (−/+) | same pred | 첫 분기 중앙값 | 길이 | cap 비율 | evals/token |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| native (full) | 0.480 | | | | | 858 | 0.52 | 4 |
| p023 (3-loop path) | 0.400 | −0.080 | 6 / 2 | 0.84 | 46.5 | 862 | 0.60 | 3 |
| **s13_12K + ret** | 0.480 | 0.000 | 4 / 4 | 0.84 | 60.5 | 842 | 0.54 | 8 |
| s112K + ret | 0.360 | **−0.120** | 9 / 3 | 0.76 | 57 | 864 | 0.62 | 5 |

- s13_12K는 계획 목표 (≤ 2 pp point loss)를 만족한다. p023과 s112K는 점추정에서 만족하지 못한다.
  - s112K: 26t test replay gate는 통과했다 (p013 대비 0.55). fused proxy에서는 B1–B4에서 native보다 빠르다 (§3.1).
  - 그래서 AR에 추가했으나, 점추정 −12 pp로 목표에 미달했다. sign test p ≈ 0.15 (9 / 3 flips)로 유의하지는 않다.
- **실패 점검 (계획: "failure triggers inspection").** 세 arm의 flip 28건 중 27건은 한쪽이 1024 cap에 닿은 경우다.
  - s112K 손실 9건 중 8건: native가 548–1020 tokens에서 정상 종료한 문제에서 근사 arm이 1024에서 잘렸다.
  - 즉 AR 차이의 주원인은 생성 길이가 조금 늘어 cap에서 잘리는 truncation이다. 답 내용이 틀어진 경우는 드물다.
  - Ouro의 MMLU-Pro 추론 길이 (native cap 비율 0.52–0.66)에 비해 1024 예산이 빠듯하다. 이 pilot의 정확도 차이는 예산 효과와 섞여 있다.
- **truncation 진단 (`a1_ar_ouro26t_trunc2048.jobs`).** 위에서 s112K / s13_12K 중 하나라도 뒤집힌 14 uid를 max_new 2048로 다시 생성했다. 세 arm을 같은 조건으로 돌렸다.

  | arm | 정답 (1024) | 정답 (2048) | 2048에서도 cap |
  |---|---:|---:|---:|
  | native | 9 / 14 | 14 / 14 | 0 |
  | s13_12K | 9 / 14 | 13 / 14 | 1 |
  | s112K | 3 / 14 | 12 / 14 | 3 |

  - 예산을 늘리면 이 uid들에서 s112K의 native 대비 손실이 −6에서 −2로 줄어든다. 차이의 대부분은 truncation이었다.
  - 다만 s112K는 생성 길이를 실제로 늘린다 (1600–2048 tokens가 여러 건). 이것은 token당 속도 이득을 깎는 실제 비용이다.
  - 이 uid 집합은 flip 기준으로 고른 진단용이다. 50문제 정확도 추정을 대체하지 않는다.
- 결론:
  - Ouro26t에서 `s13_12K`는 replay (test KL = exact-prefix)와 AR 모두에서 native와 구별되지 않는다.
  - `s112K`는 truncation 보정 후 손실이 작지만, 생성 길이 증가가 있다. 후보로 확정하지 않는다 (보류).
