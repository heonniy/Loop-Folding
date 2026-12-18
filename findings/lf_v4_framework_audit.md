# LF V4 Phase 0 — 현재 framework와 기존 방법의 실측 및 감사 (dev)

모든 수치는 **실측**입니다. 품질은 V4 dev split에서 나왔습니다(nat 48문서, gsm/sol 48문서, P=256, 문서당 N=256 토큰, BF16).
- KL은 native full-depth/full-KV 모델 대비 KL(native‖arm)의 토큰 평균이고, 괄호 안은 문서 bootstrap 95% CI입니다.
- PPL은 native 대비 비율, top1은 native argmax 일치율, hid는 최종 hidden의 상대 오차입니다.
- 지연시간은 exclusive GPU(GPU 5와 GPU 4, 다른 프로세스 없음)에서 CUDA graph로 재생한 decode 1 token의 ms입니다. 단, 역사(history)는 synthetic입니다.
- 원자료: `analysis/lf_v4/p0_dev.json`, `results/lf_v4/bench/p0_*.json`
- 코드: `src/loopfold/lf_v4_rig.py`, `src/loopfold/lf_v4_engine.py`, `scripts/lf_v4_roll.py`, `scripts/lf_v4_bench.py`

## 1. 감사 결과: 실행기와 corrector 정보 흐름

| # | 문제 | 증거 (실측) | 조치 |
|---|---|---|---|
| A1 | V3 Huginn pfs 결과는 품질과 지연이 서로 다른 실행 의미에서 나왔다. 품질은 `Rig3.run`(predictor는 window 0만, corrector는 모든 window)에서, 지연은 `run_pruned` hybrid(predictor와 corrector 모두 window 0만)에서 쟀다. | 나중 window의 secant 크기는 0이 아니다(평균 상대 8.6e-3 nat, 1.08e-2 sol). 그럼에도 품질은 거의 같다: pP 1.99e-2 vs pPC 1.98e-2 (nat), 1.95e-2 vs 1.85e-2 (sol). 지연은 다르다: B8 ctx1024에서 pP 29.4 ms vs pPC 19.4 ms. | 두 의미를 `.first`(모든 window)와 `.fc`(window 0만)로 명시적으로 분리했다. 이제 품질과 지연을 같은 의미로 보고한다. 정확도 차이는 작으므로 V3의 결론(pfs ≈ 0.020)은 유지된다. |
| A2 | V3 Huginn `lx` KV 보정은 fold schedule에서 no-op이었다. 투영 입력 `xf`가 마지막 lane 입력 `xc[D-1]`과 같아서 보정량이 0이 된다. | `lx` = `jac`이 비트 단위로 같다: 2.36e-2 / 2.25e-2. | 마지막 loop에 **실제로 평가된 입력**(`evin[D-1]`)을 쓰는 `lxe`를 추가했다. r8 기준 KL 2.36e-2 → 2.18e-2 (nat), 2.25e-2 → 1.99e-2 (sol), 약 8–12% 개선. |
| A3 | 선택한 depth만 평가하는 schedule이 없었다. 그래서 Ouro loop-skipping 대조군을 실행기 수준에서 표현할 수 없었다. | — | `path:i,j,...`를 추가했다. 건너뛴 depth는 state를 carry한다. KV map이 평가되지 않은 depth를 읽으면 `check_map`이 assert로 막는다(테스트 포함). |
| A4 | Pruned 실행기가 unique lane마다 backbone을 한 번씩 호출했다. 작은 B에서는 launch-bound라서, Ouro `1:1/3:1`(2 round)이 `path:0,1,3`(3 round)과 지연이 같았다(23.2 vs 23.1 ms, ouro26t B1). | bench | `PhysEngine4`를 추가했다. 임의 depth 목록의 lane을 grouped call 한 번으로 실행하고, 같은 bank를 읽는 lane끼리는 attention을 공유한다. `run_pruned(grouped=True)`를 통해 실행한다. |
| A5 | Dory pruned의 bench parity가 약 1.0으로 나왔다. | 원인은 grouped와 single-lane BF16 GEMM 사이 약 2e-3 차이를 synthetic random history가 증폭한 것이다. 실제 문서에서는 full과 pruned가 일치한다(KL 8.50e-3 vs 8.66e-3, top1 0.938 vs 0.941). | 버그가 아니다. Synthetic history에서는 chaotic하게 증폭된다는 점을 bench 주석과 이 보고서에 기록했다. 품질 parity는 rollout으로 확인한다. |

추가 테스트 `tests/test_lf_v4_exec.py`는 모두 통과했다(GPU, 실제 checkpoint, Huginn/Ouro14t 4개와 Dory 1개).
- `run`, `run_pruned`, `run_pruned(grouped)`가 내는 logits와 committed bank가 같다.
- `path:0,3`이 명시적 합성 F_3(F_0(h0))과 같다.
- `.first`는 나중 window에 secant 보정을 남기고, `.fc`는 남기지 않는다.

## 2. 품질 frontier (dev, KL 평균 [95% CI], F = 순차 backbone round 수)

### Huginn (D=32, primary map = last)

| 방법 | F | KL nat | KL sol | top1 nat | 비고 |
|---|---:|---|---|---:|---|
| fullt (모든 depth의 exact KV) | 32 | 3.9e-4 | 3.3e-4 | 0.991 | 상한 |
| seq (last map, 32 loop) | 32 | 1.96e-3 [1.0e-3, 3.0e-3] | 6.2e-4 | 0.987 | deployable full depth |
| r16 / r16+lxe | 16 | 2.56e-3 / 2.53e-3 | 1.45e-3 / 1.40e-3 | 0.981 | |
| r11 / +lxe | 11 | 7.9e-3 / 7.2e-3 | 6.8e-3 / 6.3e-3 | 0.964 | |
| r10 / +lxe | 10 | 1.10e-2 / 1.00e-2 | 9.9e-3 / 9.2e-3 | 0.954 | |
| r9 / +lxe | 9 | 1.59e-2 / 1.43e-2 | 1.44e-2 / 1.32e-2 | 0.944 | |
| r8 / +lxe | 8 | 2.36e-2 / 2.18e-2 | 2.25e-2 / 1.99e-2 | 0.928 | |
| w8k2 jac (= r8) / pPC / pP | 8 | 2.36e-2 / 1.98e-2 / 1.99e-2 | 2.25e-2 / 1.85e-2 / 1.95e-2 | | pfs |
| v2w4k2 (V2, full map) | 16 | 4.6e-3 | 4.7e-3 | 0.972 | |
| v2w8k2 (V2) | 8 | 6.35e-2 | 6.72e-2 | 0.886 | |
| native depth 16 / 8 | 16 / 8 | 8.2e-3 / 9.8e-2 | 1.57e-2 / 1.41e-1 | | native truncation |

### Ouro (D=4, primary map = 0_1_3_3)

| 방법 | F | ouro14t nat | ouro14t sol | ouro26t nat | ouro26t sol |
|---|---:|---|---|---|---|
| fullt | 4 | 8.3e-4 | 4.3e-4 | 7.5e-4 | 3.7e-4 |
| seq (0_1_3_3) | 4 | 1.15e-2 | 5.4e-3 | 1.21e-2 | 4.3e-3 |
| seqP2 (0_3_3_3) | 4 | 4.59e-2 | 2.08e-2 | 4.49e-2 | 1.58e-2 |
| path:0,1,3 | 3 | 2.63e-2 | 8.8e-3 | (진행 중) | 4.9e-3 |
| native depth 3 | 3 | 3.35e-2 | 1.07e-2 | 2.55e-2 | 5.0e-3 |
| 1:1/3:1 (s13_11) | 2 | 1.54e-1 | 3.91e-2 | — | — |
| path:0,3 | 2 | 1.51e-1 | 4.11e-2 | 8.5e-2 | 2.10e-2 |
| native depth 2 | 2 | 3.15e-1 | 6.25e-2 | 1.88e-1 | 2.79e-2 |
| w4k2 (cold Jacobi, 2 round) | 2 | — | **2.31** | — | — |

- Ouro `w4k2`의 최종 상태는 F_3(F_2(h0))이다. Embedding에서 바로 loop 2와 3만 통과하므로 붕괴한다. 실행기 오류가 아니라 cold Jacobi 2 round의 정의상 결과다.

### Dory (D=4, primary map = last)

| 방법 | F | KL nat | KL sol | top1 nat |
|---|---:|---|---|---:|
| fullt | 4 | 2.12e-3 | 1.11e-3 | 0.980 |
| seq (last) | 4 | 4.02e-3 [2.6e-3, 6.5e-3] | 5.69e-3 [4.3e-3, 7.5e-3] | 0.972 |
| p3 (serial 3 loop, last) | 3 | 4.08e-3 | 5.37e-3 | 0.973 |
| w4k2 (2 round; last map이라 serial 2 loop과 같음) | 2 | 5.03e-3 [3.9e-3, 7.2e-3] | 7.93e-3 [5.9e-3, 1.0e-2] | 0.969 |
| v2w4k2 (full map) | 2 | 5.01e-3 | 7.07e-3 | 0.971 |
| v2w4k1 (1 round) | 1 | 3.51e-2 | 8.82e-2 | 0.916 |
| native depth 2 / 3 | 2 / 3 | 6.7e-3 / 2.9e-3 | 1.61e-2 / 4.2e-3 | |

## 3. 지연시간과 메모리 (exclusive GPU, ms/token; B = 1, 8, 32)

| model, ctx | 방법 | B1 | B8 | B32 | KV GB @B32 |
|---|---|---:|---:|---:|---:|
| Huginn 1024 | native | 51.3 | 68.9 | 118.2 | 107.0 |
| | seq (last) | 46.1 | 57.4 | 79.4 | 6.6 |
| | r16 | 23.9 | 28.5 | 41.6 | 6.6 |
| | r10 | 15.6 | 19.5 | 27.4 | 6.6 |
| | r8 / r8+lxe | 12.8 / 13.3 | 16.1 / 16.5 | 22.7 / 23.3 | 6.6 |
| | pPC (pfs, window 0) / pP (모든 window) | 15.1 / 21.8 | 19.4 / 29.4 | 28.0 / 42.5 | 6.6 |
| Huginn 3072 | native | 62.7 | 98.2 | OOM | — |
| | r10 | 16.5 | 23.3 | 44.6 | 16.9 |
| Ouro14t 1024 | native | 21.5 | 32.8 | 70.1 | 30.8 |
| | seq | 15.6 | 19.4 | 26.0 | 23.3 |
| | path:0,1,3 / s13_11 | 11.7 / 11.7 | 14.6 / 14.6 | 19.6 / 19.6 | 23.3 |
| | path:0,3 | 7.8 | 9.7 | 13.1 | 15.7 |
| Ouro26t 4096 | native | 72.9 | 132.4 | OOM(B32) | — |
| | seq | 32.3 | 48.3 | OOM(B32) | 77.7@B16 |
| Dory 1024 | native | 33.0 | 36.9 | 39.5 | 15.1 |
| | seq (last) | 28.5 | 32.3 | 36.7 | 5.7 |
| | w4k2 (2 round) | 17.1 | 19.3 | 21.8 | 5.7 |
| Dory 4096 | native / w4k2 | 49.8 / 21.9 | 54.3 / 23.2 | 57.2 / 25.8 | 51.1 / 19.2 |

## 4. Phase 0 결론 (Phase 1–3 설계의 출발점)

1. **Huginn**
   - 정확도–지연 frontier에서 지배적인 것은 last map 위의 **depth 축소(serial r loop)**다. V3의 pfs/fold corrector가 아니다. pPC(15.1 ms, KL 1.98e-2)는 같은 지연의 r9(14.3 ms, 1.59e-2)나 r10(15.6 ms, 1.10e-2)보다 나쁘다.
   - 고친 `lxe`는 r8–r11에서 KL을 일관되게 8–12% 줄이고, 비용은 약 +0.5 ms이다.
   - 같은 depth의 native truncation(native depth 8: 9.8e-2)보다 last-map r8(2.36e-2)이 4배 좋다. 수렴된 history(KV)가 얕은 계산을 고정해 주는 효과(history anchoring)로 보인다.
2. **Ouro**
   - Shared map 자체의 비용이 크다. seq 1.15e-2는 fullt 8e-4의 약 14배다.
   - 2 round 방법(path03, s13_11)은 seq보다 13배 나쁘다(0.15).
   - 3 round인 `path:0,1,3`(2.6e-2)은 native depth 3(3.35e-2)보다 좋지만 seq의 2.3배다.
3. **Dory**: 2 round(w4k2 = serial 2 loop)가 4-loop seq와 CI 안에서 같다. 1 round는 부족하다(3.5e-2).
4. **Batch 동작**
   - Huginn은 last map 덕분에 KV가 B32 기준 107 GB에서 6.6 GB로 줄어 ctx3072, B32가 가능하다(native는 B16부터 OOM).
   - V2 logical 실행기(v2w8k2)는 B32에서 native보다 느리다(147 vs 118 ms). Physical KV는 필수다.
