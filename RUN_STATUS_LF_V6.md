# RUN STATUS — LF V6 (완료, 2026-12-22)

- 계획: `docs/LF_V6_ROBUST_FOLDING_DIRECTION_AWARE_KV.md` (90c8636), AGENTS 등록 9e60789. V5(7b4a95c)는 historical이다.
- 브랜치: `exp/cat1f-error-profiling-h200`. namespace: `scripts/lf_v6_*`, `src/loopfold/lf_v6_*`, `configs/lf_v6`, `analysis/lf_v6`, `results/lf_v6`, `$LF_RAW/lf_v6`.
- GPU: 물리 GPU 0–5만 사용한다(queue driver가 6/7을 거부). GPU 6/7은 다른 사용자의 작업이 쓰고 있으며 건드리지 않는다.
- 연구자 소유 24h loop_model 실행(20261220T222822)은 연구자 승인("지금 멈추고 V6 후 재실행")에 따라 2026-12-21 19:20 KST에 중단했다(약 20h50m 진행). V6 종료 후 GPU 0–5에서 다시 시작한다.
- 할당: H200 6장(GPU 0–5), 2026-12-21 19:20 KST부터. 인위적 시간/GPU-hour 상한 없음. 실제 사용량을 아래에 기록한다.

## 데이터

`configs/lf_v6/splits/docs.json` (roles_sha256 `341365b68c96fcf9…`). V1–V5의 모든 문서와 family group을 제외했다(`scripts/lf_v6_split.py`).

| panel | fit | dev | conf | test | long |
|---|---|---|---|---|---|
| nat | 96 | 48 | 48 | 96 | 24 (6문서 composite, prompt 2048) |
| sol | 96 | 48 | 48 | 96 | — |

`conf`는 dev에서 튜닝이 필요할 때 쓰는 확인 split이다. test는 모든 finalist를 동결할 때까지 열지 않는다.

## 코드

- `src/loopfold/lf_v6_rig.py`: Rig6 = Rig5 + V6 executor.
  - Huginn lane 결합 규칙(aaR, aaC, aaH, best, orc 진단), lane 수명(life), 새 시작점(pf2, mix), lane의 실제 K/V 응답을 쓰는 secant last-bank 보정(kvr=sec/secx).
  - Ouro 2-round affine 응답 보간(o2), 변위 크기·방향 sweep oracle(or/on/ot/oc), 학습 predictor hook(nn).
  - 진단 suffix: `@hx`(hidden oracle), `@kx=K|V|KV[:a-b]`(정확한 조건부 K/V swap), `@km`(layer별 K/V 오차 측정). 같은 token, 같은 own history에서 same-map sequential reference를 scratch로 먼저 계산한다.
- `scripts/lf_v6_roll.py`: V5 rollout과 같은 프로토콜. `--xslots`, per-token 인과 특성(res, enorm), `--net`을 추가했다.
- `scripts/lf_v6_recover.py`: V4 회복 진단 + 배포 입력 오차 방향(inp), history 조건(@kx), ret prior, 오차 방향 cos.
- `scripts/lf_v6_o2_span.py`: Ouro 2-round 변위의 관측 가능 span 분석(오프라인).

## Smoke와 동치 검사 (2026-12-21 19:30, dev 4문서 N=32)

| 검사 | 결과 |
|---|---|
| V6 aaR(lam=1e-8)와 V5 aaL | 3.17e-2 = 3.17e-2 (동일) |
| o2 pts=h1, ao=0과 V5 2-round `c` | 0.147 = 0.147 (동일) |
| Ouro seq + `@hx` | KL = mapKL 9.79e-3, K/V 오차 0 |
| 변위 sweep or1 / or0 | 0.147(= c) / 9.72e-3(= seq) |

## Wave (queue driver, 물리 GPU 0–5)

GPU-hour는 queue 상태 파일의 started~ended 합계이다(`scripts/lf_v6_gpuh.py`). 모든 wave는 실패 0으로 끝났다. 예외는 아래 표에 적었다.

| wave | 내용 | job | GPU-h | wall-h |
|---|---|---|---|---|
| wave1 | H1 dump, H3 K/V 2×2, O1 회복(FP32), O3 KV 인과, S0 matched control, H2 lane 선별 | 339 (338 완료, 1 OOM → Fix2) | 67.3 | 5.5 |
| waveO2s | Ouro 2-round 입력 변위 sweep | 52 | 3.2 | 1.2 |
| waveG1 / waveT1t / waveT1e / waveGD | 학습 gate: teacher dump, 학습, 평가, 진단 | 4 / 10 / 24 / 8 | 1.4 / 0.3 / 3.2 / 0.5 | — |
| waveT1(aborted) | 첫 gate 실행. 메모리 임계값 문제로 중단하고 T1t/T1e로 다시 실행 | 9 | 0.1 | — |
| waveH2b | 시작점 mix 탐색 | 64 | 22.9 | 4.8 |
| waveH2c | mix vs serial+lxe, R6–16, long 패널 | 68 | 36.1 | 6.7 |
| waveH2d | mix 가중치 vs R | 42 | 13.8 | 1.9 |
| waveH4 | lxe K/V gain | 48 | 15.5 | 1.6 |
| waveO4 | Ouro loop path 선택 | 24 | 3.1 | 1.0 |
| waveFix1 / waveFix2 | OOM S0 job 재실행. Fix1은 bd32로 다시 OOM, Fix2는 bd8로 완료 | 1 / 1 | 0 / 0.4 | — |
| **waveTest** | **동결 후 fresh test(96문서 × nat/sol)** | **60** | **13.3** | **2.3** |
| 합계 | | | **180.9** | |

추가 사용량:
- exclusive timing bench: GPU 0–3 단독 사용. queue 밖에서 돌려서 위 합계에 들어 있지 않다.
- H1 / O2 offline 분석: 짧은 단일 GPU 작업.

## 동결과 test

- 동결 기록 `configs/lf_v6/freeze.json`은 58cba7a로 커밋했다. test role 첫 rollout 전이다.
- test는 waveTest 60 job이며 실패 0이다.
  - 집계: `analysis/lf_v6/agg_test.json`
  - paired CI: `paired_test.json`
  - 같은 ms frontier: `frontier_test.json` / `.txt`
- conf split은 쓰지 않았다. dev 튜닝이 작은 차이(2–3%)에 대한 선택이어서, test 한 번으로 판정했다.

## 결과 문서

`RESULTS_LF_V6.md`. findings는 다음 9개이다.
- `lf_v6_huginn_predictor.md`, `lf_v6_huginn_corrector.md`, `lf_v6_huginn_kv.md`
- `lf_v6_ouro_direction_recovery.md`, `lf_v6_ouro_corrector.md`, `lf_v6_ouro_kv.md`
- `lf_v6_training_gate.md`, `lf_v6_frontier_robustness.md`

## 커밋 (주요)

| 커밋 | 내용 |
|---|---|
| a2c0b64, 1af7132 | 코드, split, job 목록 |
| 6c1f5f4 | H1 geometry, O2 span |
| 2b1e1a4 → 8db82e4 | 학습 gate 사전 등록 → 결과(실패) |
| ef1d58f, 73766a5 | gate 진단, H2c wave, timing bench |
| a590978, 0fc2d60 | 집계기 수정, dev 집계와 paired CI |
| c7a2ef1, 945a02f, 8ac34c7 | H2d / O4 / Fix wave, exclusive timing, frontier, H4 |
| c6f30f7 | dev findings |
| b34959d | (연구자) RESEARCH_HISTORY.md |
| 58cba7a | 후보 동결과 waveTest |
| 7e8e56d, ff90260 | test frontier 코드, dev 튜닝 findings |
| (이 커밋 이후) | test 집계, 최종 보고서 |

## 남은 운영 작업

- V6 종료 후 연구자 소유 24h loop_model 실행을 GPU 0–5에서 다시 시작한다(중단 시 약속).
