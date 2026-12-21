# RUN STATUS — LF V6 (진행 중)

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

## Wave

| wave | 내용 | job 수 | 시작 | 상태 |
|---|---|---|---|---|
| wave1 | H1 dump, H3 K/V 2x2, O1 회복(FP32), O3 KV 인과, S0 matched control, H2 lane 선별 | 339 | 12-21 19:35 | 실행 중 |
| waveO2s | Ouro 2-round 입력 변위 sweep (실제 KL metric) | 52 | 12-21 20:25 | 실행 중 |

## 커밋

- a2c0b64 코드, 1af7132 split·job 목록.
