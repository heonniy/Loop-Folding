# RUN STATUS — LF V8 (완료, 2026-12-24)

- 계획: `docs/LF_V8_Predictor_Hidden_KV.md`(6f3bd20). 브랜치 `exp/cat1f-error-profiling-h200`.
- 커밋: `579b820` 코드·검사·split, `34bb7de` pilot·8조합 결과와 후보 동결(test 전), 이후 test·시간·문서.
- 모델: Ouro-1.4B, Ouro-2.6B, Huginn. Dory는 실행기의 허용 목록에서 막았다.
- 환경: H200, 물리 GPU 0–5만 사용했고 6/7은 건드리지 않았다. 원본 출력은 `$LF_RAW/lf_v8`(저장소에 넣지 않음).

## 추가 필수 요구 4가지

| 요구 | 검사 | 결과 |
|---|---|---|
| Eager와 CUDA Graph의 다중 token 동치 | 선택된 조합과 기준·순차 arm을 32 token 연속 실행해 logit, K, V, 상태를 비교 | **차이 0** (세 모델). w4s2 이식 arm 포함 |
| K와 V 각각의 정확성과 누적 history | 순차 arm의 K, V를 따로 native와 비교(48 token), prefix 불변, 앞선 위치에 쓰지 않음, 쓴 값이 그대로 남는지 | 통과 |
| P, H, K 독립 단위 검사 | 각각 공식, mask, 누출, no-op, fallback, oracle과 순차의 일치 | 통과 |
| 대조군과 실제 호출 수 사전 검증 | 각 wave 시작 전, job마다 대조군 존재와 실측 backbone 호출·lane 수를 확인. 본 실행 중에도 token마다 assert | 통과 |

- 결과: `results/lf_v8/gate/`, `results/lf_v8/preflight/`. 코드: `tests/lf_v8_checks.py`, `scripts/lf_v8_preflight.py`.
- 사전 검증이 pilot 전에 빠진 대조군을 찾아내 추가했다.
- graph 검사가 Huginn native cache 미초기화(NaN)를 찾아내 고쳤다.

## 실행

| 단계 | 내용 | job | GPU-h | 재시도 |
|---|---|---:|---:|---|
| pilot | P/H/K 단독, 진단, K/V fork (dev 16) | 152 | 22.2 | 9개 job |
| C8 | 8조합과 대조군 (dev 48) | 36 | 2.0 | 1개 job |
| test | 동결 arm, 새 96문서 | 36 | 4.0 | 7개 job (Huginn 6, Ouro 1), 아래 참고 |
| bench | 순서를 섞은 독립 3회(ctx 2048), 다른 길이 1회 | — | 집계 안 함 | Huginn 긴 context 1회 |

모든 job의 최종 상태는 `done`이다. GPU-h는 각 job의 마지막 시도만 더한 값이라 실제 점유보다 작다. 실패 시도와 중단한 실행은 포함하지 않는다.

## Huginn test의 메모리 부족과 재실행

1. 14개 arm을 배치 4로 돌려 GPU 메모리를 넘겼다. 배치 설정 실수다. 사전 검증은 호출과 대조군만 보고 메모리는 보지 않았다.
2. 대기 스크립트가 이 실패를 완료로 보고해 시간 측정을 너무 일찍 시작했다. 결과가 저장되기 전에 멈췄고, 이후에는 모든 job이 `done`일 때만 진행하게 고쳤다.
3. **test 품질을 집계하기 전에** 배치를 2로 바꿔 처음부터 다시 실행했다. 배치 4의 부분 출력은 `aborted/`로 옮겨 집계에서 뺐다. 후보, 문서, 대조군, 판정 규칙은 그대로다.
4. 배치 2에서도 nat job 6개가 각각 두 번 더 메모리 부족으로 멈췄다. 배치가 바뀔 때 이전 GPU 메모리가 다 반환되지 않고 쌓였기 때문이다. queue가 끝난 배치를 건너뛰고 이어서 실행해 완료했다.
5. 이어붙인 결과의 확인: 배치 파일은 계산이 끝난 뒤에만 저장된다. 모델·패널마다 96문서가 중복 없이 있고, 재시작 경계를 포함한 6개 배치(12문서)를 새 process에서 다시 계산했을 때 저장된 모든 배열이 bit 단위로 같았다(`results/lf_v8/replay/`, `scripts/lf_v8_replay.py`).

메모리가 반환되지 않는 원인은 아직 고치지 않았다. 다음 실행 전에 고치거나 사전 검증에 메모리 검사를 넣어야 한다.

## 계획과 다른 점

- 8조합은 16문서를 거치지 않고 바로 dev 48문서에서 모두 실행했다. dev 문서는 V7에서 쓴 것을 재사용했다.
- 직교 보정의 projection을 pilot 뒤 닫힌 형태로 바꿨다(속도 목적). 검사 전체를 다시 통과시켰고 8조합, test, 시간은 모두 바뀐 코드로 쟀다. pilot만 이전 코드다.
- Huginn 순차 13회와 20회는 dev에서 시간을 잰 뒤, 동결 전에 추가했다. 배치 1과 8에서 비슷한 시간의 호출 수가 다르기 때문이다.
- Huginn은 문맥 한도가 4096이라 긴 길이를 8192 대신 3072로 쟀다. 처음 시도는 이 한도 검사에서 멈췄다.
- 일부 arm의 시간이 실행마다 최대 약 14% 달랐다. 그래서 순서를 섞은 3회의 중앙값을 쓰도록 동결 규칙에 넣었다. 범위는 `analysis/lf_v8/join_test.json`에 있다.
- **V7 시간 측정 코드의 결함을 찾았다.** Huginn mix arm의 이전 token 상태가 graph 재생 중 갱신되지 않았다. V7의 품질 결과에는 영향이 없다. V8은 상태를 제자리에서 갱신한다.

## 생략

- **정답률, 생성 길이, 생성 E2E:** 자유 생성은 별도 승인이 필요해 실행하지 않았다.
- 다른 depth의 history를 읽는 attention probe.
- main 병합, 최종 정책 확정: 범위 밖.

## 명령

```bash
bash scripts/lf_v8_gate.sh                                  # 검사 전체
bash scripts/lf_v8_launch.sh test test 0,1,2,3,4,5 1        # 사전 검증을 통과해야 queue 시작
python scripts/lf_v8_agg.py P,H,K,kvf,dg && python scripts/lf_v8_agg.py test
bash scripts/lf_v8_bench_run.sh freeze final_r1 2048 1      # r2, r3은 seed 2, 3
python scripts/lf_v8_join.py test final                     # arm_id로만 결합
python scripts/lf_v8_replay.py test <job> <batch>           # 저장된 배치 재계산 비교
```
