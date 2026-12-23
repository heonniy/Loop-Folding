# RUN STATUS — LF V7 (완료, 2026-12-23)

- 계획: `docs/LF_V7_FULL_KV_SLIDING_ORACLES_RER.md`(964de0a). 브랜치 `exp/cat1f-error-profiling-h200`.
- 커밋: `ea3714a` 코드·split·pilot jobs, `7bc1005` 후보 동결과 test jobs(test 전), 이후 추가 대조군·결합 코드, 결과 커밋.
- 환경: H200(driver 580.196.11), torch 2.6.0+cu124, transformers 4.54.1(Ouro, Huginn) / 5.25.1(Dory). 물리 GPU 0–5만 사용했고 6/7은 건드리지 않았다.
- 원본 출력: `$LF_RAW/lf_v7`(저장소에 넣지 않음).

## 실행

| 단계 | 내용 | job | GPU-h | 실패·재시작 |
|---|---|---:|---:|---|
| 검사 | 다섯 구성의 동치·누출 검사(`tests/lf_v7_checks.py`), 결과 `results/lf_v7/smoke` | 5 | 집계 안 함 | 누출 검사가 서로 다른 코드 경로를 비교해 1e-8 차이로 실패. 같은 경로로 고친 뒤 모두 통과 |
| pilot | E1, E2, E2 K/V, E3 (dev 16) | 86 | 13.8 | 없음 |
| d48 | E1 확장 (dev 48) | 52 | 2.5 | 없음 |
| test | 동결 arm, 새 96문서 | 48 | 5.2 | 없음 |
| testX | Huginn 추가 대조군 9개, 같은 test 문서 | 12 | 1.7 | 없음 |
| bench | 품질 평가와 다른 GPU(4, 5)에서 측정 | 8 + 2 | 집계 안 함 | Huginn ctx 2048 B32 전체 OOM |

GPU-h는 queue 상태 파일의 시작~종료 합계다. 한 GPU에 여러 job을 함께 돌렸으므로 점유 시간보다 크다.

## 명령

```bash
python scripts/lf_v7_jobs.py {e1,e2,e3,kv,d48,test,testX} > configs/lf_v7/<wave>.jobs
python scripts/c1f_queue.py --jobs configs/lf_v7/<wave>.jobs --state $LF_RAW/lf_v7/queue/<wave> --gpus 0,1,2,3 --per_gpu 2 --free_mb 60000
python scripts/lf_v7_bench.py --model <m> --Bs 1,2,4,8,16,32 --ctxs {2048,512} --arms "$(python scripts/lf_v7_jobs.py bench <m>)" --out $LF_RAW/lf_v7/bench/<m>_<ctx>.json
python scripts/lf_v7_agg.py --exps e1,e2,e3,kv,d48 --role dev && python scripts/lf_v7_agg.py --exps e1 --role test
python scripts/lf_v7_join.py   # arm_id가 다르면 실패
```

GPU 배정과 GPU당 job 수는 wave마다 달랐다(test 0–3에 2개, testX 0–3에 최대 3개).

## 계획과 다른 점

- **Huginn 대조군 정정.** w8s4 8회, w4s2 16회인데 동결 때 순차 7·15회를 대조군으로 골랐다. test를 연 뒤 순차 8·16회(같은 호출)와 12·20회(비슷한 시간)를 추가했다. 후보와 실행 코드는 그대로다(`lf_v7_rig.py` sha256 `6c549419…`).
- 추가 대조군의 시간은 별도 실행에서 쟀다. 겹치는 arm의 B1 중앙값은 ctx 2048에서 0.1% 이내, ctx 512에서 2% 이내로 재현됐다.

## 생략

- **정답률, 생성 길이, 생성 E2E:** free-running AR은 별도 승인이 필요해 실행하지 않았다.
- 새 fitting: 계획대로 하지 않았다. `ret`은 기존 계수를 그대로 쓴 calibrated arm이다.
- main 병합, 최종 정책 확정: 범위 밖.
