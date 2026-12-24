# RUN STATUS — LF V9 (완료, 2026-12-24)

- 계획: `docs/LF_V9_J_PRED_CORR_KV.md`(37ff5a8). 브랜치 `exp/cat1f-error-profiling-h200`.
- 커밋: `2d0664c` 코드·검사·S1–S3 결과·동결·새 test split(**test 평가 전**), 이후 test·시간·문서.
- 모델: Ouro-1.4B, Ouro-2.6B(D4, O13, 2회·4 lane), Huginn(D32, w8s4, mix 0.5, 8회·56 lane). Dory, 학습, 회귀 fit, KV 공유는 쓰지 않았다. Ouro 온라인 arm은 2회를 넘지 않는다.
- 환경: H200, 물리 GPU 0–5만 사용했다. 6/7은 건드리지 않았다. 원본 출력은 `$LF_RAW/lf_v9`(저장소에 넣지 않음).

## 검증

| 요구 | 검사 | 결과 |
|---|---|---|
| Eager와 CUDA Graph의 다중 token 동치 | 연산자 대표 예와 **동결 arm 문자열 그대로** 32 token. logit, K, V, 요청별 memory 등 전달 상태 전부 | 72개 검사 모두 **차이 0** |
| K와 V 각각의 정확성, 누적 history | 48 token에서 K·V를 따로 native와 비교, prefix 불변, 쓴 값 유지, 층 범위·K만·V만 | 통과 |
| P, H, K 독립 단위 검사 | 수식, no-op, 누출, fallback, 두 점 보정의 s=d·d=0·s⊥d, probe lane의 쓰기 버퍼 분리, bank항의 음성 대조 0 | 통과 |
| 대조군과 실제 호출 수의 사전 검증 | 각 wave 전 실측 호출·lane·부분 연산 수, 대조군 존재 | 통과. S3 첫 시도에서 5-lane 후보의 대조군 누락을 잡아 시작을 막았고, `w5`를 추가했다 |
| 11과 oF2의 동치 | 분기 실험의 모든 batch에서 logit, K, V | 상대오차 ≤ 5.2e-6 |
| V8 기준 재현 | 같은 dev 문서의 oracle T, `l0/V`, `dl:.25`가 V8 표와 일치 | 일치 |

코드: `tests/lf_v9_checks.py`, `scripts/lf_v9_{gate.sh,preflight.py}`. 결과: `results/lf_v9/{gate,preflight}/`.

## V8 메모리 누적의 원인

- 원인: 호출 수를 세는 `Counter`가 `E.core`에 설치한 closure가 엔진과 순환 참조를 만들었다. 엔진이 batch 뒤에도 해제되지 않았다.
- 실측(1.4B, B2·T128, 엔진 4개, 연속 10 batch): 있을 때 batch당 +0.77 GiB(2.67 → 10.39 GiB). 카운터 제거, 원래 메서드 복구, `gc.collect` 중 어느 것이든 하면 누적 0.
- V9는 카운터를 엔진에 내장했다. 모든 job에서 batch 사이 할당량 증가가 0.003 GiB 이하였고, 메모리 부족으로 인한 재시도는 없었다.

## 실행

| 단계 | 내용 | job | GPU-h |
|---|---|---:|---:|
| S1 | FP32 진단 (dev 16) | 6 | 0.3 |
| S2 | P / H / K 단독 | 24 / 12 / 12 | 2.6 / 1.9 / 1.7 |
| S2 | Ouro 5-lane probe | 8 | 1.2 |
| S2 | 감쇠 집합 (native history) | 8 | 2.9 |
| 분기 | H×K, K/V×mix (dev 16) | 24 | 1.9 |
| S3 | 8조합과 대조군 (dev 48) | 24 | 2.1 |
| S4 | 동결 arm, 새 96문서 | 48 | 8.4 |
| 시간 | 순서를 섞은 독립 3회, B1/B8, ctx 512·2048 | 9 | 집계 안 함 |

모든 job이 `done`이다.

- **S4 중 드라이버 재시작 1회:** Ouro가 끝나 비는 GPU를 쓰려고 Huginn queue 드라이버만 다시 띄웠다. 실행 중이던 job 3개는 그대로 끝났지만 새 드라이버가 종료 코드를 알 수 없어 `failed rc=-999`로 표시했다. 세 job 모두 로그에서 완료를 확인했고, 재시도는 저장된 batch를 건너뛰고 0초에 끝났다. 표의 GPU-h에는 원래 실행 시간을 넣었다.
- test에는 모델·패널마다 96문서가 모든 arm에 빠짐없이 있다(집계 코드가 assert).
- 시간 측정에서 일부 arm은 세 번 중 한 번이 약 12% 빨랐다. 원인은 확인하지 않았고 중앙값을 썼다.

## 재현 명령

```
scripts/lf_v9_gate.sh
$LF_PY_KVP scripts/lf_v9_diag.py --help ; $LF_PY_KVP scripts/lf_v9_diag_agg.py
scripts/lf_v9_launch.sh s2 P,H,K,W,G ; scripts/lf_v9_chain.sh            # 단독, 분기
$LF_PY_KVP scripts/lf_v9_agg.py <wave> ; $LF_PY_KVP scripts/lf_v9_select.py
scripts/lf_v9_launch.sh s3 C8 ; scripts/lf_v9_bench_run.sh select dev 512,2048 1
$LF_PY_KVP scripts/lf_v9_agg.py C8 ; $LF_PY_KVP scripts/lf_v9_join.py C8 dev ; $LF_PY_KVP scripts/lf_v9_freeze.py
scripts/lf_v9_launch.sh s4 test ; scripts/lf_v9_chain_bench.sh           # test, 시간 3회
$LF_PY_KVP scripts/lf_v9_extra.py ; $LF_PY_KVP scripts/lf_v9_report.py
```

`PYTHONPATH=src:scripts`가 필요하다.

## 계획과 다른 점, 미실행

- **정답률, 생성 길이, 생성 E2E(GSM8K, MATH-500): 미측정.** 자유 생성 승인이 없다.
- 동률 폭 0.0005는 1.4B와 Huginn의 dev 표를 본 뒤 정했다. 이 규칙이 없을 때의 후보도 test에 넣어 함께 보고했다.
- path03–path013 직선 비교는 test를 본 뒤 추가한 서술적 분석이다.
- P2의 두 항 중 하나만 정답으로 준 PPL은 재지 않았다.
- Huginn 첫 window만의 P1 중 M=8, g=.25는 넣지 않았다.
- W4/S2 mix 0.8 이식은 하지 않았다. Huginn 주 후보가 D1을 통과하지 못해 이식할 근거가 없다고 판단했다.
