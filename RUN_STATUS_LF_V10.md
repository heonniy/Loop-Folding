# RUN STATUS — LF V10 (완료, 2026-12-25)

- 계획: `docs/LF_V10_OPERATOR_SEARCH.md`(83ef3cd). 브랜치 `exp/cat1f-error-profiling-h200`.
- 커밋: `2fa39a7` 코드·검사·dev·validation 결과·동결(**test 평가 전**), 이후 test·시간·진단·문서.
- 모델: Ouro-1.4B, Ouro-2.6B(D4, O13, 2회·4 lane), Huginn(D32, w8s4, mix .5, 8회·56 lane). 추가 lane 후보는 각각 5, 5, 57 lane이다. 학습과 backbone 변경은 없다.
- 환경: H200, 드라이버 580.196.11, PyTorch 2.6.0+cu124. 물리 GPU 0–5만 사용했고 6/7은 건드리지 않았다. 원본 출력은 `$LF_RAW/lf_v10`(저장소에 넣지 않음).

## 검증

| 요구 | 검사 | 결과 |
|---|---|---|
| Eager와 CUDA Graph의 다중 token 동치 | 동결 문자열 그대로 32 token. logits, K, V, 전달 상태 전부 | 모두 **차이 0**. 순차 arm은 이 검사에서 뺐다 |
| K와 V 각각의 정확성, 누적 history | 48 token, prefix 불변, K만·V만, layer 범위 | 통과 |
| P, H, KV 독립 단위 검사 | 수식, no-op, 누출, fallback, 요청 종료 뒤 초기화 | 통과 |
| 늦은 정확 쓰기 | 매 토큰 정확 재계산과 비교, 계산만 하고 버리는 대조가 no-op | 상대오차 1.4e-6 이하(1.4B) |
| V8·V9 문자열의 동치 | 이전 arm을 새 실행기로 재실행 | 통과 |
| 대조군과 실제 호출 수의 사전 검증 | 실행 전 arm마다 실측 | validation·test 모두 통과. Ouro (2회, 4·5 lane), Huginn (8회, 56·57 lane) |
| 분기 조립 | 모든 상태를 후보로 고른 분기와 후보 단독 실행 | 차이 0 |

총 42묶음(3모델 × 14파트)이 통과했다. 코드 `tests/lf_v10_checks.py`, `scripts/lf_v10_{gate.sh,preflight.py}`, 결과 `results/lf_v10/{gate,preflight}/`.

## 실행

| 단계 | 내용 | job | GPU-h |
|---|---|---:|---:|
| S1 | FP32 진단과 V9 후보 분기 (dev 16) | 48 | 3.0 |
| S2 | P·H·KV·추가 lane 단독 (dev 16) | 118 | 16.4 |
| S2b | 9칸의 2차 수정 (dev 48) | 54 | 8.3 |
| S3 | validation 48문서 | 48 | 12.7 |
| S4 | 동결 arm, test 96문서 | 96 | 24.9 |
| 분기 | V10 대표의 P·H·KV 분기 (dev 16) | 72 | 4.3 |
| 고정 query | K,V 교체 진단 (dev 16) | 12 | 0.5 |
| 거리별 진단 | dev 16문서 × 6 | 6 | 집계 안 함 |
| 긴 문맥 | nat dev 48문서(prefix 512·1024), `long` 12문서(512·2048) | 12 | 집계 안 함 |
| 시간 | 순서를 섞은 독립 5회, B1/B8/B32, ctx 512·2048 | — | 집계 안 함 |

모든 큐 job이 `done`이다. 큐에 넣은 단계의 합은 약 70 GPU-h다.

- **누락 문서 0.** test는 모델·패널마다 96문서가 모든 arm에 있다(집계 코드가 assert). 토큰은 Ouro 24,576 / 10,157, Huginn 24,576 / 9,355다. sol은 풀이가 256 token보다 짧아 적다.
- **재시도:** validation 3건과 test 1건(모두 Huginn nat)은 큐 드라이버를 바꾸면서 종료 코드를 받지 못해 `failed rc=-999`로 표시됐다. 다시 실행하자 저장된 batch를 건너뛰고 바로 끝났다. S2 Ouro 작업 2건은 로그에 메모리 부족이 남아 있고, 다시 실행해 완료했다.
- Huginn B32는 ctx 512만 쟀다. ctx 2048은 재지 않았다.

## 재현 명령

```
scripts/lf_v10_gate.sh
scripts/lf_v10_launch.sh s2 ... ; scripts/lf_v10_chain_s2b.sh            # dev 탐색
$LF_PY_KVP scripts/lf_v10_agg.py <wave> ; $LF_PY_KVP scripts/lf_v10_pivot.py P H K W s2b
$LF_PY_KVP scripts/lf_v10_select.py ties ; $LF_PY_KVP scripts/lf_v10_select.py final
$LF_PY_KVP scripts/lf_v10_freeze.py ; scripts/lf_v10_launch.sh test ...
scripts/lf_v10_after_test.sh                                             # 시간 5회와 결합 표
$LF_PY_KVP scripts/lf_v10_report.py
scripts/lf_v10_after_fork.sh ; $LF_PY_KVP scripts/lf_v10_dist_agg.py     # 거리별 진단
scripts/lf_v10_ctx.sh ; scripts/lf_v10_long.sh ; $LF_PY_KVP scripts/lf_v10_ctx_agg.py  # 긴 문맥
```

`PYTHONPATH=src:scripts`가 필요하다. 각 스크립트의 인자는 파일 첫머리에 있다.

## 실행 중 고친 것

- **S2의 KV wave 일부가 갱신된 코드로 돌았다.** 겹친 12개 batch의 NLL 차이가 0.0임을 확인하고 합쳤다.
- **첫 validation 선택 파일을 폐기했다.** Huginn 시간 측정이 끝나기 전에 만들어졌다. validation 실행에는 쓰지 않았다.
- **계수 0인 layer의 projection을 없앴다.** 토큰당 1.4B 94 → 34, Huginn 168 → 120회다. logits, K, V는 bitwise로 같다.
- **1.4B 시간 측정 한 묶음을 폐기하고 다시 쟀다.** 다른 측정과 겹쳐 돌았다.
- **고정 query 진단에 섞인 2문서짜리 사전 시험 파일을 뺐다.**
- 시간 측정에서 일부 실행이 8–12% 빠르게 나온다. 원인은 모른다. 5회의 중앙값을 썼다.

## 계획과 다른 점, 미실행

- **정답률, 생성 길이, 생성 E2E(GSM8K, MATH-500): 미측정.** 자유 생성 승인이 없다.
- 동률 폭의 시간 규칙, 공통식의 모델별 계수 후보, OFF 위의 공통식 조건은 dev를 본 뒤 validation 전에 정했다.
- S2b의 추가 lane 대표식은 S2의 16문서로 골랐다. 48문서로 다시 고르지 않았다.
- 긴 문맥 재검증은 **test 이후에 실행했다.** nat dev 문서는 최대 약 2,000 token이라 prefix 512·1024로 쟀다. 1024에서는 이보다 짧은 3문서가 빠져 45문서다. 2,048은 split에 미리 만들어 둔 `long` 12개(새 문서 6개씩을 이어 붙임)를 썼다. sol은 풀이가 짧아 재지 않았다.
- 거리별 진단은 test 이후에 추가했다. 서술 용도다.
- Ouro의 과거 attention 출력과 value 기여분의 차이를 쓰는 검색 신호는 실행하지 않았다. 커널에 그 값이 없어 V bank 차이로 대신했다.
- Ouro 상수 입력에서는 이전 lane의 갱신 방향이 d와 공선이라 그 후보가 자동으로 꺼진다. Ouro에서는 거리별 독립 검색도 공통 검색과 같다. 둘 다 결과가 없는 칸으로 본다.
