# RUN STATUS — LF V11 (완료, 2026-12-26)

- 계획 `docs/LF_V11_PREDICT_CORRECT.md`(faeb427), 브랜치 `exp/cat1f-error-profiling-h200`. main 병합, 자유 생성, 최종 방법 확정은 하지 않았다.
- 커밋: `834f924` 감사·실행기·검사 → `ef84f5d` 탐색(validation 전) → `57634e4` validation·동결(**test 전**) → 최종 결과.
- 환경: H200, 물리 GPU 0–5만 사용. 6/7과 다른 작업은 건드리지 않았다. 원본 출력·trace·계수는 `$LF_RAW/lf_v11`에 있고 저장소에는 넣지 않았다. 계수와 코드의 sha256은 `configs/lf_v11/freeze.json`에 있다.
- 실행 전에 같은 GPU에서 돌던 Ouro 24시간 추론 작업 6개는 이 실험을 위해 멈춘 상태다.

## 모델 × 축 상태

| | P | H | 결합 | test |
|---|---|---|---|---|
| 1.4B | 3회 개선 + ext 재현 | 4회 + ext | 고정·재보정 2³, 분기, K,V, 긴 문맥 | 완료 |
| 2.6B | 3회 + ext | 4회 + ext | 같음 | 완료 |
| Huginn | 2회 + ext | 5회 + ext | 고정·재보정 2³, 분기, 거리, K OFF, 긴 문맥 | 완료 |

wave마다 질문, 반증 조건, 결정과 전체 arm 문자열은 `configs/lf_v11/registry.json`에 있다.

## 검증

- 전체 gate 30묶음(세 모델)과 toy 검사 통과. 동결한 R·E를 포함한 실제 후보 15개는 CUDA graph와 eager를 64 token × 2회 비교해 logits, K, V, 상태의 차이가 모두 0이었다. 2.6B E의 정확한 문자열은 동결 뒤에 검사했다(동결 전에는 구성 요소가 같은 이웃 후보만 검사).
- 동결 전 graph 검사에서 결함 하나를 찾았다. 길이 상한을 만들 때 host tensor를 만들어 Ouro 후보의 graph capture가 실패했다. 스칼라 곱으로 바꾼 뒤 gate 전체를 다시 돌렸다. 두 식은 비트 단위로 같아서 이전 품질 결과는 유효하다.
- 분기 실험의 첫 Ouro 실행은 직전 token 상태를 분기 비트에 넣지 않아 자체 검사(단독 실행과 불일치)에서 중단됐다. 비트를 추가하고 처음부터 다시 실행했다. 최종 차이는 0이다.
- test 보고 코드의 sha256은 동결 때와 같다. test는 한 번만 열었고 이후 재선정은 없다.

## 실행

GPU UUID: 0 `GPU-6b56b49e-2472-9e55-7d0a-74a087b4132e`, 1 `GPU-4f143625-73b8-2372-5e1a-0bf13de11d61`, 2 `GPU-9d1efd41-3a8a-196e-690e-4e0463a802e9`, 3 `GPU-37163db1-5a6b-5702-e7dd-7791d5cb601b`, 4 `GPU-7cdfd11a-6f4d-3021-186b-5cd6b14dfd1e`, 5 `GPU-5b4a9509-9fe6-9390-fb6e-1990904e7fd9`.

시작 12-25 18:21, 종료 12-26 03:41(KST), 벽시계 약 9.3시간. GPU별 점유 시간(겹침 제거)은 8.79 / 8.85 / 8.55 / 8.63 / 8.87 / 8.85시간, 합계 **52.5 GPU-h**다. 재시도 전 실패한 시도의 시간은 일부 빠져 있다.

queue별 job 수와 시간은 `analysis/lf_v11/usage.txt`에 있다. 한 GPU에서 여러 job이 함께 돌았으므로 job 시간의 합은 GPU 시간보다 크다.

- **누락 0.** test와 validation은 모든 arm이 256 / 128문서를 갖는지 집계 코드가 확인한다.
- **실패와 재시도.** Huginn 작업이 GPU를 나눠 쓰다 메모리가 부족해 실패한 경우가 eU, val, qU, rU, forkA에 있었다. 예약 메모리를 늘려 다시 실행했고 모두 완료됐다. h14c는 계수 파일이 완성되기 전에 제출돼 실패했고 다시 실행했다.
- **OOM.** Huginn B32·ctx 2048은 K,V만 약 207 GB가 필요해 Full을 포함한 모든 구성이 실패했다. 시간 표에 OOM으로 표시했다.
- **표본.** nat의 미사용 문서 묶음이 소진돼 test를 256문서보다 늘리지 못했다. nat의 fit·calibration 문서는 이전 버전에서 노출된 문서이며 평가 split과 겹치지 않는다.

## 재현

```bash
scripts/lf_v11_submit.sh <wave>
```

```bash
PYTHONPATH=scripts python scripts/lf_v11_report.py test
```

## 하지 않은 것

- GSM8K·MATH-500 정답률(자유 생성은 별도 승인 필요).
- 늦은 K,V 쓰기와 새 P의 조합에 대한 독립 test.
- fit 문서와 도메인이 다른 자료에서의 계수 이식성.
