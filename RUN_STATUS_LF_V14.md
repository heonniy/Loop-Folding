# LF V14 실행 상태

상태: **완료** (2026-12-27 자료 준비 ~ 12-28 08:59 마지막 시간 측정). 결과는 `RESULTS_LF_V14.md`.

- 계획: `docs/LF_V14_JOINT_CORRECTION.md` (`22c4bc2`)
- S0 재현·분할·검사: 완료, `findings/lf_v14_audit.md`
- S1 고친 값의 전달: 완료, `findings/lf_v14_transfer.md`
- S2 Hidden: 완료, `findings/lf_v14_hidden.md`
- S3 KV: 완료, `findings/lf_v14_kv.md`
- S4 위치 선택: 완료, `findings/lf_v14_recovery.md`
- S5 Predictor: 완료, `findings/lf_v14_predictor.md`
- S6 결합(2⁴ 조합과 재적합): 완료, `findings/lf_v14_joint.md`
- 시간과 메모리: 완료, `findings/lf_v14_latency.md`
- validation(패널당 128문서): 완료. 후보와 선택 규칙은 열기 전에 커밋(`ca84d9d`, `fd7aae0`)
- 동결: `fffdd33` (2026-12-28 01:48). `configs/lf_v14/{freeze,controls,bench,registry}.json`, `waves/{test,test2,lg512,lg2048}.json`
  - 주 후보: 1.4B `lo8`, 2.6B `g13`, Huginn `M64_nr`. 기준은 `B13`(V13에서 동결한 구성)
- test(패널당 800문서): 완료, 1,000작업. 한 번만 열었다. **세 모델 통과**
- 대조군(앞 256문서): 완료, 160작업
- 장문(두 패널, 48문서 × 512 / 2048): 완료, 192작업
- 최종 시간(5회 × 3모델 × B1/8/32 × ctx 512/2048): 완료, 45작업. Huginn B32 × ctx 2048은 Full을 포함한 모든 구성이 메모리 부족(5/5회)

## 환경

- H200 8장 중 물리 GPU 0–5만 사용했다. 6–7번과 그 위의 작업은 건드리지 않았다.
- 시작 전에 이 GPU에서 돌던 Ouro 추론 작업 6개는 사용자 승인으로 멈췄다. 자동으로 다시 켜지 않는다.
- 품질은 BF16 eager, 시간은 같은 실행기의 CUDA graph로 쟀다. 최종 구성은 두 경로의 출력이 같다.
- 작업 시도 3,122회, 프로세스 시간 합계 약 195시간. 한 GPU에서 최대 4개를 함께 돌린 시간의 합이라 GPU 점유 시간보다 길다. 서버 중간 파일은 약 2.4 TB(`$LF_RAW/lf_v14`)다.

## 실행과 재개

```bash
bash scripts/lf_v14_submit.sh <wave>
```

- 구성은 `configs/lf_v14/waves/<wave>.json`이다. 작업마다 상태 파일이 있어 같은 명령을 다시 실행하면 끝나지 않은 작업만 돈다.
- 후보부터 다시 만들 때의 순서: `lf_v14_valset.py` → `lf_v14_select.py ties|freeze` → `lf_v14_controls.py` → `lf_v14_testset.py --n 800` → `lf_v14_prefreeze.py` → `lf_v14_registry.py`.
- 집계: `lf_v14_agg.py <wave>`(탐색), `lf_v14_verdict.py`(판정), `lf_v14_lat.py`(시간), `lf_v14_tail.py`(token별 통계), `lf_v14_registry.py --check`(동결 뒤 변경 확인).

## 실패, 재시도, 버린 결과

| 작업 | 내용 | 처리 |
|---|---|---|
| `k1` 5개 (1.4B K/V) | 적합에 쓴 lane별 특징이 실행 경로에 없어 오류로 멈춤 | 적합과 실행이 같은 함수를 쓰게 고치고 `k1b`에서 다시 돌림. 잘못된 숫자는 나오지 않음 |
| `smk`, `smk2`, `smk3`의 미분 검사 7개 | 미분용 사본이 Huginn 시작값 치환을 건너뛴 결함, 전역 크기 정규화 결함 | 고친 뒤 최종 검사 통과(`findings/lf_v14_audit.md` §4) |
| `smk` Huginn 1개 | 시험 실행의 메모리 부족 | 예약을 올려 다른 wave에서 실행 |
| `gate7` 2.6B `x1110` | 2×2 풀이(`torch.linalg.solve`)가 CUDA graph에 묶이지 않음 | 같은 식을 직접 풀도록 교체. 옛 풀이로 돌던 validation 작업 24개는 **결과를 읽지 않고** 치운 뒤 다시 실행 |
| test 52개, 장문 11개, 대조군 8개, 개발 단계 여러 개 | 메모리 부족 뒤 재시도(대부분 Huginn) | 예약을 자동으로 올려 모두 완료. 문서 800개가 모두 있음 |
| validation 첫 제출 | 서버 연결이 끊겨 제출되지 않음 | 재시도 기능을 넣고 다시 제출 |

## 계획과 달라진 점

- **정답 token을 쓴 사상을 모두 주 후보에서 뺐다.** 계획서는 정답 NLL만 별도로 두라고 했다. 초과 손실 계열도 Full의 손실을 같은 만큼 낮춰 접기 오차 복구로 볼 수 없었다. 이 규칙은 validation 전에 커밋했다.
- **test 문서 수는 800으로 정했다.** 1.4B에서 .001 차이를 80% 검출하려면 1,224–1,864문서가 필요하지만, 준비한 새 문서가 패널당 800개다.
- 수학 자료는 V13이 reserve로 남긴 MATH 문제를 썼다. V13이 결함 없이 닫혔고 V14 계획이 출처로 지정했다.
- 끝내지 않고 거둔 묶음: `c26`(30개 중 0개 실행), `r1b`(30개 중 2개), `kz14`(12개 중 6개). 판단에 쓰지 않았다.

## 미실행

- 자유 생성 정답률·길이·E2E (별도 승인 필요)
- 최종 구성과 B13 사이의 분기 진단. S1의 분기 진단(구성 쌍마다 32문서, 분기점 48–96개)은 32 token 뒤 누적 손실의 95% 구간이 ±.03 이상이라 이 크기의 이득을 가를 수 없었다. K와 V의 몫은 자기 이력으로 돌린 K만·V만 비교로 대신했다(`findings/lf_v14_kv.md` §3–4).
- MATH·HotpotQA 밖의 문서에서 새 P의 이득 확인

계수, trace, 원문은 저장소에 없다. 저장소에는 식별자와 해시, 집계만 있다. 예시 파일에는 한 위치의 후보 token 몇 개만 있다.

## 동결 뒤에 바뀐 파일

- `scripts/lf_v14_example_trace.py`를 추가했다. dev 문서의 예시 한 token에서 중간값의 크기를 재는 스크립트로 판정과 무관하다. 다른 동결 파일은 바뀌지 않았다.
