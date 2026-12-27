# LF V13 실행 상태

상태: **완료** (2026-12-27 01:43 자료 준비 ~ 10:30 마지막 시간 측정). 결과는 `RESULTS_LF_V13.md`.

- 계획: `docs/LF_V13_RECOVERY_AWARE_CORRECTOR.md` (`0a02be9`)
- S0 재현·분할·구현 검사: `findings/lf_v13_audit.md`
- S1 응답과 전달: 완료, `findings/lf_v13_response.md`
- S2–S3 추정식과 관측: 완료, `findings/lf_v13_estimation.md`
- S4 회복: 완료, `findings/lf_v13_recovery.md`
- S5 NLL 연결: 완료, `findings/lf_v13_nll.md`
- S6 Predictor × 보정, 출력·K/V·상태 분리: 완료, `findings/lf_v13_joint.md`
- validation: 완료 (`analysis/lf_v13/val_select.json`). 후보 목록은 모델마다 문서를 열기 전에 커밋(`4fe20de`, `82909d7`, `c7279b5`)
- 동결: `80da57b` (2026-12-27 06:22). `configs/lf_v13/freeze.json`, `controls.json`, `waves/{test,test2,lg512,lg2048}.json`, `bench.json`, 해시는 `registry.json`
  - 주 후보: 1.4B `G1d3`, 2.6B `G1px`, Huginn `l23_s`. 기준은 세 모델 모두 `N`(V12 Predictor + V11 보정)
- test(패널당 512문서): 완료, 176작업 실패 0. 한 번만 열었다. 판정 1.4B·2.6B 통과, Huginn 실패
- 대조군(앞 256문서): 완료, 72작업 실패 0
- 장문(nat 48문서 × 512 / 2048): 완료, 56작업 실패 0
- 최종 시간 측정(5회 × 3모델 × B1/8/32 × ctx 512/2048): 완료, 45작업 실패 0. Huginn B32 × ctx 2048은 Full을 포함한 모든 구성이 메모리 부족(5/5회)

## 환경

- PyTorch 2.6.0, CUDA 12.4. H200 8장 중 물리 GPU 0–5만 사용했다. 6–7번과 그 위의 작업은 건드리지 않았다.
- 시작 전에 이 GPU에서 돌던 Ouro 추론 작업 6개는 사용자 승인으로 멈췄다. V13이 끝난 뒤 자동으로 다시 켜지 않는다.
- 품질은 BF16 eager, 시간은 같은 실행기의 CUDA graph로 쟀다. 최종 구성은 두 경로가 비트 동일하다.
- 작업 시도 985회, 프로세스 시간 합계 약 114시간(한 GPU에서 최대 4개를 함께 돌린 시간의 합). 서버 중간 파일 336 GB는 `$LF_RAW/lf_v13`에 남아 있다.
- 실험 코드는 저장소 루트에서 `$LF_RAW`(원자료 위치)와 `$LF_PY_KVP`(python)를 정한 뒤 실행한다.

## 실행과 재개

```bash
bash scripts/lf_v13_submit.sh <wave>
```

- 구성은 `configs/lf_v13/waves/<wave>.json`, 작업 목록은 `configs/lf_v13/<wave>.jobs`다. 작업마다 상태 파일이 있어 같은 명령을 다시 실행하면 끝나지 않은 작업만 이어서 돈다.
- 후보를 바꿔 다시 만들 때의 순서: `lf_v13_waves.py <wave>` → `lf_v13_select.py ties|freeze` → `lf_v13_controls.py` → `lf_v13_testset.py` → `lf_v13_registry.py`.
- 집계: `lf_v13_agg.py <wave>`(탐색), `lf_v13_verdict.py`(판정), `lf_v13_fork_agg.py`(K/V 분리), `lf_v13_s4.py s4o|s4h`(회복), `lf_v13_benchagg.py fin`(시간), `lf_v13_registry.py --check`(동결 뒤 변경 확인).

## 누락, 재시도, 버린 결과

| 작업 | 내용 | 처리 |
|---|---|---|
| `h1` (Huginn KL·NLL 사상) | 사상 크기 정규화 오류로 약 +10 nat. 작업 8개를 멈추고 결과 폐기 | KL 사상은 lane별 곡률로 크기를 정해 `h2`에서 다시 돌림. NLL 사상은 다시 맞추지 않음 |
| `valh` (Huginn validation) | 메모리 예약을 너무 낮게 잡아 4회 실패 | 예약을 올린 뒤 자동 재시도로 모두 완료. 문서 128개가 모두 있음 |
| `trace` (S1 기록) | 같은 GPU에 작업을 너무 많이 겹쳐 메모리 부족. 예약을 고치려고 실행 중이던 작업을 직접 멈춘 것까지 실패 28회 | 예약을 올려 모두 완료 |
| `own2` 3개, `own3` 1개, `o4` 1개 | 메모리 부족 각 1회 | 재시도로 완료 |
| `off9` (오프라인 비교) | 정의하지 않은 이름을 쓴 코드 오류 5회 | 고친 뒤 모두 완료 |
| `onegt` 인과 검사 (Huginn) | '한 요청만 초기화' 항목 실패 | 검사 조건 문제. 전후 비교로 고쳐 통과(`findings/lf_v13_audit.md` §4) |
| `one8` (예시) | 캐시 길이 부족으로 3회 실패 | 길이를 늘려 완료. test와 무관 |
| validation 첫 제출 | 분할에 없는 역할 이름 | 모델 실행 전에 멈춤. 문서는 열리지 않음 |

- 미실행: 자유 생성 정답률(별도 승인 필요), 수학 풀이 장문, 2.6B·Huginn의 새 Predictor 재적합, Huginn의 정답 NLL 대조(첫 적합을 버린 뒤 다시 맞추지 않음).
- 계수, trace, 원문은 저장소에 없다. 저장소에는 식별자와 해시만 있다.

## 동결 뒤에 바뀐 파일

`scripts/lf_v13_registry.py --check`가 보고한 것과 그 뒤의 수정이다. 후보, 실행 문자열, 계수, 분할, 판정 규칙은 바꾸지 않았다.

- `scripts/lf_v13_example.py`: 캐시 길이 수정(dev 예시 전용).
- `scripts/lf_v13_waves.py`: S6의 dev 비교 `p2`를 추가. test 구성 파일은 다시 만들지 않았다.
- `scripts/lf_v13_tail.py`, `scripts/lf_v13_lat.py`: 새로 추가한 기술 통계와 시간 표. **test를 연 뒤에 작성했고 판정에 쓰지 않는다.**
- `scripts/lf_v13_controls.py`의 설명문에는 `c_fz`가 "평균으로 대체"라고 적혀 있지만 실제 문자열은 이득을 1로 고정한다. 동결 파일이라 고치지 않고 보고서에 실제 동작을 적었다.
