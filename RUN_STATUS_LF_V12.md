# LF V12 실행 상태

- 계획: `docs/LF_V12_TRAJECTORY_CORRECTION.md`
- S0 감사·재현: 완료 (`analysis/lf_v12/audit.json`, 세 모델 × 두 패널 256문서에서 V11 저장값과 비트 동일)
- S1–S5 dev 탐색: 완료 (`analysis/lf_v12/`, 구성은 `configs/lf_v12/waves/`)
- validation: 완료 (`analysis/lf_v12/val_select.json`). 등록한 규칙대로 선발함
- 동결: `configs/lf_v12/freeze.json`, `waves/{test,test2,lg512,lg2048}.json`, `bench.json`, 해시는 `registry.json`
  - 주 후보 SHARED: 1.4B `S_ne128`, 2.6B `S_ne128h`, Huginn `S_ot32`
  - IND: 1.4B `I_ne128h`, 2.6B `I_ne128h`, Huginn `I_ne32h` / RELAXED: `C_ne128h`, `C_ne32h`, `C_ne128h` / 성능 후보: 세 모델 모두 `N`(새 P + V11 H)
  - 동결 문자열 85개 모두 eager와 CUDA graph가 비트 동일(Ouro 64토큰 × 2문서, Huginn 60토큰 × 2문서)
- test: 완료. 한 번만 열었고 이후 재선정하지 않음 (`analysis/lf_v12/test.{json,txt}`, 2³ 표는 `cube_test.json`)
- 장문(nat 48문서 × 512 / 2048): 완료 (`lg512`, `lg2048`)
- 최종 시간 측정(5회 × 3모델 × B1/8/32 × ctx 512/2048): 완료 45/45. Huginn B32 × ctx 2048은 모든 구성이 OOM (`bench_fin.json`, `latency.{json,txt}`)
- 보고서: `RESULTS_LF_V12.md`, `findings/lf_v12_{audit,subspace,predictor,corrector,joint,latency}.md`

## 실행 명령과 재개
저장소 루트에서 `$LF_RAW`(원자료 위치)와 `$LF_PY_KVP`(python)를 정한 뒤 실행한다. 물리 GPU 0–5만 쓴다.

```bash
bash scripts/lf_v12_submit.sh <wave>
```

- 구성은 `configs/lf_v12/waves/<wave>.json`, 작업은 `configs/lf_v12/<wave>.jobs`다. 작업마다 상태 파일(`$LF_RAW/lf_v12/queue/<wave>/s/`)이 있어 같은 명령을 다시 실행하면 끝나지 않은 작업만 이어서 돈다(스케줄러가 없으면 함께 띄운다). 실패한 작업은 두 번 더 시도한다.
- 집계: `scripts/lf_v12_verdict.py`(판정), `lf_v12_cube.py`(2³), `lf_v12_dupcheck.py`(반복 일치), `lf_v12_benchagg.py fin`과 `lf_v12_lat.py fin configs/lf_v12/bench.json <출력>`(시간).

## 누락과 재시도
- 세 번 시도 뒤 실패로 남은 작업 18개: `aud` 12(모두 `aud2`에서 완료), `g1` Huginn 4(`g1h`에서 완료), `fG` Huginn 1(`fGh`에서 완료), **`g1_ouro26t_sol_fitx_1536` 1은 다시 돌리지 않음**. 마지막 것 때문에 2.6B의 큰 P 적합은 sol 3,108문서다.
- 재시도로 해결: `d1` 1회, `d2` 2회, `d14` 8회, 장문 17회(아래 1번).
- 최종 시간 측정은 12-26 20:45 제출 때 연결이 끊겨 큐에 들어가지 않았고 22:40에 다시 제출했다. 그 사이 GPU가 비어 있었다. 결과에는 영향이 없다.
- 미실행: GSM8K·MATH-500 정답률(자유 생성은 별도 승인 필요), sol 장문.

## 알려진 제약

- d1, d2, d6, d10, d11의 `traj` 계수(`tr*`, `ur_*`, `u*`)는 a⁻를 같은 fit 문서에 적용해 innovation을 작게 잡은 값이다. 이후 문서 2-fold out-of-fold로 다시 맞춘 `ot_*`를 쓴다. `err` 계수는 영향이 없다.
- 2.6B의 큰 predictor 적합에서 sol fit 문서는 3,108개다(다른 모델은 3,620개).
- 계수, trace, 모멘트 파일은 저장소 밖에 둔다.
- SHARED 후보들은 validation에서 .0005 안의 동률이라 시간으로 갈렸다. Huginn B=1은 같은 구성도 프로세스에 따라 28 ms와 31 ms로 나뉘므로, `S_ot32` 선택은 시간 측정의 잡음에 영향을 받았을 수 있다. 규칙은 바꾸지 않는다.

## 동결(`5047aec`) 뒤에 고친 코드
test 문서별 숫자를 만드는 코드(`lf_v12_roll.py`, `lf_v12_rig.py`), 후보, 판정 규칙은 바꾸지 않았다. 아래 두 건은 동결 목록에 있던 파일이라 따로 적는다.

1. `scripts/lf_v12_long.py` (2026-12-26 19:59, test 판정을 보기 전). `LD.install()`이 넣은 HotpotQA train 문서를 다음 문장이 예전 문서 목록으로 덮어써서 장문 작업이 모델 실행 전에 KeyError로 멈췄다(16:51부터 17회 실패). 적재 결과를 그대로 쓰도록 한 줄을 고쳤다. 합성 문서 48개(원문 288개, 중복 없음)가 모두 적재되는 것을 확인하고 다시 돌렸다.
2. `scripts/lf_v12_agg.py`, `scripts/lf_v12_verdict.py` (2026-12-26 20:14~, 판정표가 한 번도 출력되지 않은 상태에서). 같은 arm을 두 wave에서 돌린 값이 문서당 2e-3 nat/token 이상 다르면 멈추는 검사에 2.6B `base`가 걸렸다. 원인은 배치 구성이다: 2.6B는 24문서씩 나눠 돌렸고 test2는 256문서에서 끊기므로 끝 청크(240~255)가 test와 다른 문서들과 묶인다. 활성 행 수가 달라지면 BF16 반올림이 달라진다. 배치 구성이 같은 반복은 세 모델 두 패널에서 모두 비트 동일하다(`analysis/lf_v12/dupcheck.json`). 고친 규칙: 구성이 같으면 원래 검사를 그대로 적용하고, 다르면 test 값을 쓰고 해당 문서를 출력한다. 첫 시도에서는 배치 크기만 보았고, 크기가 같아도 구성이 다른 sol 문서 9개가 다시 걸려 구성 기준으로 바꿨다. 주 판정(S−V11 R, S−IND)은 test wave 안에서만 비교하므로 영향이 없다. 두 wave를 섞는 2.6B 보조 대비에는 `base`에서 잰 평균 2e-5 nat/token 이하의 잡음이 들어간다.

동결 때의 해시는 `configs/lf_v12/registry.json`의 `frozen`에 그대로 두고, 고친 파일의 새 해시는 `post_freeze`에 적었다. `lf_v12_lat.py`, `lf_v12_cube.py`, `lf_v12_dupcheck.py`는 동결 뒤에 추가한 집계 전용 스크립트다.
