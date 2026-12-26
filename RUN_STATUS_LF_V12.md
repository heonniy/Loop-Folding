# LF V12 실행 상태

- 계획: `docs/LF_V12_TRAJECTORY_CORRECTION.md`
- S0 감사·재현: 완료 (`analysis/lf_v12/audit.json`, 세 모델 × 두 패널 256문서에서 V11 저장값과 비트 동일)
- S1–S5 dev 탐색: 완료 (`analysis/lf_v12/`, 구성은 `configs/lf_v12/waves/`)
- validation: 후보와 규칙을 등록함 (`configs/lf_v12/waves/val.json`, `scripts/lf_v12_select.py`). 이 커밋 시점에는 열지 않음
- test: 열지 않음. 동결 구성 생성기(`scripts/lf_v12_testset.py`)와 판정 코드(`scripts/lf_v12_verdict.py`)만 준비

## 알려진 제약

- d1, d2, d6, d10, d11의 `traj` 계수(`tr*`, `ur_*`, `u*`)는 a⁻를 같은 fit 문서에 적용해 innovation을 작게 잡은 값이다. 이후 문서 2-fold out-of-fold로 다시 맞춘 `ot_*`를 쓴다. `err` 계수는 영향이 없다.
- 2.6B의 큰 predictor 적합에서 sol fit 문서는 3,108개다(다른 모델은 3,620개).
- 계수, trace, 모멘트 파일은 저장소 밖에 둔다.
