# LF V12 실행 상태

- 계획: `docs/LF_V12_TRAJECTORY_CORRECTION.md`
- S0 감사·재현: 완료 (`analysis/lf_v12/audit.json`, 세 모델 × 두 패널 256문서에서 V11 저장값과 비트 동일)
- S1–S5 dev 탐색: 완료 (`analysis/lf_v12/`, 구성은 `configs/lf_v12/waves/`)
- validation: 완료 (`analysis/lf_v12/val_select.json`). 등록한 규칙대로 선발함
- 동결: `configs/lf_v12/freeze.json`, `waves/{test,test2,lg512,lg2048}.json`, `bench.json`, 해시는 `registry.json`
  - 주 후보 SHARED: 1.4B `S_ne128`, 2.6B `S_ne128h`, Huginn `S_ot32`
  - IND: 1.4B `I_ne128h`, 2.6B `I_ne128h`, Huginn `I_ne32h` / RELAXED: `C_ne128h`, `C_ne32h`, `C_ne128h` / 성능 후보: 세 모델 모두 `N`(새 P + V11 H)
  - 동결 문자열 85개 모두 eager와 CUDA graph가 비트 동일(Ouro 64토큰 × 2문서, Huginn 60토큰 × 2문서)
- test: 이 커밋 시점에는 열지 않음

## 알려진 제약

- d1, d2, d6, d10, d11의 `traj` 계수(`tr*`, `ur_*`, `u*`)는 a⁻를 같은 fit 문서에 적용해 innovation을 작게 잡은 값이다. 이후 문서 2-fold out-of-fold로 다시 맞춘 `ot_*`를 쓴다. `err` 계수는 영향이 없다.
- 2.6B의 큰 predictor 적합에서 sol fit 문서는 3,108개다(다른 모델은 3,620개).
- 계수, trace, 모멘트 파일은 저장소 밖에 둔다.
- SHARED 후보들은 validation에서 .0005 안의 동률이라 시간으로 갈렸다. Huginn B=1은 같은 구성도 프로세스에 따라 28 ms와 31 ms로 나뉘므로, `S_ot32` 선택은 시간 측정의 잡음에 영향을 받았을 수 있다. 규칙은 바꾸지 않는다.
