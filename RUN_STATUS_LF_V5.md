# RUN STATUS — LF V5 (진행 중)

- Plan: `docs/LF_V5_RECOVERY_GUIDED_PARALLEL_FOLDING.md` (commit 2cf5f26)
- Namespace: `scripts/lf_v5_*`, `src/loopfold/lf_v5_*`, `configs/lf_v5`, `analysis/lf_v5`, `results/lf_v5`, `$LF_RAW/lf_v5`
- GPU: 물리 GPU 0–5만 사용, 6/7 사용 안 함. 24h loop_model 실행(20261220T145922)은 V5를 위해 2026-12-20 17:10 KST에 사용자 선택으로 중지했고, V5 종료 후 GPU 0–5에서 재실행한다.
- Split: `configs/lf_v5/splits/docs.json`, roles_sha256 `dccd8ff27315a980…`. policy_v1, csr_v1, lf_v2, lf_v3, lf_v4의 모든 문서와 family group을 제외했다. 구성은 nat과 sol 각각 fit 48 / dev 48 / test 96, long 24.

## Waves

| wave | 내용 | GPU | 상태 |
|---|---|---|---|
| S0 | Stage 0 matched controls, V5 dev, 50 jobs | 0–5 | running |
| Q1 | Huginn e-mode attraction, adapter geometry, late sensitivity (fit 16 docs, FP32/BF16, exact/own history) | 0–5 | running |
| Q4h | Huginn scaled-e trajectories for e-homotopy lanes (fit 8 docs) | 0–5 | running |

## 작업 기록 (실측, 작은 표본 — 확정 아님)

- 2026-12-20 smoke(Huginn, fit 2문서, FP32, exact history):
  - adapter: ||W_h||₂ = 0.686, ||W_e||₂ = 2.42, bias 없음.
  - start 간 재합류(relative distance, 8/16/32 loop): orig 0.09/0.010/0.000, e×0 0.95/1.0/1.0, e×0.5 0.45/0.14/0.018, e×2 0.01/…, norm을 맞춘 다른 token e 0.11/0.015 (KL 6.8), norm을 맞춘 무작위 방향 0.05 (KL 5.4).
  - native update와 W_e e의 cos은 첫 loop 이후 약 0이다.
  - 같은 크기의 오차라면 late propagated와 random의 최종 KL이 비슷하다(d31 2.4e-4 vs 2.2e-4).
- 2026-12-20 Q4a smoke(2 token): s0/s0b 시작 오차 벡터의 cos 0.78–0.84(공통 성분이 지배), pf 시작 lane이 앞선다(R8 0.105 vs 0.133). 연속 update의 cos은 −0.3(진동 수렴)이라 Aitken 외삽은 실패했다.
- 2026-12-20 Ouro D4 2-round oracle(ouro14t nat fit 4문서, N=48, P3 map):

  | arm | 구성 | KL | 비고 |
  |---|---|---|---|
  | none:none | 보정 없음 | 0.161 | = 1:1/3:1 0.161 |
  | exact:exact | hidden = seq, bank3 KV는 stale | 4.47e-2 | |
  | fd:fd | 국소 선형 oracle | 2.78 | |
  | exact:fd | 마지막 단계만 국소 선형 oracle | 0.815 | |
  | fdr:fdr | 선형 oracle + retraction | 0.776 | |
  | exact:fdr | 마지막 단계만 선형 oracle + retraction | 0.514 | |
  | fdr:exact | z3만 선형 추정 | 0.178 | |

  FP32, central FD, t=0.005 결과도 같다: none 0.157, exact:exact 4.13e-2, exact:fd 0.744, exact:fdr 0.421.
  해석: 두 loop 분량의 변위에서는 정확한 1차 응답도 무보정보다 나쁘다(강한 비선형).
