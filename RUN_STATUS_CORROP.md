# RUN_STATUS_CORROP — Correction Operator Discovery (corrop-v2), H200 ×8

Plan `docs/CORRECTION_OPERATOR_SEARCH_H200.md` (commit afc7e61). C0 code 4ddf942; C1–C6 code 0d214e6, report pair mode 7e9c078; results/docs: the commit after it.
Branch `exp/cat1f-error-profiling-h200` (no main merge). Older C1F status stays in `RUN_STATUS_C1F.md` (unchanged).

| Stage | 내용 | 상태 | 근거 |
|---|---|---|---|
| C0 | preflight, synthetic correctness, smoke | done | `results/corrop/C0/`, tests |
| C1 | actual correction traces, oracle headroom, nonlinearity | done | `results/corrop/C1/`, `findings/corrop_mechanism.md` |
| C2 | offline operator tournament (fit + rollouts) | done | `results/corrop/C2/`, `findings/corrop_operators.md` |
| C3 | online / hybrid / alternate solvers | done | `results/corrop/C3/`, `C2/win_cal_ouro26t_c23.json` |
| C4 | goal-oriented (readout-Fisher) analysis + goal-weighted fit | done (goal fit rejected) | `results/corrop/C4/` |
| C5 | depth-aware stride on policy split | done | `results/corrop/C5/`, `findings/corrop_stride.md` |
| C6 | frozen-shortlist test, LODO (벡터+rollout), BF16 parity, H200 timing | done (shortlist 03:00 동결 후 test 최초 실행) | `results/corrop/C6/`, `findings/corrop_final.md` |
| AR | approximate KV / free-running | **not run** (separate approval) | — |
| method lock | | **not done** (separate review) | — |

## Budget (actual) — `configs/corrop_actual_manifest.json`
집계 시점 2026-12-08 05:31 KST (마지막 job 종료 직후; 이후 GPU 사용 없음). `scripts/corrop_ledger.py`: queue state의 job 시작/종료 시각에서 계산.
- wall: 4.96 h (cap 10 h). allocation 8 GPU × wall = **39.7 GPU-h**, 그중 내 job이 하나 이상 돌던 GPU 시간 (busy) = **28.5 GPU-h** (cap 80).
- job-hours 합 60.3 GPU-h: 여러 queue를 같은 GPU에 co-location했으므로 물리 GPU 시간보다 크다. stage별 물리 시간은 동시에 돌던 job 수로 나눈 time-share (`gpu_h_shared`, 합 = busy).

| Stage | shared GPU-h | job GPU-h | jobs | failed | cap |
|---|---|---|---|---|---|
| C0 | 0.21 | 0.21 | 8 | 0 | 4 |
| C1 | 7.02 | 11.41 | 27 | 0 | 12 |
| C2 | 3.18 | 9.72 | 37 | 9 | 18 |
| C3 | 1.39 | 3.94 | 6 | 0 | 14 |
| C2+C3 (공용 rollout) | 0.47 | 1.45 | 2 | 0 | — |
| C4 | 0.45 | 1.54 | 14 | 2 | 6 |
| C5 | 5.62 | 15.44 | 22 | 0 | 8 |
| C6 | **10.16** | 16.64 | 52 | 2 | 10 |
| 합 | 28.50 | 60.34 | 168 | 13 | 80 (+reserve 8) |

- C6가 stage cap 10을 **0.16 GPU-h 초과** (H200 timing 4 모델 단독 실행 + Huginn retry). reserve(8)에서 충당한 것으로 기록; 전체 cap 이내.
- failed 13 = killed/OOM/assert job (아래 ledger). 실패 attempt만 따로 센 GPU 시간은 0.08 GPU-h이며, kill된 C2 fit job의 소요 시간은 job GPU-h에 포함되어 있다.

## How to reproduce
- env: `$LF_PY_KVP` (Ouro-1.4B/2.6B, Huginn), `$LF_PY_LF` (Dory); raw store `$LF_RAW/corrop/v2/<split>/<model>/<exp>_<tag>/` (outside Git).
- every launched queue is a jobs file in `configs/corrop_jobs/*.jobs` (exact commands, including failed/retried ones), run by
  `python scripts/c1f_queue.py --jobs configs/corrop_jobs/<name>.jobs --state $LF_RAW/corrop/queue/<name> --gpus 0,...,7 --settle 3 --poll 5 --retries 1 --free_mb <M>`
  (several queues co-located on the 8 GPUs; `--free_mb` 50000–100000; timing benchmark run alone with `--free_mb 1000`).
- order of dependencies: c0_smoke → c1_main (traces) → c2_fit_* / c2_afit / c2_gabl (profiles, `$LF_RAW/corrop/v2/profiles/*.pt`, not in Git)
  → c23_roll_* / ouro26t_after_fit / anchor_ouro / c2_higate_huginn (rollouts) → c4_goal* → c4_gfit_* → c5_* → shortlist freeze
  → c6_test_* / c6_retry / c6_bf16 / c6_lodo_a / c6_lodo_roll → c6_bench.
- reports: `analysis/corrop_report.py {win,nonlin,stride}` (exact invocations in the result JSON headers `exp`/`split`), selection
  `scripts/corrop_select.py`, figures `analysis/corrop_figure.py`, ledger `scripts/corrop_ledger.py`.
- tests: `python tests/test_corrop_unit.py` (75 checks), `python tests/test_corrop_leakage.py`.

## Failure ledger (jobs)
| 시각 (KST) | job | 증상 | 원인 | 조치 |
|---|---|---|---|---|
| ~01:05 | c2_fit_huginn (c,d,cd) | killed | 깊이별 low-rank OOM + 발산 iterate가 에너지 지배 | cmax 필터, energy_rel_d, 깊이별 loop → 재실행 |
| 01:24 | c2_fit_huginn2 ×3, c2_fit_ouro14t ×3 | killed (rc −15) | lag-kernel fit이 행별 GPU→CPU sync로 극도로 느림 | Gram 기반 벡터화 (등가성 검증) → c2_fit_huginn3 / c2_fit_ouro14t2 |
| 01:28 | c4_goal_ouro26t_s0, c4_goal_dory_s0 | CUDA OOM | GPU 과적재 (co-location) | 낮은 packing으로 c4_goal2 재실행 |
| ~02:35 | c6_lodo_a (Huginn) geom 셀 3개 (math500/mmlupro/smallmath) | OOM (셀 단위 실패 기록) | co-location | binned4_geom 셀은 성공 → 해당 셀 failed로 보고 |
| 02:55 | c6_test_huginn_stride_s1, c6_test_huginn_win_s3 | AssertionError (Huginn context 4096 < T=4104) | P+G=4096인 test 문제 + engine slack 8 | slack을 RoPE table로 clip (코드 수정) → c6_retry_* |
| 02:57 | c6_bf16_ouro26t_fp32 (attempt 1) | CUDA OOM | co-location | queue 자동 재시도 성공 (c6_retry 중복 job은 할 일 없음) |
| — | 내 pkill 패턴이 자기 shell에 매치 (exit 143) | 무해 | — | PID 기반 kill |
| 03:40 | (리포트) `stride_test_dory.json`을 shard 3 실행 중에 생성 (1424/1600 위치) | 부분 집계 | 작업 순서 실수 | shard 완료 후 재생성 (최종본 1600) |

## Failure ledger (methods / hypotheses)
- `lm_prof=binned4_geom_mu0.1` (Huginn C3): 192/192 위치 오류 → Jacobi fallback (원인 미조사).
- Huginn offline operators (geom/binned/lr/hybrid): 벡터 적합은 최고였으나 rollout 악화/발산 (compounding, off-policy) — 부정적 결과.
- Huginn `bro_msec_prof=*`: 라운드 5 이후 KL 3–4로 발산. lr256: 발산.
- Hybrid (offline A0 + online secant): 어떤 모델에서도 offline 단독보다 못함.
- goal-weighted fit (`geom_goal`): Ouro14t 무이득, Huginn 2× 악화 (과적합) → 기각.
- 감쇠 (`*_b0.8`): finite-prefix exactness 파괴 → 기각.
- magnitude gating (`gate/igate`): 보수적 스케줄의 op 해악을 고치지 못함; anchor 전문가가 해결.
- lag kernels: Ouro 소폭 이득 (.244 vs .295 1-라운드 에너지), rollout에서 jac보다는 낫지만 구조 op보다 열세; Huginn 절대에너지에서 Jacobi보다 나쁨 → 기각.
- residual-tolerance adaptive stride: Ouro·Huginn에서 절감 0 (k=W로 퇴화); Dory에서만 작동.
- Dory: 모든 operator 무의미 (T/c≈.01), low-rank 과적합 (eval 1.4–2.4) → Dory C2/C3 rollout 생략.

## 실행하지 않은 것 (계획 대비)
- MPE/RRE/vector-ε 외삽, MGRIT 다층, PFASST: 예산 우선순위상 미실시.
- Huginn on-policy 재수집 재적합, step-방향 operator 해석적 유도, 병렬 late-depth Newton 근사: `findings/corrop_final.md` 다음 실험 (미실시).
- risk–coverage 곡선: viol 비율(KL>τ, τ∈{1e-4,1e-3,1e-2})과 mismatch만 보고, mismatch 임계별 coverage 곡선은 미작성.
- `--init linear` 및 charged seed 예측기 강건성 비교: 미실시 (모든 결과는 constant 예측기).
- context bucket별 분해는 window 리포트(`by_ctx`)에만 있음; stride 리포트에는 미작성.
- FP64 KL audit: C1에서 fp64_frac 0.1로 수집, 별도 리포트 미작성 (C6 test/LODO는 fp64_frac 0).
- free-running AR, approximate KV, 최종 방법론 lock: 별도 승인 사항.
