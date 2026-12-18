# RUN STATUS — LF V4 (진행 중)

- Plan commit 94347f4 (`docs/LF_V4_SELF_RECOVERY_DRIVEN_INFERENCE.md`). Branch `exp/cat1f-error-profiling-h200`. Namespace `lf_v4` only.
  - Pre-existing files touched: `scripts/lf_v2_kv.py` (`--split lf_v4` choice; old hashes unchanged) and the lf_v4 line in `AGENTS.md`.
- **GPU: physical 0–5 only (researcher instruction, 2026-12-18). GPUs 6 and 7 are never used.**
  - The 24 h loop_model script was stopped at the start of V4.
  - Its launcher now loops over GPUs 0–5 (`launch_loop_model.sh`; backup `launch_loop_model.sh.bak_8gpu_20261218`). It is relaunched at the end of V4.
- Timing: GPU 5 (Huginn) and GPU 4 (Ouro, Dory) were exclusive during the Phase 0 bench. Quality jobs ran on GPUs 0–3.
- Split: `configs/lf_v4/splits/docs.json` (built by `scripts/lf_v4_split.py`).
  - Disjoint by document and family group from policy-v1, csr-v1, lf-v2 and lf-v3.
  - nat/gsm: fit 48, dev 48, test 96, plus 24 long composites (6 nat docs each).
  - long[0:8] = dev-long, long[8:24] = test-long. The test role is untouched so far.
- Not run (separate approval needed): free-running AR, main merge, final method lock, new backbone training.

## Waves

| wave | content | status |
|---|---|---|
| P0 (+P0r) | dev frontier of all models, nat + sol, 48 docs, N=256 | 89 + reruns done, 1 rerun queued |
| P0 bench | B 1–32, ctx 1024 / long, exclusive GPU | done (4 models) |
| P1 | paired perturbation recovery (fit 16 docs, FP32/BF16, nohist / injection interventions, trace) | done |
| P1kv | hidden × KV 2×2 counterfactual and K/V/bank mixes | running |
| P3c | D4 two-round traces (fit 48 docs) | done |
| P3d | D4 / Huginn candidate dev rollouts | running |

## Reports
- `findings/lf_v4_framework_audit.md` — Phase 0 audit and frontier (Korean)
