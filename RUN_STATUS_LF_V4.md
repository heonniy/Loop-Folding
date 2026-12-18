# RUN STATUS — LF V4

- Plan commit 94347f4 (`docs/LF_V4_SELF_RECOVERY_DRIVEN_INFERENCE.md`). Branch `exp/cat1f-error-profiling-h200`. Namespace `lf_v4` only.
  - Pre-existing files touched: `scripts/lf_v2_kv.py` (`--split lf_v4` choice; old hashes unchanged) and the lf_v4 line in `AGENTS.md`.
- **GPU: physical 0–5 only (researcher instruction, 2026-12-18). GPUs 6 and 7 are never used.**
  - The 24 h loop_model script was stopped at the start of V4.
  - Its launcher now loops over GPUs 0–5 (`launch_loop_model.sh`; backup `launch_loop_model.sh.bak_8gpu_20261218`). It is relaunched at the end of V4.
- Timing: every latency, memory and capacity number comes from a GPU with no other process on it.
  - Phase 0 bench: GPU 5 (Huginn) and GPU 4 (Ouro, Dory).
  - Final eager bench: GPU 4 (Ouro) and GPU 5 (Huginn, Dory).
  - Final compiled bench: GPU 5 (all four models).
  - Quality jobs ran on the other GPUs among 0–5.
- Wall time: 2026-12-18 about 20:30 KST to 2026-12-19 about 03:40 KST, on up to 6 GPUs. That is **about 40 allocation GPU-hours** (6 GPUs × about 7 h, minus idle). No cap was set.
## Frozen finalists

| file | SHA-256 of the `models` body | frozen | basis |
|---|---|---|---|
| `configs/lf_v4/finalists/finalists.json` | `70a6b15691b54de976522dfedbacbdc45b2cf4b72be124bb9bb84afcb85d783c` | before any test-role run (commit f7ea11a) | dev P0 and P3 |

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
| P1 (+P1b, P1c) | paired perturbation recovery (fit 16 docs, FP32/BF16, nohist / injection interventions, trace), 43 stores | done |
| P1kv | hidden × KV 2×2 counterfactual and K/V/bank mixes, 12 stores | done |
| P3c | D4 two-round traces (fit 48 docs) | done |
| P3d | D4 / Huginn candidate dev rollouts | done |
| T | fresh test of frozen finalists: nat test 96, sol test 96, long composites 16 (P=2048); 72 jobs | done |
| final bench | B 1–32, ctx 1024 and long, eager and compiled submodules | done |

Queue notes:
- The test driver was restarted twice, once to add GPU 4 and once to add GPU 5.
  - On a restart, jobs still running are tracked by pid. When they finish, they are marked `failed rc=-999` even though their logs end with `ALLDONE` (t_huginn_r12_natL, t_ouro14t_v2s13_12h2_natL).
  - Their stores are complete. The aggregation reads the stores, not the queue status.
- The `--free_mb` argument of the queue driver is a ceiling on **used** memory, not a free-memory floor. Several waves waited because of this until the value was raised.

## Reports
- `findings/lf_v4_framework_audit.md` — Phase 0 audit and frontier (Korean)
- `findings/lf_v4_recovery_mechanism.md` — Phase 1 recovery mechanism and actual approximate KV (Korean)
- `findings/lf_v4_model_methods.md` — Phase 3 model-specific corrector and stride (Korean)
- `findings/lf_v4_batch_frontier.md` — Phase 4 fresh test × B 1–32 (Korean)
- `RESULTS_LF_V4.md` — final summary (Korean)
