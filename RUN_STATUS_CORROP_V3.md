# RUN_STATUS_CORROP_V3

Plan `docs/CORROP_V3_STABLE_CORRECTION_H200.md` (plan commit df47160, base a3d21cf). Executed 2026-12-08 on H200×8
(actual allocation from 14:41:32 KST; cap 80 GPU-h / 10 h → hard stop 00:41). corrop-v2 (C0–C6) results untouched;
all new artifacts in the v3 namespace (`results/corrop_v3/`, raw store `$LF_RAW/corrop/v3/`, outside Git).
No free-running AR, no final method lock, no main merge.

## Budget (job GPU-hours from queue start/end, `analysis/corrop_v3_ledger.py` → `results/corrop_v3/ledger.json`)

| Stage | Cap GPU-h | Actual job GPU-h | Queues |
|---|---:|---:|---|
| V0 fresh split / reference gen | 4 | 2.27 | v0_gen |
| V1 mechanism | 14 | 1.42 | v1_main |
| V2 stable correction | 32 | 3.81 | v2_ouro14t_a 0.48, v2_huginn_a 0.79, v2_b 0.95, v2_huginn_b 1.60 |
| V3 W/K/S, paths | 10 | 2.51 | v3_paths 1.37, v3_grid 1.14 |
| V4 policy | 8 | 1.66 | v4_policy 1.43, v4_conf 0.23 |
| V5 test / replay / timing | 8 | **16.83** | v5_test 4.29, v5_replay 6.75, v5_replay2 1.95, v5_bench 3.85 |
| reserve | 4 | (used by V5) | |
| **total** | **80** | **28.51** | 96 jobs, first job 14:41 → last 18:28 (3.8 h) |

**V5 exceeded its stage cap (8 + reserve 4 = 12) by 4.8 GPU-h.** Cause: the approximate-cache replay (AR-readiness diagnostic,
added after the smoke test showed exact-prefix numbers were optimistic; 8.7 GPU-h incl. wave 2) and a slow exclusive
Ouro26t benchmark job (1.6 h for B16 ctx2048 eager+graph timing). Total stays at 36% of the 80 GPU-h envelope; wall
time 3.8 h of 10 h. No other stage exceeded its cap.

GPU-h = sum over jobs of (end − start) per occupied GPU (jobs can share a GPU; this over-counts physical occupancy and
is the conservative number). Wall time first-to-last job is in the ledger JSON.

## Chronology (KST)

| time | event |
|---|---|
| 14:31 | plan commit df47160 |
| 14:40:53 | fresh split frozen (`configs/corrop_v3_splits/`, test 194 problems: gsmsym 54 / mmlupro 70 / mmluprom 70; policy 100: mmlupro 50 / mmluprom 50; gsmsym test short by 6 of target) |
| 14:41–15:25 | V0 native reference generation on fresh split (`v0_gen`, 8 jobs) |
| 14:49–15:06 | V1 mechanism / hook / pairs (`v1_main`) |
| 14:53–15:37 | V2 operator tournaments (`v2_ouro14t_a`, `v2_huginn_a`, `v2_b`, `v2_huginn_b`) incl. refit profiles `*_b`, DAgger profile `ouro14t_dagb` |
| 14:53–15:59 | V3 path enumeration (`v3_paths`) and W/K/S grid (`v3_grid`) on old cal |
| 15:40–16:08 | V4 fresh-policy menu (`v4_policy`) and confidence feature rerun with observable `self_margin` (`v4_conf`) |
| **16:09:34** | **finalists frozen** `configs/corrop_v3_finalists.json` (config sha256 437e7a22…; profile and split hashes inside) — before any fresh-test job |
| 16:09 | V5 fresh test queue `v5_test` (17 jobs: FP32 window+schedule finalists, BF16 subset) |
| 16:10 | code commit 7a0ec0c pushed |
| 16:20 | V5 approximate-cache replay `v5_replay` (9 jobs, new diagnostic, finalists only) |
| 16:31–16:59 | replay wave 2 `v5_replay2` (Huginn native-prefix vs suffix paths under approximate cache, 48 problems) |
| 16:52–18:28 | exclusive H200 BF16 timing `v5_bench` (one model per otherwise-empty GPU) |
| 17:05 | fresh test complete (incl. BF16 subset) |
| 18:30– | aggregation, figures, docs; results commit; user workload restart |

## Stage verdicts

| Stage | Verdict |
|---|---|
| V0 | done: fresh family-level split frozen before tuning; reference generations complete |
| V1 | done: two-regime mechanism (Ouro large-d even/nonlinear vs small-d linear/odd; Huginn late linear but ≤23% observable); `findings/corrop_v3_mechanism.md` |
| V2 | done: stable linear/odd operators (Ouro K2 ×4.5–6.8 lower KL than v2); Huginn fixed divergence but ≈ Jacobi; Dory no operator need; `findings/corrop_v3_correction.md` |
| V3 | done: Jacobi schedule ≡ pruned path (theorem + exact match); Huginn suffix ≈ optimal subset; `findings/corrop_v3_schedule.md` |
| V4 | done: static menu, oracle headroom, residual-stop adaptive (no gain), self-margin cascade (Ouro only) |
| V5 | done: fresh test confirms Ouro operator gain (×0.49/0.54 vs same-round path) and Huginn operator ≈ Jacobi, suffix8 = E1; approximate-cache replay shows exact-prefix optimism (Ouro ×1.3–1.75, Huginn suffix ×9–16, Ouro cascade ×50–60); H200 BF16 latency: paths D/|path|, W:K:S windows lose speed with batch. `findings/corrop_v3_final.md` |

## Failures / deviations

- First V4 cascade run used the oracle `margin` field (reference top-1); replaced by observable `self_margin` and rerun
  (`v4_conf`) before freezing — the oracle variant is not reported as a policy.
- `analysis/corrop_v3_policy.py` cascade/pair specs switched separator from ':' to '=' (method names contain ':').
- An early V2 doc draft used 3 of 4 `hug_a` shards; corrected to the full run before commit.
- Replay (`scripts/corrop_v3_replay.py`) was added during V5 (not in the frozen finalist file); it reuses frozen
  finalists/θ only and is a diagnostic, not a selection step. Ouro cascade replay used 'copy' fill for skipped-depth KV.
- BF16 quality (window runner, candidate batching) and BF16 timing (grouped engine, CUDA graph) are not the identical
  code path (plan asked for identical); grouped-vs-sequential state difference ≤ 2.6% relative.
- Huginn test: 775 positions = 193 × 4 + 3 (problem mmlupro/1717 has only 3 eligible positions in the frozen split).
- matplotlib is unavailable in the experiment environments → figures are dependency-free SVG (`analysis/corrop_v3_figures.py`).
- Not run (listed in plan, out of budget/scope or blocked): LODO MATH/MMLU refits for v3 operators, learned risk-model
  policies (logistic/tree) — the cascade uses a single observable feature, conformal calibration, full-depth task accuracy,
  free-running AR (requires separate approval).
