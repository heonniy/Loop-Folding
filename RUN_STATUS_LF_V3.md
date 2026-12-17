# RUN STATUS — LF V3

- Plan commit e3c3b36. Branch `exp/cat1f-error-profiling-h200`. Namespace `lf_v3` only. The only pre-existing files touched are
  `scripts/lf_v2_kv.py` (new `--split`/`--ns` options; old config hashes unchanged) and the lf_v3 line in `AGENTS.md`.
- Allocation: H200 × 8 (pod henn). The researcher approved 320 GPU-h. The 24 h loop_model script was stopped at
  2026-12-18 00:34:31 KST and relaunched at the end.
- Wall time: 00:34 to about 04:20 KST on 2026-12-18, about 3.8 h × 8 GPU, so **about 30 allocation GPU-hours of the 320 approved**.
- GPU roles: quality jobs ran on GPUs 0–6. Every latency, memory and capacity number comes from GPU 7 with no other process on it.
- Not run (separate approval needed): free-running AR, main merge, final method lock, new backbone training.
- Raw stores: `$LF_RAW/lf_v3` (per-batch npz, traces, configs, done markers, bench JSON, the Ouro bank adapter). Committed: code, tests, job
  files, frozen finalists, aggregates, tables, figures, bench JSON (`results/lf_v3/bench`), reports.

## Frozen finalists

| file | SHA-256 of the `models` body | frozen | basis |
|---|---|---|---|
| `configs/lf_v3/finalists/finalists.json` | `3d215a057c62bed1457f1bb446d07990a9dfca6cf6cde56f289054a82832610c` | before any test run | dev k1, k2, c1, c2 |
| `configs/lf_v3/finalists/finalists_supp.json` (Huginn pfs) | `a4da15724dad71f8089ddb7ed3163a6bafd667e608fad34e242b8e599cb7f35a` | 02:50, during the main test wave, before its own test | dev c4b |
| `configs/lf_v3/finalists/finalists_supp2.json` (Ouro P=3 reference) | `d0f1593ff63578ed0ca22d68b0a12c2cd1532d6550a8173045e15d9ce0c564ff` | 03:12, before its own test | dev k2 |

Split: `configs/lf_v3/splits` (split sha `6a4f4de44d5b3fed`). The test role was used only by waves T, T2 and T3.

## Waves

| wave | content | jobs ok | notes |
|---|---|---:|---|
| K0, K0r | V2-style prefill (natfull) controls | 34 + 4 | 19 first-attempt OOMs, rerun with smaller batches (K0r) |
| K1 | maps × schedules × prefill protocols, dev | 120 | 16 failed attempts (queue-driver restart orphans and OOM), all re-run, every row done |
| K2 | Ouro read assignment and P=3 maps, dev | 36 | |
| C1 (C1r) | oracle arms, V2 correctors, informative lanes, C2 traces | 26 | 8 failed attempts (duplicate jobs after a driver restart; the duplicates were stopped, all rows done) |
| C4b | warm start, Anderson, Ouro bank adapter at dev scale | 16 | |
| S0 (+ S0k, S0k2) | latency grid and kernel breakdown | 8 + 4 + 3 | S0 restarted once (Huginn ctx must be < 4096) |
| S0b, S0c, S0d | pfs hybrid pruned; implementation-matched full-map baseline; frontier points | 1 + 4 + 3 | S0b rerun after the parity fix for stateful arms |
| S1 (S1k, S1h) | capacity: largest batch and throughput | 4 + 1 | Huginn B128 crashed on an int32 offset overflow in the Triton kernel; fixed (int64 batch offsets, regression test) and re-run |
| T, T2, T3 | fresh test of the three frozen finalist files | 45 + 3 + 6 | all done |

## Deviations and incidents

1. **Added after the main finalists were frozen:** the supplementary finalists (pfs, Ouro P=3). Both were chosen on dev only, frozen with a hash
   before their own test run, and reported separately. No main finalist changed.
2. **Triton kernel bugs found by the real-model tests:**
   - the self-V term used the K strides, giving a wrong W > 1 result;
   - int32 batch offsets overflowed at more than 2^31 elements.

   Both are fixed and have regression tests. Every timing in the reports was taken after the first fix. The S1 Huginn rows were taken after the second fix.
3. **First S0 kernel profile** classified the Triton kernels as "other". It was re-run as `s0k2_*` (Dory kept `s0k_dory`, where the Triton share is small).
4. **The bench "pruned parity" for stateful predictor arms** compared two executors that saw different `rig.prev`. Fixed by saving and restoring it.
   The pfs parity is now 1.3–2.0e-2 (bf16 + secant), at the level of the test threshold.
5. **The `nat_long` panel** (2048-token prompts) has few qualifying documents (579–1555 scored tokens); it is reported as a secondary check.
6. **A first version of `findings/lf_v3_lane_pruning.md`** said informative arms fall back to the full rig automatically. That was wrong: the pruned
   executor rejects them. It was corrected and the hybrid first-window executor was added.

## Reproduce

```bash
export LF_RAW=... LF_PY_KVP=<env for Huginn/Ouro> LF_PY_LF=<env for Dory> CC=<gcc for Triton> HF_HUB_OFFLINE=1
python scripts/lf_v3_jobs.py waveT                    # job files in configs/lf_v3/jobs
python scripts/c1f_queue.py --jobs configs/lf_v3/jobs/waveT.jobs --state $LF_RAW/lf_v3/queue/waveT --gpus 0,1,2,3,4,5,6
python scripts/lf_v3_agg.py --exp test --quiet --out analysis/lf_v3/test.json
python analysis/lf_v3_select.py --bench $LF_RAW/lf_v3/bench --quality analysis/lf_v3/k1_dev.json,analysis/lf_v3/k2_dev.json,analysis/lf_v3/c4b_dev.json --out analysis/lf_v3/s4_policy.json
python analysis/lf_v3_tables.py --dir analysis/lf_v3 --bench results/lf_v3/bench > analysis/lf_v3/tables.md
python analysis/lf_v3_figs.py --dir analysis/lf_v3 --bench results/lf_v3/bench
python -m pytest tests/test_lf_v3_attention.py tests/test_lf_v3_engine.py tests/test_lf_v3_pruning.py
```
