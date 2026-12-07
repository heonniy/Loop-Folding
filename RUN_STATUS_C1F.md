# RUN_STATUS_C1F — H200 x8

Protocol `c1f-v1`. Plan base `e8336577`; plan commit `8bd228a`; F0 code commit `55fe909`; F0 results/docs: the commit after it.
Historical Cat0/1 status stays in `RUN_STATUS.md` (not modified here).

| Gate | Experiments | Status | Evidence |
|---|---|---|---|
| F0 | environment, source reuse, split freeze, tests, smoke | **done — awaiting researcher review** (verdict: supported, conditional) | `findings/c1f_phase_F0.md`, `results/category1f/F0/` |
| A | F1/F4/F7/F8 mechanism + precision audit | **done (fit role) — awaiting researcher review** | `findings/c1f_phase_A.md`, `results/category1f/phaseA_<model>.json`, `results/category1f/F1/`, `figures/c1f_phaseA.png` |
| B | F2/F3/F5/F6 profiling/generalization | not started (blocked on A review) | — |
| C | F10/F9/F11 window/risk/exploitability | blocked on B review | — |
| AR | actual approximate KV, free-running generation | separate approval required | — |

## Environment (verified on host, 2026-12-07)
- 8× NVIDIA H200 (141 GB), driver 580.126.16.
- env `kvp` (Ouro-1.4B/2.6B, Huginn): torch 2.6.0+cu124, transformers 4.54.1.
- env `lf` (Dory): torch 2.6.0+cu124, transformers 5.25.1.
- Model revisions are pinned in `src/loopfold/registry.py` and recorded in every split file and validation JSON.
- Raw data root is `$LF_RAW` (outside Git). C1F store: `$LF_RAW/c1f/c1f-v1/<split>/<model>/<exps>_<tag>/{rows,vectors,done,config_<hash>.json}`.
- Commands below use `$PY` for the interpreter of the model's env. `$LF_PY_KVP` / `$LF_PY_LF` are used by `tests/test_c1f_split.py --refreeze` and `configs/c1f/*.jobs`.

## GPU allocation actually used in F0
| GPUs | Jobs |
|---|---|
| 0–3 (early) | heldout reference generation (`c1fref`): ouro26t gsmp, huginn mmlupro, dory ×2 shards |
| 5–7 (early) | ouro14t GPU validation / smoke / bf16 smoke; validate_engine ouro14t, ouro26t |
| 0,1,4–7 | queue `configs/c1f/jobs_F0a.jobs` (ouro26t + huginn: gpu test, validate, smoke, bf16 smoke); fp32 validate_engine ×3; noise_floor ×3 |
| 0–3,7 (after refs) + 4–6 | queue `configs/c1f/jobs_F0b_dory.jobs` + dory validate fp32 / noise floor |

## Data reuse and new collection
- **Reused.**
  - Cat0 frozen selection (`configs/selection.json`).
  - E0-1 pilot discovery references (fit/cal).
  - E0-1 heldout references.
  - C1 `native_disc` metadata (fit/cal positions).
- **New (tag `c1fref`, native settings, uid lists in `configs/uids/c1fref_<model>.txt`):**

  | Model | Dataset(s) | Count |
  |---|---|---|
  | ouro26t | gsmp heldout | 60 |
  | huginn | mmlupro heldout | 60 |
  | dory | math500, mmlupro, smallmath heldout | 60 each |

  ```
  $PY scripts/run_gen.py --model ouro26t --depth 4 --max_new 8192 --T 9216 --B 64 --kv_budget_gb 115 --tag c1fref --uids_file configs/uids/c1fref_ouro26t.txt --sets gsmp:heldout
  $PY scripts/run_gen.py --model huginn --depth 32 --max_new 3584 --T 4096 --B 64 --kv_budget_gb 115 --tag c1fref --uids_file configs/uids/c1fref_huginn.txt --sets mmlupro:heldout
  $PY scripts/run_gen.py --model dory --depth 4 --max_new 8192 --T 9216 --B 64 --kv_budget_gb 115 --tag c1fref --shard {0,1}/2 --uids_file configs/uids/c1fref_dory.txt --sets math500:heldout,mmlupro:heldout,smallmath:heldout
  ```

## Frozen splits (`configs/c1f/split_<model>.json`, hashes in `configs/c1f/split_manifest.json`)
- Roles per model: fit 200 / cal 100 (discovery) and test 200 / policy 100 (heldout). That is 40/20/40/20 per dataset.
- Positions: 8 per problem (the answer position plus 7 others).
- Nested fit prefixes use seeds 17/29/53 at sizes 10/25/50/100/200. LODO folds: mmlupro, math500.
- Grouping: 2356 near-duplicate pairs, of which 96 are cross-dataset (GSM-P↔GSM-Sym). 505 groups among the 600 selected uids.
- Massive coordinates: none for Ouro/Huginn. Dory: coordinates 1239 and 1939 (energy share > 1% over fit native states; matches the plan).
- Split hashes (sha256 of roles): ouro14t `de64ebced550f30e…`, ouro26t `6af52bbd3dea2520…`, huginn `83acc4363e1902bb…`, dory `a6760a224286e6f9…` (full values in the manifest)

```
$PY scripts/c1f_freeze.py --model <m> --plan_refs     # lists heldout uids lacking references
$PY scripts/c1f_freeze.py --model <m>                 # freeze
$PY scripts/c1f_freeze.py --combine                   # manifest
$PY tests/test_c1f_split.py --refreeze                # integrity + determinism (ALL PASSED, 4 models)
```

## Validation and smoke commands (all results in `results/category1f/F0/`)
```
$PY tests/test_c1f_unit.py                                              # 7/7 PASS
$PY tests/test_grading.py                                               # fails 0
$PY tests/test_c1f_gpu.py --model <m> --out results/category1f/F0/gpu_validation_<m>.json
$PY tests/validate_engine.py <m> results/category1f/F0/validate_engine_<m>.json            # bf16 (existing reference)
$PY tests/validate_engine.py <m> results/category1f/F0/validate_engine_fp32_<m>.json fp32  # new fp32 option
$PY tests/noise_floor.py <m> results/category1f/F0/noise_floor_<m>.json
$PY scripts/c1f_probe.py --model <m> --split fit --tier smoke --tag smoke --mags 0.01,0.1,0.3 --krylov 8 --krylov_anchors <mid>
$PY scripts/c1f_probe.py --model <m> --split fit --tier smoke --n_problems 3 --tag smoke_bf16 --dtype bf16 --mags 0.01,0.1,0.3
$PY analysis/c1f_smoke_report.py --tag smoke --out results/category1f/F0/smoke_summary.json
$PY analysis/c1f_bf16_parity.py --out results/category1f/F0/bf16_parity.json
```
The Krylov mid anchors were 2 for ouro14t and dory, 0–3 for ouro26t (its C1 Jacobian pilot was absent), and 16 for huginn.

## Completed / expected counts
| | ouro14t | ouro26t | huginn | dory |
|---|---|---|---|---|
| smoke fp32 (problems complete / rows) | 8/8 · 4514 | 8/8 · 4820 | 8/8 · 17013 | 8/8 · 4718 |
| smoke bf16 (problems / rows) | 3/3 · 1648 | 3/3 · 1648 | 3/3 · 6329 | 3/3 · 1724 |
| bf16↔fp32 matched rows (count parity) | 1648 ✓ | 1648 ✓ | 6329 ✓ | 1724 ✓ |
| corrupt / missing | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

## Runtime / storage (measured smoke → mechanism tier 200×8 projection)
| | sec/pos | peak GB | GPU-h | rows GB | vectors GB (if all saved) |
|---|---|---|---|---|---|
| ouro14t | 1.8 | 22.6 | 0.8 | 0.48 | 6.3 |
| ouro26t | 5.2 | 43.3 | 2.3 | 0.52 | 7.0 |
| huginn | 4.5 | 37.2 | 2.0 | 2.05 | 34.6 |
| dory | 2.9 | 33.9 | 1.3 | 0.52 | 8.5 |

## Phase A (2026-12-07; approved by researcher with conditions on numerical precision, KL, split, Dory, execution)
- Code: `1a33809` (probe v2 with fp64 KL / non-massive scale / paired F8 fields, `scripts/c1f_precision.py`, `analysis/c1f_f1_native.py`, `configs/c1f/jobs_A.jobs`); aggregation `analysis/c1f_phaseA.py`, figure `analysis/c1f_phaseA_figure.py` (`5958997`); results/docs: the commit after it.
- Queue `configs/c1f/jobs_A.jobs` (27 jobs, 8 GPUs, state `$LF_RAW/c1f/queue/A`): 16:47–17:22, 3.96 GPU-h, **27/27 rc=0**, 0 retries.

| Job group | Shards / GPU-min each | Command (see jobs file for exact flags) |
|---|---|---|
| mechanism F1/F4/F7 fp32 | ouro14t 2×8.8, ouro26t 3×8–10, huginn 4×18–26, dory 2×23 | `$PY scripts/c1f_probe.py --model <m> --split fit --tier mechanism --exp f1,f4,f7 --vec_frac 0.25 --shard k/n --tag mech` |
| jacobian + Krylov 8 | 1 per model, 6–9 | `... --tier jacobian --exp f4,f7 --mags 0.01,0.1,0.3 --krylov 8 --krylov_anchors <anchors> --vec_frac 1.0 --tag jac` |
| precision audit | 1 per model, 2–4 | `$PY scripts/c1f_precision.py --model <m> --n_problems 40 --npos 4 --tag prec` |
| bf16 / fp32 confirmation | 1+1 per model, 1–4 | `... --n_problems 20 --npos 4 --exp f4,f7 --mags 0.003,0.01,0.03,0.1,0.3 --dtype {bf16,fp32} --chunk 512 --stress_frac 0 --vec_frac 0 --tag {bf16conf,fp32conf}` |

CPU analysis (no GPU):
```
$PY analysis/c1f_f1_native.py --model <m> --out results/category1f/F1/f1_native_<m>.json   # existing C1 native_disc states (bf16)
$PY analysis/c1f_phaseA.py --model <m> --outdir results/category1f                         # F1/F4/F7/F8, Krylov, precision, bf16 confirmation
$PY analysis/c1f_phaseA_figure.py                                                          # needs matplotlib
```

| Completed / expected (problems · rows) | ouro14t | ouro26t | huginn | dory |
|---|---|---|---|---|
| mechanism (8 pos) | 200/200 · 682,584 | 200/200 · 682,584 | 200/200 · 2,153,237 (1595 pos) | 200/200 · 1,598,332 |
| jacobian (4 pos) | 30/30 · 24,802 | 30/30 · 24,802 | 30/30 · 46,723 | 30/30 · 63,386 |
| precision (4 pos) | 40/40 · 160 | 40/40 · 160 | 40/40 · 160 | 40/40 · 160 |
| bf16↔fp32 matched rows | 17,200 | 17,200 | 28,240 | 50,800 |
| F1 native (positions) | 25,499 | 25,600 | 23,663 | 25,600 |
| corrupt / missing | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Raw storage (outside Git): ouro14t 4.3 GB, ouro26t 4.3 GB, dory 14 GB, huginn 22 GB. Config hashes: `configs/c1f_actual_manifest.json`.

## Failures and fixes
See `findings/c1f_phase_F0.md` §6. No job failed in the F0 or Phase A queues (`not done: []`). All the problems were in the split/metric/analysis code and were fixed before results were collected (Phase A: `findings/c1f_phase_A.md` §8).

## Resume instructions
- The probe is per-UID atomic: rows first, then vectors, then the completion marker last. Rerunning the identical command skips UIDs whose marker matches the config hash, row count and sha256. Use `--no-verify` to skip the checksum. `--shard k/n` splits the work disjointly.
- The queue driver (`scripts/c1f_queue.py --jobs <file>.jobs --state $LF_RAW/c1f/queue/<name>`) keeps per-job state. On restart it marks dead `running` jobs as failed and retries up to 2 times. `--dry-run` lists pending jobs.
- After any interruption, `UidStore.validate()` (used by `analysis/c1f_smoke_report.py`) reports complete / missing / corrupt / unexpected UIDs.

## Researcher gate decisions
- F0: **pending review** (see `findings/c1f_phase_F0.md` §4).
- Phase A: approved 2026-12-07 with conditions (fp32 dynamics, fp64 KL check, family-level split, Dory non-massive + full reporting, F4/F7 first). Results **pending review** (see `findings/c1f_phase_A.md` §7). Phase B not started.
