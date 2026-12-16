# RUN STATUS — LF V2

- Plan commit 2e6ed4c. Branch `exp/cat1f-error-profiling-h200`. Namespace `lf_v2` only; no pre-existing file was modified except the lf_v2 registration in `AGENTS.md`.
- Allocation: H200 × 8 (pod henn). Started about 17:20 KST 2026-12-16. The researcher lifted the GPU-hour limits of the plan ("한도없이") and asked for all phases, so the phases run back to back; each phase is still reported and pushed separately.
- Not run (needs separate approval in the plan): free-running AR generation, main merge, final method lock.
- Raw stores: `$LF_RAW/lf_v2` (tensors, per-document npz, profiles). Committed: code, job files, frozen finalists with profile SHA-256, aggregates, tables, figures.

## Reproduce
```bash
export LF_RAW=... LF_PY_KVP=<env for Huginn/Ouro> LF_PY_LF=<env for Dory> HF_HUB_OFFLINE=1
python scripts/lf_v2_jobs.py waveT1                       # job files in configs/lf_v2/jobs
bash scripts/lf_v2_pipeline.sh waveT1:1                   # queue on all GPUs
python analysis/lf_v2_agg.py test1 --pool 1 --out results/lf_v2/phase1/test1.json
python scripts/lf_v2_kv.py --model huginn --panel nat --role dev --n_docs 2 --N 24 --sched 8:2+ --arms 'stale=none|stale;k=none|mix:xp_uni' --profile $LF_RAW/lf_v2/profx/uni_huginn.pt --exp smoke --tag smoke   # smoke
python -m pytest tests/test_lf_v2_unit.py
```

## Waves
| wave | content | jobs | state |
|---|---|---|---|
| A, A2 | KV headroom, causal K/V / depth / layer swaps, first moments | see job files | done |
| X, X2, Y | moments for the fits on Jacobi and on own-policy trajectories | 128 (X2), 204 (Y) | done |
| B, B2 | closed-loop dev, first and second iteration | 102, 102 | done |
| T1 / L1 / M1, M1b | frozen test (256) / long (1024) / isolated latency | 60 / 14 / 18, 5 | done |
| S | loop-skipping control for the hidden correction | 78 | done (5 Dory/Ouro shards being retried; affected rows have 60–72 docs instead of 96) |

## Deviations and incidents
1. The skip control (wave S) was added **after** the frozen test, when the fitted coefficients turned out to mean "return the committed input". It changes the interpretation of `h2`, not the frozen numbers.
2. Finalists were frozen at 01:41 KST while the last 12 Dory dev shards of B2 were still running; no finalist changed afterwards. A 2-document smoke of the test jobs ran after the freeze.
3. Test documents 64–127 of role `test` are reserved for Phase 4 and unused in Phase 1.
4. Latency: first Huginn attempt crashed on a missing CUDA stream synchronization before graph capture; fixed and rerun alone (M1b).
5. L1 was restarted with larger batches for speed; documents, arms and settings unchanged.
6. Waves S, F and L1 shared GPUs; memory failures were retried.
