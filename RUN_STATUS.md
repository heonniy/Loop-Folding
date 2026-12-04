# RUN_STATUS — Category 0 / 1 on henn (H200 x8)

Branch `exp/cat0-1-h200`. Raw data under `LF_RAW=~/lf_raw` (not in git). Models under `~/lf_models` / HF hub cache,
revisions pinned in `src/loopfold/registry.py`. Envs: `kvp` (Ouro, Huginn; torch 2.6.0+cu124, transformers 4.54.1),
`lf` (Dory). Profiler: Nsight Systems 2026.1.3 (`~/lf_tools/nsys`); Nsight Compute not installed (no `ncu` on host).

## Preflight
| item | status | evidence |
|---|---|---|
| adapter validation T1–T6, 4 models | done, pass | `~/lf_raw/validation/{model}.json` (T3 divergences only at logit margin <= 0.125) |
| bf16 / fp32 noise floor | done | `~/lf_raw/validation/{model}_noise.json` |
| CUDA-graph decode == eager | done 8/8 identical (ouro14t) | `tests/test_graph_gen.py` |
| grading fixtures | 25/25 pass | `tests/test_grading.py` |
| frozen selection | done | `configs/selection.json` (sha 14f5abf4…) |

## Category 0
| config | status | output |
|---|---|---|
| E0-2 decode B{1,4,16,64} x ctx{512,2048} x {D, D/2}, eager+graph, 3 reps | done (KV-memory skips logged in JSON) | `~/lf_raw/e02/{model}.json` |
| E0-2 recurrent share | done (eager events + graph depth-fit) | `results/category0/e02_headroom.json` |
| E0-2 grouped W diagnostic + request-batch control | done 4 models (ouro26t B16 c2048 W4: harness OOM, not measured) | `~/lf_raw/e02/{model}_group*.json`, `figures/e02_headroom.png` |
| E0-2 Nsight Systems timelines (decode B{1,16} c2048, D and D/2) | done 4 models | `results/category0/e02_nsys_{model}.json` |
| E0-2 Nsight Compute counters / nsys GPU-metrics | **unavailable**: ncu not installed; nsys `--gpu-metrics-devices` fails with ERR_NVGPUCTRPERM (container lacks counter permission) | — |
| E0-1 probe (12+4+4+4 items, d_ref) | done (stopped early once pilot launched) | `~/lf_raw/e01/probe` |
| E0-1 pilot, all discovery IDs (543/model), D and D/2 (+Huginn 4/8, Dory 1, Ouro-1.4B 1), caps: Ouro/Dory 8192, Huginn 3584 (ctx 4096) | done, 4 models | `~/lf_raw/e01/pilot`, `results/category0/e01_pilot.json`, `figures/e01_depth_discovery.png` |
| E0-1 cap sensitivity (82 Ouro-1.4B MATH500/MMLU-Pro items truncated at 8192, d2+d4 at 16384) | d2 done; d4 done (82/82) | `~/lf_raw/e01/capsens`, `findings/gate_c0.md` |
| E0-1 reproducibility check (12 items, d2/d4, T 9216/17408, repeated run) | done | `~/lf_raw/e01/repro*_T*`, `findings/gate_c0.md` |
| E0-1 held-out (frozen plan `configs/heldout_plan.json`) | Huginn d8/16/32 done; Dory d1/2/4 done; Ouro-1.4B d2/d4 done; Ouro-2.6B d2/d4 done | `~/lf_raw/e01/heldout`, `results/category0/e01_heldout.json` |

Resume: every generation job is resumable (`scripts/run_gen.py … --tag <tag>`; finished uids are skipped; `--shard k/n`, `--reverse` helper workers).
Queue runner: `~/lf_raw/gpuq.sh` (jobs `~/lf_raw/jobs.txt`, log `~/lf_raw/logs/gpuq.log`); `~/lf_raw/reaper.py` stops duplicate forward workers once a held-out (model, depth) is complete.

## Category 1
| stage | status | outputs |
|---|---|---|
| C1-A native tier (543 prob x <=128 pos, all boundaries) | done 4 models | `~/lf_raw/c1/native_disc`, `results/category1/geometry`, `figures/c1a_geometry.png`, `findings/c1a_geometry.md` |
| C1-B/C/D intervention tier (200 prob x 8 pos, fp32) | done 4 models | `~/lf_raw/c1/probe_disc`, `results/category1/probe_*_probe_disc.json` (`analysis/c1_probe_report.py`) |
| E1-8 cross-token locality | done 4 models | `results/category1/crosstoken_*_probe_disc.json` (`analysis/c1b_crosstoken.py`) |
| E1-13 Jacobian tier (30 prob x 4 pos) | done ouro14t, huginn; dory done; ouro26t not run (direction sweep used instead) | `~/lf_raw/c1/jac_disc`, `results/category1/jacobian_*_jac_disc.json` |
| C1-E strata / cross-model | done | `results/category1/strata_*.json` (`analysis/c1e_strata.py`), `findings/c1e_synthesis.md` |
| key-claim figure | done | `figures/c1_key_claims.png` (`analysis/c1_key_figure.py`) |
| Category 2 | **not started — awaiting researcher review** | — |

## Deviations / decisions log
- Truncated generations (finish=len/ctx) are never counted correct (strict accuracy); lenient accuracy reported alongside.
- Huginn native context is 4096 (freqs_cis); Huginn cap 3584 new tokens.
- Dory: 2 massive-activation coordinates (1239, 1939) hold ~96% of state energy -> all Dory geometry/probe norms reported with them masked (raw kept as `_raw`/unmasked JSON).
- Native Ouro/Huginn HF caches are broken in transformers 4.54.1; the native reference for validation is no-cache recompute.
- E1-6 predictors measured from exact anchor/history only (approximate-history prediction not measured; listed as follow-up).
- C1 probe report bootstrap rewritten to numpy per-uid arrays (same statistic, faster); no change in definitions.
- bf16 batched greedy output depends on batch shape (static cache length / batch size); repeated identical runs are bit-identical.
  Cap-sensitivity d2 comparison is therefore not a pure cap ablation (documented in gate_c0).
- Held-out helper workers (`--reverse`) added for slow Ouro d4 shards; duplicates are deduplicated by uid in the summaries.

