# RUN_STATUS — CSR V1 (corrector · stride · recovery · KV mechanism)

Plan: [docs/CSR_V1_CORRECTOR_STRIDE_RECOVERY_H200.md](docs/CSR_V1_CORRECTOR_STRIDE_RECOVERY_H200.md). Branch `exp/cat1f-error-profiling-h200`.
Status: **stopped for researcher review.** No follow-up policy search, no AR, no main merge, no method lock.

## Budget
- Cap: H200 × 8, 80 allocation GPU-h AND 10 h wall (allocation counted from the stop of the previous workload, 13:52 KST, so setup/coding time is included).
- Ledger: `results/csr_v1/audit/csr_v1_ledger.json` (allocation GPU-h, occupied GPU-h = union of busy intervals per GPU, per-wave job slot-hours).
- Compute was cut off at 21:08 KST (planned 22:00; brought forward because only two tail jobs were left) so that aggregation, reporting and the hand-back fit inside 10 h.
- **Final: 7.28 h wall, 58.3 allocation GPU-h (cap 80 / 10 h), 25.1 occupied GPU-h.** Job slot-hours: wave1 19.2, wave1b 1.2, wave2 33.3, wave3 28.5, wave4 6.5, wave5 3.0, wave6 1.9 (slots overlap on a GPU, so slot-hours exceed occupied GPU-h).

## Waves (queue state: `$LF_RAW/csr_v1/queue/<wave>`; jobs: `configs/csr_v1/jobs/`)
| wave | content | jobs |
|---|---|---|
| wave1 (+ wave1b) | CSR1 (d,T) pairs on policy-v1 fit/dev docs; CSR2/CSR3 test windows with frozen prior controls (`c2_ctl`), driver-anchored windows (`c2_drv`), skip-Jacobian validation | 48 (8 pair jobs moved to wave1b for priority) |
| wave2 | CSR3-KV K0–K6 with Jacobi and prior frozen correctors, schedule variants | 48 |
| wave3 | fresh-test windows of the frozen csr arms (`c2_fit`), CSR4 own-cache replay (`r4_main`) | 40 |
| wave4 | CSR3-KV with the frozen csr arm (corrector on vs off at equal W/K/S) | 10 |
| wave5 | CSR4 Ouro: csr arms with the weighted-sphere retraction (`~ret`) — added after the first CSR4 Ouro rows showed csr arms far behind the retraction-based prior (output-geometry hypothesis) | 4 |
| wave6 | CSR4 Huginn: damped structural arm (`~l0.25`, `~l0.5`), scalar and random controls at w8K3 — added after the first CSR4 Huginn rows showed undamped csr arms collapsing (KL 1–8) | 4 |

## Protocol deviations
Items 1–3 were decided before any test outcome of the affected arm. **Waves 5 and 6 are post-hoc diagnostics** added after seeing early CSR4 test rows; their arms (`~ret`, `~l0.25/0.5`) are labelled exploratory everywhere and are not finalists.

1. **Closed-loop dev pilot dropped.** Finalists chosen on DEV local residual only (rule in `analysis/csr_v1_stage2.py`, frozen in `configs/csr_v1/finalists.json` with profile hashes at 18:20 KST, before any wave3 job).
2. **Huginn c2fit grid reduced** to windows 0:8, 16:8, 0:16 (from 6 windows) for budget; finalists unchanged.
3. **Precision guard in CSR1 fitting**: pairs with ‖d‖/‖x‖ < 1e-4 or ‖T‖/‖x‖ < 1e-5 (FP32 floor) excluded; excluded fraction per split in `csr1_fits.json`.
4. **Seven Huginn V5-adapter KV jobs cancelled** (18:37) for budget (marked done with a note in the wave2 state); the corrector-on/off KV comparison for Huginn is carried by wave4 (csr structural arm) and one finished V5 shard.
5. **Queue concurrency raised** (wave3 per_gpu 1 → 3, memory-guarded) so that every job type gets documents before the cutoff.
6. **Huginn csr window grid missed the last window (a=24)**: the closed-loop window evidence for csr arms covers a = 0, 16 (W=8) and a = 0 (W=16) only.
7. **Partial coverage at cutoff**: jobs still running at the cutoff were stopped; every aggregate reports its n (positions / tokens / documents). Per-document stores are atomic (UidStore), so only complete documents enter the aggregates.

## Code changes
- New: `src/loopfold/csr_v1.py`, `scripts/csr_v1_{split,window,kv}.py`, `analysis/csr_v1_{fit,stage2,report,figs,ledger}.py`, `tests/test_csr_v1_unit.py`.
- Modified: `scripts/policy_v1_replay.py` — `--split {pv1,csr}`, `--ns` (store namespace), imports `csr_v1` (FeatOp registration) and installs the norm-statistic taps when `--ns != policy_v1` (pure observation). Default behaviour (policy-v1) unchanged except the config hash of new runs.

## Integrity checks run during the session
- Replay integration of the new FeatOp correctors (Huginn, FP32, 1 dev doc, w8K3): a FeatOp with all-zero coefficients reproduces Jacobi exactly (KL 1.8e-3 / ΔNLL −1.7e-2 identical); FP32 and BF16 give the same collapse for undamped csr arms; the frozen simple prior operator `v3:s0.5` collapses the same way (KL 8.3). → the Huginn own-cache collapse of undamped propagating correctors is a property of the rollout, not a precision or integration defect.
- Same arms in the window script at the last window (a=24, W=8, K=3, S=8, native anchor): KL 1e-6–4e-4 — the collapse needs the compounding over consecutive windows and tokens (own cache).

## Cutoff / not run
- At 21:08 KST one job was still running (`r4_huginn_nat_s0`, CSR4 Huginn, 3 of 6 documents done); it was stopped and its queue state marked done with a note. Huginn CSR4 therefore has 31 documents instead of 32.
- Huginn V5-adapter KV panel (`kv_v5a`): 2 documents (deviation 4).
- Huginn csr-arm windows: a = 0, 16 (W=8) and a = 0 (W=16) only (deviations 2, 6).
- Not run by design: any policy search, AR generation, final method lock, main merge.
- Aggregation (`analysis/csr_v1_aggregate.sh`) was rerun after the cutoff from the raw stores; the CSR1 refit reproduces all four frozen profile hashes exactly.
- Every aggregate reports its n; only complete documents enter (atomic per-document stores).
