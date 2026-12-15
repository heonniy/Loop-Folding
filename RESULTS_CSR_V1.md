# RESULTS — CSR V1 (Corrector · Stride · Recovery · KV mechanism)

Plan: [docs/CSR_V1_CORRECTOR_STRIDE_RECOVERY_H200.md](docs/CSR_V1_CORRECTOR_STRIDE_RECOVERY_H200.md). Run status, deviations, budget: [RUN_STATUS_CSR_V1.md](RUN_STATUS_CSR_V1.md). All tables: [results/csr_v1/tables.md](results/csr_v1/tables.md); figures: `results/csr_v1/figs/fig1–fig7`.
Models: Huginn-3.5B (D=32), Ouro-1.4B / 2.6B (Ouro14t / Ouro26t, D=4), Dory (D=4). Splits: csr-v1 fresh documents (fit / dev / test; nat = HotpotQA contexts, sol = GSM8K solutions). Online methods use no oracle features; finalists frozen (profile hashes) before any test run.

## Headline

1. **Technique 1 (corrector).** An architecture-aware linear corrector (common Jacobian-free basis + exact skip-path Jacobian direction from the model's normalization structure) cuts the local one-step residual by 13–37 % vs Jacobi on Huginn and Ouro (Dory: 1–4 %). This local gain **does not convert into a round**: on matched windows every corrector at K rounds loses to Jacobi at K+1, and in own-cache rollouts at equal rounds/token the effect is zero at the recommended schedules (Ouro s13_12, Dory 4:2, Huginn 8:3+ with Jacobi) and only appears at aggressive schedules. On Huginn the undamped arms collapse in rollout (w8K3 relPPL 3.4 – 4.1e3) although they were locally best; damping to λ = 0.25 (exploratory) gives Jacobi again (1.007 vs 1.006).
2. **Technique 2 (stride).** Safe stride is set by the model's self-recovery, not by the corrector: Huginn commits a full W=8 window after K=1 (S_max(1e-3) = 8.0 at a = 0, 16; 7.7 at a = 24); Ouro S_max ≈ K (+0.05–0.27); Dory 3.3 at K=1, 3.9 at K=2. Feasibility is prefix-monotone (≤ 5 % exceptions).
3. **Self-recovery differs by model.** Huginn: direction-independent geometric contraction (0.75 / loop, 1e-3 after 24 loops). Ouro: 1–3 remaining loops, recovery strongly direction-dependent (random directions amplify on 2.6B). Dory: very strong contraction (0.13 / loop).
4. **KV.** Hidden-state recovery does not recover KV: one approximate token's KV influence persists to +64 tokens on every model and vanishes exactly when that token's KV is replaced by native. Huginn 8:3+: KV-only ≈ 3× hidden-only; Ouro s13_12: KV error is 100 % stale (one terminal refresh makes it exactly 0); Ouro 4:2: the two paths interact super-additively (+0.32–0.45 nat); Dory: both tiny. A corrector that is unstable in rollout amplifies KV error in late banks 12× (Huginn).

## Key numbers (test; full tables in `results/csr_v1/tables.md`)
| | Huginn | Ouro-1.4B | Ouro-2.6B | Dory |
|---|---|---|---|---|
| local residual common / structural / combined (Jacobi = 1) | 0.87 / **0.70** / **0.63** | **0.70** / 0.86 / **0.69** | **0.79** / 0.93 / **0.77** | 0.97 / 1.00 / 0.98 |
| cos(J_skip v, J v) (real-model validation) | 0.73 | 0.03 | −0.01 | 0.19 |
| safe stride S_max(1e-3), Jacobi K=1 / K=2 | 8.0 / 8.0 (W=8) | 1.05 / 2.05 | 1.27 / 2.25 | 3.31 / 3.86 |
| recovery E_{b+1}/E_b, E_{b+2}/E_b | 0.75, 0.55 (0.001 after 24) | 0.73, 0.61 | 0.53, 0.33 | 0.13, 0.02 |
| own-cache relPPL, recommended schedule: Jacobi / best csr arm / prior | w8K3 (12 r): 1.003 / 3.36 / 1.003 | s13_12 (3 r): 1.000 / 1.000 / 1.002 | s13_12: 0.999 / 0.998 / 0.999 | w4K2 (2 r): 0.997 / 0.995 / 0.997 |
| own-cache relPPL, aggressive w4K2 (2 r): Jacobi / best csr / prior | – | 9.70 / 2.58 / **1.13** | 2.96 / 2.08 / **1.19** | – |
| KV 2×2 (recommended schedule, KL): hidden-only / KV-only / joint | 2e-3 / 6e-3 / 9e-3 | 1.4e-2 / 6e-3 / 1.9e-2 | 1.0e-2 / 5e-3 / 1.5e-2 | 3e-3 / 5e-3 / 7e-3 |
| KV-only after refresh of all banks | 4e-3 (approximate) | **0** (stale only) | **0** | 2e-3 |

## Findings
| file | content |
|---|---|
| [findings/csr_v1_corrector.md](findings/csr_v1_corrector.md) | CSR1 fits (L0/L1/L2, LOFO), finalist selection, window and rollout outcome per arm |
| [findings/csr_v1_architecture.md](findings/csr_v1_architecture.md) | (KO) architecture-aware direction: derivation per model, skip-Jacobian validation, common vs structural vs combined on five metrics |
| [findings/csr_v1_round_stride.md](findings/csr_v1_round_stride.md) | (KO) CSR2 K × S surface, safe stride, paired corrector-vs-round test |
| [findings/csr_v1_recovery.md](findings/csr_v1_recovery.md) | (KO) CSR3 recovery curves, matched-norm direction controls, fixed-ε injection |
| [findings/csr_v1_kv_mechanism.md](findings/csr_v1_kv_mechanism.md) | (KO) KV mechanism: concepts, worked examples, 2×2 hidden/KV decomposition, persistence, stale vs approximate, sharing, corrector on/off |
| [findings/csr_v1_rollout.md](findings/csr_v1_rollout.md) | (KO) CSR4 own-cache teacher-forced reference PPL at equal rounds/token |

## Not claimed
- No new schedule or method is locked; no AR generation was run (CSR4 is teacher-forced); exploratory arms (`~ret`, `~l0.25/0.5`, waves 5–6) were added after seeing early test rows and are labelled as such.
