# Coding agent instructions

Read [README.md](README.md) in full before implementing or running experiments. It is the authoritative Category 0/1 protocol dated 2026-12-03.

- Start with environment and adapter validation; reuse authorized existing code when available, record provenance. Do not change unrelated repositories.
- Category 0: only E0-1 depth necessity and E0-2 sequential bottleneck/headroom. No KV ablation or extra research questions.
- Category 1: execute substages A through E in order. Analyze completed results, investigate exceptions, write the stage verdict, and stop for researcher review at each gate. Do not launch all configurations or Category 2 automatically.
- H200 x8 may be used within actual allocation. Pilot before scaling, shard jobs, keep RUN_STATUS.md and manifests accurate. Never fabricate or silently omit results.
- Keep public repository free of secrets, restricted raw data/tensors and weights. Commit reproducible code/configs and permitted aggregate results.
- Researcher-facing RESULTS.md must synthesize a small number of evidence-backed takeaways and concrete implications for Predictor, Corrector and later Stride/Window. Full metrics and negative results belong in the linked appendix. Follow the reporting contract in README.md.

## Category 1-F extension — exp/cat1f-error-profiling-h200 only

The researcher has requested the C1F H200×8 experiment plan. For this branch, the authoritative extension is [docs/C1F_H200_EXPERIMENT_PLAN.md](docs/C1F_H200_EXPERIMENT_PLAN.md) and [configs/c1f_plan.json](configs/c1f_plan.json). The completed Cat0/C1-A–E protocol and results are historical, not tasks to rerun. Follow F0 → Phase A (F1,F4,F7,F8) → Phase B (F2,F3,F5,F6) → Phase C (F10,F9,F11) with researcher review at each gate. Start with F0 implementation and smoke only when actual GPU allocation is available. Preserve existing branch, pinned models, fixed-depth reference and exact-prefix-KV analysis. No final solver or policy lock-in, no automatic Category 2/3 or free-running AR, no main merge. Maintain RUN_STATUS_C1F.md, commit new reproducible code/tests then results separately. Offline oracle features must never enter deployed decision rules. Never report planned experiments as completed. Respect the full C1F reporting and privacy contract.

## Correction-centric B+ extension (2026-12-08)

Researcher has authorized the expanded H200×8 correction-operator search, up to **80 GPU-hours AND 10h allocation wall-time**, within actual hardware allocation. Read [docs/CORRECTION_OPERATOR_SEARCH_H200.md](docs/CORRECTION_OPERATOR_SEARCH_H200.md), [docs/CORRECTION_OPERATOR_LITERATURE.md](docs/CORRECTION_OPERATOR_LITERATURE.md), and [configs/corrop_search.json](configs/corrop_search.json). These supersede the earlier Phase B/C ordering and intermediate review stops for this bounded scope only. F0/Phase A are completed historical results. Execute C0→C6 with internal budgeted gates; prioritize actual correction traces, local-JVP oracle headroom, offline and online operator tournament, independent heldout and measured grouped timings. Keep old results untouched. No final algorithm lock, no main merge, no full backbone training/free-running AR without separate approval. Mandatory novelty audit against LoopFold Eq3, DEER/DeepPCR, Quasi-DEER/ELK, LDS unification and 2026 Parallel Broyden. Do not report planned work as completed. Stop on final gate/budget, commit actual code/results and findings, report failures honestly.
