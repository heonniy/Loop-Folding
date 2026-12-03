# Coding agent instructions

Read [README.md](README.md) in full before implementing or running experiments. It is the authoritative Category 0/1 protocol dated 2026-12-03.

- Start with environment and adapter validation; reuse authorized existing code when available, record provenance. Do not change unrelated repositories.
- Category 0: only E0-1 depth necessity and E0-2 sequential bottleneck/headroom. No KV ablation or extra research questions.
- Category 1: execute substages A through E in order. Analyze completed results, investigate exceptions, write the stage verdict, and stop for researcher review at each gate. Do not launch all configurations or Category 2 automatically.
- H200 x8 may be used within actual allocation. Pilot before scaling, shard jobs, keep RUN_STATUS.md and manifests accurate. Never fabricate or silently omit results.
- Keep public repository free of secrets, restricted raw data/tensors and weights. Commit reproducible code/configs and permitted aggregate results.
- Researcher-facing RESULTS.md must synthesize a small number of evidence-backed takeaways and concrete implications for Predictor, Corrector and later Stride/Window. Full metrics and negative results belong in the linked appendix. Follow the reporting contract in README.md.
