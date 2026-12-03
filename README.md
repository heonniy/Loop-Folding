# Loop-Folding — Category 0 & 1 Experimental Specification

**Date:** 2026-12-03 | **Status:** planned, no new GPU results yet.

## Objective and scope

Preserve the quality of pretrained looped transformers at a fixed full-depth reference while reducing sequential latency and redundant recurrent computation, without additional training. Later framework: Predictor / Corrector / Convergence-aware stride / Compute-aware window. This study is characterization only: do not implement or select the final predictor, corrector, stride, or window policy yet.

Category 0 has exactly two motivation questions. Category 1 is the main investment. Do not expand Category 0 into token-level exit studies, KV/readout depth ablations, cache optimization, or exhaustive multi-GPU serving experiments. KV is a controlled condition, not a research question. Work phase by phase, analyze before scheduling the next phase; do not launch the entire grid at once. H200 x8 may be used for long runs if the available allocation permits.

## 0. Preflight and reproducibility (mandatory)

- This repository was empty at specification creation. Inspect authorized existing batch-loop implementations/results if locally accessible; candidate prior branches: research/training-free-parallel-depth-poc-20261116 and research/parallel-depth-adaptive-h200x8-20261121. Record source commit, adapters and differences. If unavailable, implement minimal validated adapters here, do not assume previous results. Do not alter other repositories.
- Verify model checkpoints/revisions, supported fixed-depth API, native recurrent boundaries (including model-specific input injection, normalization, position, cache layout, iteration embeddings if any, and native coda/readout). Disable adaptive exit for fixed-depth experiments. Do not silently change base vs Thinking variants; log exact checkpoint and prompt template. Proposed primary Ouro Thinking variants for reasoning; if previous work used base, explicitly record the change and preserve base as optional sanity comparison, not silently mix. Dory use BF16, native supported depth. Huginn initialization may be stochastic: pin seed and reuse initial state for paired runs.
- Validate instrumented sequential forward against unmodified native forward on identical inputs, cache, seeds, precision; report logits/NLL/top1 differences, deterministic replay/noise floor, actual loop count. Verify native generation and answer extraction with hand-checked fixtures, including truncation, invalid answer, multiple choice, numeric normalization. Validate that perturbation zero reproduces reference. No results from unvalidated adapters.
- Record actual H200 hardware, CUDA/driver/PyTorch, model/dataset revisions and hashes, prompt/decoding/scoring, seed, sample IDs, cache mode, batch/context, GPU assignment, measured time, failure/OOM and completed counts. Use BF16 backbone with FP32 reductions; use FP32 subset only when supported. No invented metrics or imputed failures.
- Repo is public: commit code, specs, summaries and permitted aggregate artifacts only; no secrets, machine paths/credentials, restricted dataset content, checkpoint weights, or raw tensors. Store raw artifacts on authorized local storage, with manifest/hash and relative references. Respect dataset/model licenses.

### Models and initial fixed depth

| Model | Reference D | Category 0 sweep |
|---|---:|---|
| Huginn-3.5B (tomg-group-umd/huginn-0125) | 32 | 4, 8, 16, 32 |
| Ouro-1.4B | 4 | 1, 2, 4 |
| Ouro-2.6B | 4 | 1, 2, 4 |
| Dory1.0-4B BF16 | 4 | 1, 2, 4 |

These are proposed reference settings, not globally optimal depths. Verify native support; do not use extrapolated depths for headline results. Category 1 captures every intermediate recurrent boundary up to D. Analyze families individually, and use normalized depth and recurrent block work as secondary cross-model axes; 1 loop is not comparable in compute across models.

Official references: https://huggingface.co/tomg-group-umd/huginn-0125 ; https://arxiv.org/abs/2502.05171 ; https://ouro-llm.github.io/ ; https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 .

## 1. Dataset audit and frozen selection protocol

Do not equate publication date, difficulty and depth necessity. Need benchmarks where these small models can solve a meaningful fraction at D, and where cutting depth may hurt. Include recent tasks, legacy comparability, an externally calibrated difficulty ladder, and non-math reasoning.

| Dataset | Role | Initial sample / strata |
|---|---|---|
| SmallMath (MathArena, Nov 24 2026) | primary fresh benchmark, 600 integer-answer 2026 problems; externally estimated six difficulty levels | 100 per level, 600 total; pilot 25 per level |
| GSM8K-Platinum (2025) | easier/legacy math, corrected evaluation labels; not contamination-free | 300 seeded problems after 100 pilot; expand to available full set only if useful for CI |
| MATH-500 | intermediate/hard legacy comparison; MATH source levels/topics | 500 total, pilot 100 stratified by source level |
| MMLU-Pro (2024) | non-math reasoning / knowledge control | 400, seeded stratified across physics, chemistry, engineering, law or other predeclared non-math subjects; pilot 100, preserve option permutations and scoring |
| GSM-Symbolic (2024) | Category 1 controlled complexity, not headline motivation | 400 matched template variants across available M1/main/P1/P2 or verified equivalents; hold out template families, distinguish NoOp distractor from step difficulty |

SmallMath official: https://matharena.ai/smallmath/ ; https://huggingface.co/datasets/MathArena/smallmath (600 rows, level and stable_id fields, public train split used only for evaluation, CC BY-NC-SA 4.0). Difficulty is estimated from external model solve patterns, not guaranteed to order these checkpoints. Do not train or tune on the dataset. Check pinned version, transformations, answer validity and provenance, use integer grader; no blanket contamination-free claim. Other references: https://platinum-bench.csail.mit.edu/ ; https://huggingface.co/datasets/madrylab/platinum-bench ; https://huggingface.co/datasets/HuggingFaceH4/MATH-500 (subset from Let's Verify Step by Step, original MATH 2021, not a fresh benchmark); https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro ; https://huggingface.co/datasets/apple/GSM-Symbolic ; https://machinelearning.apple.com/research/gsm-symbolic .

Remove ARC-Easy/Challenge and HellaSwag from core. AIME 2026/BBEH optional only if pilot reveals ceiling or useful solvability; otherwise avoid floor effects, overlap (SmallMath includes AIME items), and extra sweeps. For SmallMath and MATH use native difficulty labels, GSM-Symbolic use template complexity, MMLU-Pro subjects are domains not difficulty labels. Treat prompt length, reasoning length and task format as confounders. Never derive difficulty from the same depth-gap outcome.

Before pilot, freeze sample IDs and discovery/held-out split by problem (and template family for GSM-Symbolic; group near duplicates). For SmallMath use 25 discovery and 75 held-out per level; for others analogous disjoint stratified pilot/confirmation. Pilot all four checkpoints across candidate benchmarks at D and half D with identical problem IDs. Report floor/ceiling, invalid/truncated rate and per-depth scoring. Proposed target eligibility for further work: full-depth accuracy at least 15% and meaningfully above chance for MCQ; observed half-depth loss around >=5 percentage points as a screening heuristic, not a required effect or paper claim. For weak/noisy strata distinguish floor, ceiling and true depth-insensitivity; preserve all pilot results and negative controls, allow smaller positive gaps with uncertainty. Confirm on held-out set with paired CI, never select only favorable problems. If full depth is poor across a benchmark, demote to descriptive stress test rather than repeatedly tuning prompts or redefining difficulty. Record actual sample size and CI. Category 1 should include both depth-sensitive and depth-insensitive controls plus representative random cases, not only full-depth successes. No need to run every Category 1 perturbation on every candidate dataset.

## 2. Category 0 — ONLY TWO motivation experiments

### E0-1: Full-depth necessity

Question: Does cutting the native reference depth reduce task accuracy in workloads of practical interest?

Run actual autoregressive inference with each fixed depth independently (entire generation, consistent native cache mode, no separate KV ablation). Same checkpoint, problem IDs, prompt, scoring, temperature/greedy and output budget across depths. Use native format (base few-shot vs Thinking chat if applicable); no ground-truth answer leakage. Math use final-answer scoring, MMLU-Pro official-style answer extraction; distinguish invalid/truncated from incorrect, report generation length and cap sensitivity on a small subset if truncation substantial. Use a pilot to set per-model/task sufficient output caps (e.g., 512/1024, longer for Thinking if needed), freeze before held-out evaluation. Do not compare fixed-token teacher forcing as task accuracy.

Primary output: compact model x benchmark x difficulty accuracy table (all depths, absolute percentage-point loss at D/2 and D/4 where supported), paired bootstrap 95% CI by problem; correct-at-D / wrong-at-short and reverse counts, denominators; floor/ceiling flags. One small-multiples plot of accuracy vs depth; identify which datasets/difficulty strata have meaningful depth benefit, what workload is not a target, and whether each model is a viable target. No separate token-level depth necessity or early-exit study.

### E0-2: Sequential depth bottleneck and GPU headroom

Question: Does serial dependence constrain single-request/low-batch decode latency while useful GPU compute capacity remains available?

Use one H200 per independent measurement; eight H200s are study capacity, not evidence that eight GPUs must serve one request. Start B={1,4,16,64}, context={512,2048}, native D and half D; batch 32/128 only if needed to locate saturation. Fixed-length decode microbenchmark (warmup, 128 measured token steps, at least 3 independent repetitions; report median/P95 and variability) with real model kernels/cache, no instrumented hidden/logit collection. Report TPOT, recurrent block share, throughput and memory. Use CUDA events outside inner loop, NVTX ranges and Nsight Systems on small representative subsets; Nsight Compute counters for selected kernels in separate runs. Record profiler versions and availability.
- Distinguish device timeline idle gaps (no executing kernel) from in-kernel resource underutilization (SM active, occupancy, tensor-core activity, achieved compute throughput, DRAM throughput); report measurement windows, denominators and counter definitions. Low occupancy alone is not proof of idle compute or dependency causation. Distinguish memory-bound and launch-bound behavior, compare eager versus CUDA graphs if supported to remove launch overhead.
- Crucial controlled diagnostic: using exact captured states and matching prefix/context/loop-specific inputs, run W={1,2,4,8} independent recurrent block evaluations batched or concurrent on the same GPU, where native depth/memory permits (for short D, W<=D). Compare identical total evaluations serial versus grouped, with the same shapes and equivalent cache accesses; no quality claim and no solver. Verify per-row outputs within precision tolerance. Measure T_seq(W), T_group(W), ratio, effective SM/tensor/DRAM metrics. Also compare ordinary independent request batching as a control; record replicated KV and batch/layout overhead. This oracle-ready-state diagnostic intentionally removes depth dependencies and quantifies possible hardware headroom, NOT achievable end-to-end speedup. If adapter cannot match actual attention/cache shapes, label it a proxy and do not claim direct evidence.
- Optional multi-GPU diagnostic only if single-GPU results justify it and actual target needs it; report communication separately, never infer unused GPUs from DP scaling.
- Primary output: one compact per-model low/high-batch headroom plot/table, representative timeline, recurrent latency share, evidence-backed distinction between sequential critical path and resource bottleneck. If no meaningful grouping benefit or already saturated, report this openly and narrow the target regime.

Profiler docs: https://docs.nvidia.com/nsight-systems/UserGuide/index.html ; https://docs.nvidia.com/nsight-compute/ProfilingGuide/ .

**Gate C0:** summarize in two figures, two conclusions: (1) workloads needing depth (2) exploitable serial bottleneck/headroom. Include negative results. Continue Category 1 on a predeclared representative model/workload panel; if no quality or hardware headroom, flag no-go before spending large resources. Do not over-expand motivation.

## 3. Category 1 — deep recurrent characterization

### Shared collection and scale

Let h_i be the actual recurrent input state at logical boundary i (not arbitrary layer output). h_{i+1}=F_i(h_i; fixed context, prefix KV, model-specific auxiliary inputs). Delta_i=h_{i+1}-h_i, g_i(h)=F_i(h)-h. Store exact sequential reference h_0...h_D for the same token/context and fixed seed. Use actual generated reference sequences and teacher-force those same tokens with exact full-depth prefix cache for local experiments. Where gold rationale is available, a separate gold teacher-forced subset is useful; do not concatenate future answers to the causal prefix. Distinguish reference top1 agreement from correctness. No KV optimization; branch/clone mutable cache per intervention, ensure no cross-run contamination. Readout uses model-native coda/head at the chosen boundary; mark if intermediate readout unsupported. In all perturbation/rollout tests specify fixed prefix cache and current-token state; no claim about free-running approximate KV safety.

- Native tier: up to 2,000–3,000 problems/model (actual core availability, extend representative controlled templates only after review), up to 128 sampled decode positions/problem spanning early/middle/late and final answer, plus prompt-end positions if useful. Record full generation and sample positions with seed rather than simply taking first 128. Collect all native depth states for sampled tokens. In short MCQ include answer positions and do not duplicate tokens. Raw state tensors in BF16, compute norms/differences in FP32; record actual dtype, shape, bytes. Collect top-k, target log probability, entropy, margin, NLL, top1; compute exact full-vocabulary KL online in chunks when feasible, label approximations explicitly (top-k alone cannot recover exact KL). Full logits only stratified subset.
- Perturbation tier: start 200 problems/model x 8 positions x 3–5 anchors; scale toward 800–1,200 problems/model x 16–32 positions only for informative paired contrasts after pilot. Maintain random sample plus stratified tails (high/low update, prediction error, difficulty and correctness), store selection weights and report representative estimates separately from stress cases. For Ouro/Dory cover available anchors. No full cartesian sweep of all direction x magnitude x depth x token configurations upfront.
- Jacobian tier: start 30 problems/model x 4 positions x selected anchors; expand up to 300 x 8 where justified. JVP/VJP or central finite differences; no dense Jacobian by default. Save vector seeds, epsilon, approximation error, numerical floor. Use gradient-capable verified implementation or report unsupported. 
- Metadata: model/checkpoint/revision, dataset/version/ID/template, difficulty label/source, split, problem correctness/depth sensitivity, prompt/generated position, token ID/text or type (numeric/operator/lexical/structural/answer with tokenizer-aware labels), h_i and optional native gate signal, context length, seed, cache mode, precision, batch, device. Stratified internal block state/norm/attention/MLP only if needed to explain findings; not default.
- Use local sharded safetensors/chunked tensor storage plus Parquet/JSONL metrics and immutable manifests. Estimate storage from measured tensor shapes and disk quota before expansion; reconstruct Delta from h instead of duplicating storage; checkpoint resumably by model/problem shard with checksums. Keep raw metrics and code reproducible.

### C1-A Native trajectory geometry (first)

| ID | Experiment | Measurement / reason |
|---|---|---|
| E1-1 | State/update magnitude | norm, RMS, relative update; all depths; quantile bands, decay/plateau/oscillation, near-zero updates separately |
| E1-2 | Update direction consistency | cosine(Delta_i,Delta_{i+1}); full depth x depth direction matrix, lags and negative cos; near-zero norm exclusion |
| E1-3 | Curvature/linearity | second difference, normalized curvature proxy, path length vs chord (straightness); distinguish direction and magnitude changes |
| E1-4 | Dimensionality | centered PCA vs uncentered SVD, explained variance/effective rank/reconstruction error; per-token rank capped by D, pooled per-model subspace on discovery and held-out projection; compare random/matched controls |
| E1-5 | Regime and periodicity | depth-wise change points, lag similarities/distances and output changes; do not force early/middle/late regimes or infer periodicity from 4 steps |

Required per-model plots and comparisons: median/quantile trajectories, representative and counterexample trajectories, direction heatmap, rank/reconstruction, depth/difficulty/token position. Check whether raw cosine is dominated by shared mean or magnitude; compare centered states and updates. Analyze native short-D models without inventing long extrapolations. Gate: identify robust patterns, exceptions, candidate explanatory tests and whether follow-up is needed before C1-B.

### C1-B Predictability (characterization, not method optimization)

| ID | Experiment | Measurement / reason |
|---|---|---|
| E1-6 | Multi-horizon state prediction | constant, last-update linear, mean update (last 2–4), second-order if history available; exact anchor/history and approximate history separately; h=1,2,4,8,16 subject to remaining native depth |
| E1-7 | State vs update predictability | predict next update from past updates, reconstruct state from same anchor; compare common-scale errors, relative errors and gain over constant; one-step vs accumulated errors and direction |
| E1-8 | Cross-token locality | previous-token trajectory update reuse; compare same token ID/different context, neighboring tokens, distant same-problem, random matched cross-problem; align depth and available context |

Do not use future truth to initialize a deployable predictor; oracle/true-history is analytical only. Include history/seed availability and additional backbone cost in implications. Evaluate hidden relative error, cosine, target NLL/top1 using native readout when possible; do not claim low K0 error implies fewer correction rounds. Report error by anchor x horizon, cross-token improvement over simple controls, when simple prediction fails. Gate: decide whether any predictor complexity is justified for future Category 2, not implement it now.

### C1-C Perturbation and error propagation (core numerical evidence)

Compare matched true input h and perturbed h+e, same F_i and auxiliary inputs. E_in=||e||, E_out=||F_i(h+e)-F_i(h)||, E_drift=||g_i(h+e)-g_i(h)||. Report R_out=E_out/E_in, R_drift=E_drift/E_in, paired difference/log ratio where valid, fraction R_drift<R_out, tails, actual post-cast injected error and zero-control floor. Use same denominator and avoid near-zero numerical artifacts.

| ID | Experiment | Measurement / reason |
|---|---|---|
| E1-9 | State vs drift sensitivity | paired errors for actual constant/linear prediction errors and isotropic perturbations; same token/depth/cache; establishes local suitability, not solver success |
| E1-10 | Magnitude and direction | relative e/h = 0.1,0.3,1,3,10,30%; 100% stress subset only; random (multiple directions/seeds), state-aligned, update-aligned/orthogonal, pooled PCA/off-subspace, true predictor-error directions (native magnitude and normalized); ± directions when practical |
| E1-11 | Multi-step propagation | one injection at anchor then exact sequential recurrence to D; G(a,b)=||h_hat_b-h_b||/||e_a||, absolute and relative errors, recovery vs amplification and final output |
| E1-12 | Cumulative drift error | use coherent estimated windows from E1-6 (not unrelated independent errors alone); eta_i=g_i(h_hat_i)-g_i(h_i); compare norms of partial sums and sum of norms, coherence, pairwise angles vs randomized sign/direction control; exact anchor; quantify cancellation or amplification and output impact |
| E1-13 | Local Jacobian | directional Jv and (J-I)v gains for actual errors vs random; estimate leading singular values via power iteration JVP/VJP if supported, check convergence/finite difference precision; multi-step tangent products on subset |

E1-12 identity: with true anchor and fixed context, cumulative update estimate minus true future state is sum eta_i. With approximate anchor add anchor error; do not hide it. Distinguish smooth true trajectory, small update, local contraction, and drift robustness; none implies the others. E1-13 is optional depth of analysis conditional on E1-9/10 evidence, not a blocker if unsupported; report limitations. Jacobian local estimates are not certified global bounds. No multi-round solver comparisons yet. Gate: summarize when state vs drift is preferable, whether cumulative error cancels or accumulates, where perturbations recover, whether numerical evidence generalizes across models. If ambiguous, design one discriminating follow-up and rerun before advancing.

### C1-D Hidden-to-output sensitivity

Reuse interventions and rollout data from C1-C to avoid redundant GPU runs.

| ID | Experiment | Measurement / reason |
|---|---|---|
| E1-14 | Hidden vs output error | relative L2/cosine/update error vs exact logit KL, top1 agreement, top-k overlap, target NLL delta; paired bins, rank correlation, counterexamples small hidden/large output and reverse |
| E1-15 | Intermediate vs final | readout after injection vs readout after remaining exact recurrence to D; 2x2 agree/disagree table, output recovery and delayed damage; distinguish same-depth true token vs full-depth reference |
| E1-16 | Empirical output robustness | error magnitude/direction sweep, agreement probability curves, empirical first tested failure intervals and non-monotonic cases; no certified radius. Relate to depth, native margin/entropy, update consistency and difficulty; distinguish offline truth-dependent features from inference-observable ones |

No threshold/tolerance selection yet. Output stability alone does not guarantee correct committed hidden or future KV. Gate: identify which hidden error measures are meaningful, conditions under which output stays robust, failure modes and candidate observable features for later stride work.

### C1-E Synthesis across models and workloads

| ID | Experiment | Measurement / reason |
|---|---|---|
| E1-17 | Difficulty-dependent dynamics | compare external difficulty strata within each benchmark and matched GSM-Symbolic template families; control prompt length, generated position/type, output correctness, model, task format; report association not causality unless design supports it |
| E1-18 | Cross-model dynamics | compare individual model distributions, native/normalized depth and recurrent work; Ouro size comparison within same checkpoint type, no pure parameter-size causal claims; explicitly flag shared vs model-specific observations |

Analysis standards throughout: report counts and missingness; paired comparisons, problem-level (or template-cluster) bootstrap 95% CI, median and P10/P25/P75/P90/P95/P99, means/std, per-model/depth/difficulty and selected token strata; avoid treating correlated token/depth observations as independent. Keep discovery vs held-out separate, test patterns on held-out samples with predeclared comparisons; label exploratory multiple comparisons, do not promote chance findings. For small cohorts report uncertainty and avoid sweeping claims. Analyze normal cases plus falsifying examples, check seeds, precision, prompt length and reference reproducibility.

## 4. Execution on H200 x8 and review gates

Use independent one-GPU shards, initially two GPUs per model if available; rebalance toward expensive long-depth Huginn after short-depth runs. Do not assume GPU IDs or launch permission. Pilot 10–20 examples/model before scaling, measure runtime/storage/peak memory, set safe batch sizes. No fixed time limit imposed by research plan, but respect actual scheduling and storage limits. Do not launch long jobs until adapter validated. Save job IDs, checkpoints and resume commands; keep RUN_STATUS updated with expected/completed/failed configs, no silent skipping. Commit implementation and results in separate checkpoints on the experiment branch, not unrelated repos.

Order: preflight -> C0 E0-1 pilot/confirm + E0-2 -> C0 review -> C1-A -> C1-A review -> C1-B -> review -> C1-C (E1-9 first, then targeted E1-10/11/12/13) -> review -> C1-D -> review -> C1-E and final synthesis. At each gate first analyze completed data, check invalid/contradictory results, run targeted follow-up as needed, write stage verdict and stop for researcher review before starting the next category/substage. Do not automatically execute Category 2 or optimize any policy. Long runs are allowed; prefer depth of analysis to breadth of configurations.

Suggested layout (adapt to existing implementation):
- configs/, src/adapters/, scripts/, tests/, analysis/ (runnable analysis), docs/, results/category0/, results/category1/{geometry,predictability,sensitivity,output,synthesis}/.
- RUN_STATUS.md, MANIFEST.json, RESULTS.md (executive synthesis), findings/ (full evidence and counterexamples), figures/ (publication-ready aggregate), local raw/ (gitignored). Record commands/configs/shas so the next agent can reproduce every figure. Do not push raw benchmark text or restricted artifacts to public repo.

## 5. Reporting contract — findings, not a metric dump

At each review gate deliver a short Korean researcher-facing summary, English technical names as useful, with a separate detailed technical appendix. The researcher wants coherent conclusions that simplify the next design stage, not a list of every metric or configuration. Each finding must be evidence-backed, falsifiable, scoped, and actionable; if results do not support a conclusion say inconclusive. No simulated figures presented as evidence.

Final RESULTS.md order:
1. **Executive takeaway (max 5–7 findings total):** what is true, for which model/workload, how strong evidence is (key effect, sample n and CI), counterexample/limit, and why it matters. Label supported / conditional / rejected / unresolved.
2. **Category 0:** two motivation figures/tables only in main text: depth truncation quality loss; sequential bottleneck and available compute headroom. Explicit target regime/no-go.
3. **Category 1:** organize by research implication, not E1-1 through E1-18 chronology. Answer four questions: (a) what trajectory structure is predictable, where does it fail? (b) is state or drift more stable under realistic error, and does that persist cumulatively? (c) which errors recover or harm final output? (d) what is shared vs model-specific and which signals are worth using? Show one coherent figure per key claim; add model comparison matrix only for findings that matter.
4. **Design decisions for next stage:** small table with Predictor (simple vs complex; conditions/evidence), Corrector (Jacobi vs cumulative/limited candidate; conditions/evidence, not final selection), Stride (candidate inference-observable metric and risk, not tuned), Window (potential implications only). Each row includes what NOT to pursue and the single highest-value follow-up if unresolved. If findings conflict, explain mechanism hypothesis and test, do not average contradictions away.
5. **Limitations and unresolved questions:** only major blockers; link the complete appendix, full per-model distributions, raw manifests, exact configs, confidence intervals, negative results and exclusions.

For each stage appendix use RQ -> setup -> evidence -> observation -> counterexamples -> interpretation (explicit hypothesis) -> follow-up -> design implication. Avoid overclaiming novelty; closely related current work includes https://arxiv.org/abs/2609.21383 (prediction dynamics), https://arxiv.org/abs/2502.05171 (Huginn), and https://arxiv.org/abs/2305.16317 (ParaDiGMS). Review original papers before novelty claims. The goal is not to prove a particular solver superior, but to learn what recurrent dynamics enable or constrain efficient parallel depth inference.

**Current deliverable is this protocol, not executed experiments.** All sample sizes, screens, depth references and thresholds above are proposed defaults to validate; log deviations and rationale. Do not fabricate results or move to the next stage merely because a run finished.
