# Looped-latent reasoning POC

**Live interactive atlas:** [https://MeesaJarJar.github.io/LoopedTransformersLatentReasoning/](https://MeesaJarJar.github.io/LoopedTransformersLatentReasoning/)  
**Repository:** [https://github.com/MeesaJarJar/LoopedTransformersLatentReasoning](https://github.com/MeesaJarJar/LoopedTransformersLatentReasoning)

> **About this repository:** `index.html` at the repository root is the GitHub Pages copy of [`LATENT_REASONING_ATLAS.html`](LATENT_REASONING_ATLAS.html) (identical bytes; single-file and fully offline-capable). The repository includes the Phase 1–3 code, results, checkpoints, docs, theory, screenshots and PDFs.

A small, self-contained CPU/GPU PyTorch proof-of-concept for one narrow question:

> Does **weight-looped depth** (one shared Transformer block applied R times before emitting a token) help on specific synthetic tasks that require internal computation without written chain-of-thought (CoT), compared with fair standard Transformers?

The POC also runs two side tests: inference-cost accounting versus an explicit-trace CoT baseline, and sampling diversity + toy linear probes.

**Scope guardrails.** This is not a forecast or trend-fitting exercise. A single high-leverage benchmark point (or a one-off architectural jump) does not establish exponential progress, so this repo does not fit acceleration curves or extrapolate dates. It tests a mechanism on tiny synthetic tasks. Results do not establish real geometric reasoning, open-ended creativity, frontier-model scaling, or real-world misalignment/harm monitoring.

## Phase 3 final interactive atlas

The final single self-contained offline paper is **[LATENT_REASONING_ATLAS.html](LATENT_REASONING_ATLAS.html)** — **9,739,553 bytes (9.29 MiB)**, SHA-256 `5cf7e85a0e3ec7024da6771b82ac2e66ddcdd3ffb5733ecafa36b688957a9ea8`. Open it directly in a browser (no server, network, or local runtime dependencies). It combines the verified Phase 1 evidence with the Phase 2 and Phase 3 extensions: **26 proof cards** (19 Phase 2 + 7 Phase 3), 20 verified references, 33 interactive Plotly charts, five mathematical exhibits, the final Phase 3 clean table-disjoint benchmark and learned-halting results (7 conditions × 3 seeds = 21 runs), the active halting/compute explorer, the implemented real KV-cache cost lab, toy causal patching/corruption monitoring, the implicit-depth negative pilot, the approved **TL;DR — main findings** (11 bullets, including 4 Phase 3 bullets) and **ELI5 — the whole thing in very simple words** (5 paragraphs, including one Phase 3 paragraph, followed by an additive nested five-point ELI5 Phase 3 sub-block inside the same panel) directly beneath the Abstract, the additive **W.O.F.T.** hero verdict badge (“NOT A WASTE OF FUCKING TIME”; “Verdict · Phase 1–3 evidence”) beneath the looping-lattice emblem linking to the claim scorecard, and both chronological lab notebooks (Phase 2 hand-off + Phase 3 continuation) in §10.3.

- `phase2/theory/` — 19 Phase 2 proof cards in six themes, with finite-check scopes and proof-only boundaries.
- `phase3/theory/` — 7 Phase 3 proof cards (D01–D08 checker 8/8 passed; independent re-audit PASS).
- `phase2/literature/` — 20 verified references in five themes.
- `results/phase2/official/` — official three-seed pointer-chasing result (27 runs) plus seed-0 loop-state diagnostics.
- `results/phase2/replication/` and `results/phase2/stretch/` — three-seed graph-colouring replication with optimistic KV-cache sensitivity and the exploratory single-seed D4 stretch.
- `results/phase3/official/` — audited official 3-seed clean table-disjoint + learned-halting run (21 runs; 12,000 train / 2,000 per eval split; disjoint train↔eval tables and prompt keys; CPU 57.1 min; independent audit 0 issues).
- `results/phase3/cost/` — implemented real KV-cache parity verification (89,985/89,986 exact + 1 diagnosed float32 near-tie; tie-aware 100%) and quiet-primary CPU latency benchmark (`phase3-cost-latency-summary-v2`).
- `results/phase3/monitoring/` — toy causal patching, CoT corruption verifier and state-only probe baseline (no safety claim).
- `results/phase3/implicit/` — exploratory single-seed implicit-depth negative pilot (K≤5; not a headline claim).
- `phase3/OFFICIAL_NOTES.md`, `phase3/LAB_NOTEBOOK_PHASE3.md` and `phase2/LAB_NOTEBOOK.md` — audit-updated official notes and the chronological continuation/hand-off notebooks.
- `phase2/paper/` — generator, manifest (`phase3-paper-manifest-v2`), validation harness, final `validation_report.json`, 64 screenshots + 106-page PDF, and provenance.

Final validation: **277/277 checks passed** (offline Playwright/static/loader), 0 console/page errors, 0 warnings, 0 failed/non-file requests (one local `file://` request), 26 theory cards, 2,089 MathJax containers / 0 errors, 33 Plotly charts, 25 fallback tables, 64 screenshots and a 106-page PDF. This includes exact field-by-field reconciliation of all 3,926 embedded informative patching pairs against the CSV, updated cost/trace/caveat copy, and strict additive checks for the nested Phase 3 ELI5 sub-block (existing 11 TL;DR bullets + 5 ELI5 paragraphs unchanged, desktop/mobile/print fit) and the additive W.O.F.T. hero verdict badge (exact copy/order, link resolution, emblem integrity, desktop/mobile/dark-theme/print fit; existing content untouched). The in-paper `phase2/paper/preview.html` is kept identical to the root atlas for this final build.

Rebuild and validate the atlas from the repository root (the author's interpreter was `D:\python312\python.exe`; the commands below use `python`):

```powershell
python phase2\paper\build_paper.py --out LATENT_REASONING_ATLAS.html --phase2-manifest phase2\paper\phase2_manifest.json
python phase2\paper\validate_preview.py --target LATENT_REASONING_ATLAS.html --report phase2\paper\validation_report.json --screenshots-dir phase2\paper\screenshots
```

The Phase 1 documentation below remains the record for the original POC.

## Quick start

Run from the repository root. The commands below use `python`; the author's interpreter was `D:\python312\python.exe`. No packages need to be installed if `requirements.txt` is already satisfied.

```powershell
# Unit tests (41 tests, no training)
python -m pytest -q

# Fast pipeline smoke run (~30-60 s on a free GPU; CPU is slower)
python -m src.run_all --config configs/smoke.json --output-dir results/smoke --force

# Full run (writes results/default/; see "Runtime and outputs")
python -m src.run_all --config configs/default.json
```

Useful options:

```powershell
# Resume: without --force, completed conditions are skipped and partial runs recover
python -m src.run_all --config configs/default.json

# Subsets; diversity automatically runs the coloring experiment first if selected
python -m src.run_all --config configs/default.json --only geometry,coloring
python -m src.run_experiment --config configs/default.json --experiment diversity

# Override output directory or device (auto | cpu | cuda)
python -m src.run_all --config configs/default.json --output-dir results/my_run --device cpu
```

`--force` recomputes existing conditions. Raw per-condition JSON and checkpoints are written as soon as each condition succeeds, so a rerun resumes from the first incomplete condition.

## Repository layout

```
configs/smoke.json        small data/epochs for pipeline checks
configs/default.json      realistic full-run configuration
src/
  tasks_geometry.py       5x5 colored-point geometry task, datasets, constrained decoding
  tasks_coloring.py       6-node graph coloring, DFS trace oracle, budget decoding
  models.py               causal decoder-only Transformer (looped / standard), param matching
  flops.py                analytic inference-FLOPs counter
  train.py                training loop, batching, checkpoints
  probes.py               controlled candidate dataset + logistic probes
  exp_geometry.py         Experiment 1 runner
  exp_coloring.py         Experiment 2 runner
  exp_diversity.py        Experiment 3 runner (diversity + probes)
  summarize.py            CSV/JSON/Markdown aggregation, cost interpolation, plots
  run_all.py              root entry point
  run_experiment.py       single-experiment entry point
tests/                    pytest suite
results/                  generated outputs (tracked research artifacts)
```

## Models and fair baselines

All models are tiny causal decoder-only Transformers with learned token and positional embeddings, pre-LayerNorm blocks, manual causal multi-head self-attention, GELU FFN, final LayerNorm, and an untied LM head. Default width: `d_model=64`, 4 heads, `d_ff=128`, dropout 0. All models are under 0.3M parameters.

| Variant | What it does | Parameters / FLOPs |
|---|---|---|
| `looped_rR` | One shared block applied `R` times with per-loop-step embeddings (zero-initialised). No intermediate text. | Low params; `R` block passes. |
| `std_c_rR` | `R` untied blocks at the same width/FFN. **Compute-matched** baseline. | ~`R`× params; same forward FLOPs as `looped_rR`. |
| `std_p` | One untied block with width and FFN size selected by search to approximately match `looped_r8` parameters. **Parameter-matched** baseline. | Same params as looped, ~1 block of compute. |
| `cot_std_c_r8` (geometry) / `cot_std_c_r8` (coloring) | Standard 8-layer model trained on explicit oracle trace + answer format; evaluated at trace budgets. | Same params as `std_c_r8`; extra generated tokens are counted in FLOPs. |

No single untied baseline can match both parameters and FLOPs of a weight-tied model (parameters and compute scale together with untied depth). The POC therefore reports both `std_c` and `std_p`. A looping benefit requires beating `std_c` at matched compute and should also be read against `std_p`.

Exact parameter counts (also stored in result JSON):

| Task | looper R=1 / 2 / 4 / 8 | std_c R=1 / 2 / 4 / 8 | std_p (search result) | CoT std_c R=8 |
|---|---|---|---|---|
| Geometry (vocab 131, max_seq 24) | 51,968 / 52,032 / 52,160 / 52,416 | 51,904 / 85,376 / 152,320 / 286,208 | 52,680 (`d=56, d_ff=208`, +0.50% vs 52,416) | 286,208 |
| Coloring (vocab 29, max_seq 96) | 43,520 / 43,584 / 43,712 / 43,968 | 43,456 / 76,928 / 143,872 / 277,760 | 44,216 (`d=72, d_ff=80`, +0.56% vs 43,968) | 277,760 |

## Experiment 1 — geometry analogy

**Task.** Each panel A, B, C contains three colored points (colors 0,1,2) on a 5×5 grid. A hidden grid isometry `g` (D4 rotation/reflection + translation) maps A to B. The model must output D = g(C) as three cell tokens (colors implied by position). Panels are ordered by color.

- Inputs are tokenised as panel markers plus color+cell point tokens (no coordinates or transform labels).
- Only samples with non-collinear A and C are generated, so `g` is the unique isometry mapping the coloured points of A to B; `g` is never the identity and C ≠ A.
- **IID** mixture: 50% D4-only transforms (7 non-identity rotation/reflection classes, zero translation) and 50% pure translations (28 classes). **OOD**: 196 held-out composition classes (non-identity D4 + non-zero translation). Classes with fewer than 9 feasible cells are excluded; classes are cycled/shuffled for balance. Duplicate panel instances are excluded across splits with a shared seen-set.
- Direct/latent models emit 3 cell tokens with no written reasoning. The CoT baseline emits a 4-token trace (rotation, reflection, dr, dc), a forced `ANSWER_MARK`, then the 3 cell tokens.

**Metrics.** Exact match and per-cell accuracy on IID and OOD test sets; IID split by family (D4-only vs translation); mean inference FLOPs; CoT trace accuracy. Test sizes in default config: 2,000 IID and 2,000 OOD; train 20,000; val 1,000 (generated, unused by current scripts).

**Expected scope.** OOD is deliberately zero-shot composition: training contains only single components. Near-floor OOD accuracy is a possible (and honest) result; it should not be hidden or read as a bug.

## Experiment 2 — graph-coloring search cost

**Task.** A 6-node graph is encoded as 15 upper-triangle edge bits; the model outputs a 3-coloring (6 color tokens). The graph pool enumerates all 2^15 graphs and keeps unique non-bipartite graphs with **2–12 canonical** valid 3-colorings (up to color permutation) and a DFS trace of at most 40 tokens. The pool has 19,135 graphs. Default splits: 12,000 train / 500 val / 1,000 test, disjoint masks. Random guessing is not near ceiling: about 4% on average across the eligible pool (up to roughly 10% on some graphs).

- **Direct/latent decoding:** six color tokens.
- **CoT trace oracle:** deterministic degree-ordered backtracking DFS. Each trial emits `TRY(vertex,color)` then `CHECK_OK` or `CHECK_FAIL` (alternating, even trace length), followed by `ANSWER_MARK` and the 6-color answer. Traces are 20–36 tokens for eligible graphs.
- **CoT budget protocol:** at inference with budget `T` trace tokens:
  - `T=0`: force-append `ANSWER_MARK` (counted as a format token, no forward call for the forced token) and generate 6 colors.
  - `T>0`: for steps `0..T-1`, allow `{TRY tokens, ANSWER_MARK}` on even steps and `{CHECK_OK, CHECK_FAIL}` on odd steps. If the model emits `ANSWER_MARK`, the trace ends early; if `T` tokens are reached without it, `ANSWER_MARK` is force-appended. Then generate 6 colors.
- **CoT training:** every training graph contributes one full-trace sample (loss on trace + marker + colors) plus, with probability 0.5, one truncated sample (prompt + `trace[:k]` + forced `ANSWER_MARK` -> colors only), with `k` drawn from the configured budgets `{0, 8, 16, 32}` that are smaller than that trace's length. Forced markers at those cutoffs are therefore in-distribution. **Train/inference mismatch:** at inference the model may emit `ANSWER_MARK` voluntarily at any even step, not only at those training cutoffs; this likely matters more for temperature-1 sampling than for greedy evaluation.
- Budgets evaluated: `T ∈ {0, 8, 16, 32, 64}`.

**Metrics.** Greedy test validity rate, mean inference FLOPs per graph, mean generated trace length, marker-forced rate, wall-clock (secondary; raw JSON has train/eval seconds). For coloring, only final-answer validity under constrained syntax is scored; **CoT trace faithfulness/correctness is not evaluated** (unlike geometry, where trace accuracy is reported). **Cost at matched validity:** interpolate across evaluated configurations (looped R sweep, std_c R sweep, CoT budgets). For a target validity, sort points by FLOPs; if bracketing points straddle the target, interpolate validity linearly and FLOPs in `log10(FLOPs)`; if the lowest point already exceeds the target, return that point; otherwise report `reached=false` (never extrapolate). 50% and 80% targets are reported with CoT/looped and CoT/std_c ratios (>1 means CoT costs more FLOPs).

## Experiment 3 — side tests: diversity and toy probes

**Diversity (fixed-valid-sample protocol).** For each of 200 test graphs and each row (looped R=1,2,4,8; `std_p`; `std_c_r8`; CoT budgets 0,8,16,32,64), draw 64 i.i.d. samples at temperature 1.0. Each row uses its own deterministic sampling seed derived from the row ID. Report:
- raw validity rate over all draws;
- fraction of graphs reaching `K=8` valid samples and total valid-target collection fraction;
- among the collected valid samples per graph (first `K=8` valid, or fewer if not enough), conditional unique valid colorings (canonical under color permutation), coverage of the graph's full canonical solution set, and Shannon entropy normalised by `log(min(K, canonical_total))`.

The “given valid” means are averaged over graphs with **at least one** valid sample, **not** only graphs that reached `K=8`; graphs with fewer than `K=8` valid draws contribute fewer samples to those means, and normalised entropy is computed over the collected draws, so it depends on how many valid draws were collected. Because diversity metrics are conditional on collecting valid samples, raw validity and reach-`K` must be read alongside them. Raw validity differs across models; the protocol matches *valid-sample budgets*, not raw validity or temperature. These are narrow graph-coloring diversity proxies, not measures of open-ended novelty or creativity.

**Toy linear probes.** Independent of sampled outputs, controlled candidates are built for probe graphs: all 6 valid color permutations of the oracle coloring plus invalid single-vertex recolorings. These classes are **not balanced** (about 37% of probe candidates are valid). Each candidate is fed in the model's native format:
- direct models: prompt + 6 candidate color tokens;
- CoT model at budget T: prompt + an **oracle-trace prefix** `oracle_trace[:T]` (not the model's own generated trace) + `ANSWER_MARK` + 6 candidate tokens.

The feature is the final-layer hidden state **after the complete candidate answer** (at the last answer token) — not an internal loop state or an online monitoring signal. `sklearn` logistic regression predicts (a) validity (AUROC, accuracy) and (b) each violated edge, evaluated only on graphs that contain that edge (macro average precision/AUROC across evaluable edges). Train/test split is by graph (70/30 by default). These probes are a weak toy proxy for linear decodability only; they say nothing definitive about real-world monitorability, misalignment, or harmful-action detection.

## FLOPs counter

`src/flops.py` counts multiply-adds as 2 FLOPs for one **no-KV-cache** forward pass over `S` tokens with `L` effective blocks (`L=R` for looped, `L=number of layers` for standard):

- per block: QKV projection `6·S·d²`, attention scores `2·S²·d`, attention weighted sum `2·S²·d`, output projection `2·S·d²`, FFN `4·S·d·d_ff` → `8·S·d² + 4·S²·d + 4·S·d·d_ff`;
- LM head over all `S` positions: `2·S·d·V`.

Embeddings, LayerNorm, softmax, GELU, dropout, bias adds, and loop-embedding additions are excluded. Generation without a KV cache requires one forward call per generated token over the growing context; the generators record the actual call path (e.g., 6 direct answer tokens = contexts `P..P+5`; geometry CoT = `P..P+3` for four trace tokens, then `P+5..P+7` after the forced marker). For CoT, early `ANSWER_MARK` stops trace generation; a forced marker still extends the context for the answer calls. Per-example FLOPs use unbatched, unpadded logical context lengths; batch padding is excluded. Unit tests check the formula, positivity/monotonicity, and equality with the actual generation paths for geometry and coloring budgets.

**No-KV-cache accounting caveat.** The reported FLOPs match this repo's implemented no-KV-cache decoding, which re-runs the whole growing prefix on every generated token. A KV-cached implementation would charge far less for the long CoT trace+answer phase, so the official CoT/direct cost ratios (10.91× at 50%, 23.81× vs looped and 25.57× vs std_c at 80%) are implementation-specific and would be smaller under KV-cache decoding. They are analytic matmul counts, not wall-clock, energy, or production-LLM cost measurements.

## Configs, runtime, and outputs

| | `configs/smoke.json` | `configs/default.json` |
|---|---|---|
| Geometry train / IID test / OOD test | 640 / 200 / 200 | 20,000 / 2,000 / 2,000 |
| Geometry latent / CoT epochs | 6 / 4 | 48 / 10 |
| Coloring train / test | 1,200 / 300 | 12,000 / 1,000 |
| Coloring latent / CoT epochs | 12 / 8 | 20 / 16 |
| Diversity graphs × samples, K | 24 × 16, K=4 | 200 × 64, K=8 |
| Diversity CoT budgets | 0, 8, 16, 32 | 0, 8, 16, 32, 64 |

Training uses AdamW (`lr=2e-3`, weight decay 0.01), 5% linear warmup + cosine decay to 5% of LR, gradient clipping 1.0, batch 128 (smoke: 64), fixed training seed (`seed+500` geometry, `seed+600` coloring) across conditions. `device="auto"` selects CUDA only if at least `cuda_min_free_gb` (1.5 GiB) is free; otherwise CPU. A CUDA OOM during a condition/row triggers a warning, cache clear, and a retry of that condition on CPU. Tests and data generation are CPU-friendly; GPU is used when available.

Observed on this PC (RTX 4070; GPU partially shared during some runs):

- Official full run (`results/default`, 2026-12-26, `configs/default.json` unchanged): **20.9 min** total on the RTX 4070 with CUDA auto-selected (2.66 GiB free at start; no CUDA OOM or CPU fallback; geometry 15.1 min, coloring 4.0 min, diversity 1.8 min). See `REPORT.md` and `results/default/summary.md`.
- Smoke run (`results/smoke`): **54.5 s** total on the RTX 4070 with CUDA auto-selected (geometry 8.7 s, coloring 38.6 s, diversity 7.2 s).
- Default-sized validation pilot: **18.6 min** on the RTX 4070 under partial GPU sharing (geometry 12.6 min, coloring 4.5 min, diversity 1.5 min). `results/pilot_validation/` stores only compact summary artifacts (`summary.md`, `summary.json`, CSVs, `run_meta.json`, `run_timings.json`), not raw per-condition JSONs or checkpoints; raw official artifacts are in `results/default/`. See “Results and validation runs” below; this pilot is not the official final run.

Each run writes under its output directory:

- `exp1_geometry/<condition>.json`, `exp2_coloring/<condition>.json` — raw per-condition metrics, model spec, parameter count, loss history, timings, device;
- `checkpoints/exp1_geometry/*.pt`, `checkpoints/exp2_coloring/*.pt` — CPU state dicts + model spec;
- `exp3_side_tests/diversity/<row>.json`, `exp3_side_tests/probes/<row>.json` — per-row diversity/probe metrics and per-graph details;
- `summary.json`, `summary.md`, `exp1_geometry.csv`, `exp2_coloring.csv`, `exp3_diversity.csv`, `exp3_probes.csv`;
- `exp1_accuracy_vs_flops.png`, `exp2_validity_vs_flops.png` when matplotlib is available;
- `run_meta.json` and `run_timings.json`.

## Results and validation runs

The **official full run has completed**: outputs are in `results/default/` and the full write-up is in [`REPORT.md`](REPORT.md). The smoke and pilot checks below are retained for provenance and are not the official results.

- **Official full run** (`configs/default.json` unchanged, seed 20261226, `results/default/`): 20.9 min on CUDA (RTX 4070, 2.66 GiB free at start, no OOM/fallback; geometry 15.1 min, coloring 4.0 min, diversity 1.8 min). Headline outcomes: geometry IID exact match looped R=60.2% / 100.0% / 99.9% / 73.6% for R=1/2/4/8, std_c R=68.0% / 97.5% / 99.9% / 99.7%, std_p 41.2%, CoT 99.8%; OOD zero-shot compositions 0.1–1.9% exact for all rows. Coloring validity: looped 58.3–85.0%, std_c 68.5–91.4%, std_p 79.0%, CoT 45.5% -> 99.3% (T=0 -> 32). Interpolated CoT/direct inference-FLOP ratios: 10.91× at 50% validity; 23.81× vs looped and 25.57× vs std_c at 80% (finite tens-of-times toy ratios under this repo's no-KV-cache accounting, not an acceleration trend or production-LLM cost). Diversity/probes have 11 rows each; see `REPORT.md` for the claim-by-claim scorecard, confounds, and limitations.
- **Unit tests:** 41 passed in ~6 s on CPU (`torch 2.11.0+cu128`, Python 3.12).
- **Smoke run** (`configs/smoke.json`, `results/smoke`, CUDA auto-selected from 10.8 GiB free): 54.5 s total. Artifacts, resume/skip logic, plots, summaries, diversity sampling, and probes all ran. The smoke models are intentionally undertrained: geometry exact match is ~0 and IID cell accuracy 3.7% (near the 4% cell chance level), coloring direct validity is 8–26%, CoT validity 7–10%, so smoke metrics alone are **not** evidence for or against the hypotheses.
- **Default-sized validation pilot** (`configs/default.json`; summary kept in `results/pilot_validation/`, not `results/default/`): 18.6 min on the RTX 4070 under partial GPU sharing. It shows the tasks are learnable at default settings:
  - Geometry IID exact match: looped R = 60.2% / 100.0% / 99.9% / 73.6% for R = 1/2/4/8; std_c R = 67.9% / 97.5% / 99.9% / 99.7%; std_p 41.2%; CoT 99.8%. OOD held-out compositions stayed near floor for all rows (0.1–1.8% exact; 9–21% cell accuracy), i.e. no zero-shot compositional generalization in this tiny setup.
  - Coloring validity: looped 58.3–85.0%, std_c 68.5–91.4%, std_p 79.0%, CoT 50.6% -> 95.1% as trace budget increased from 0 to 32 (saturated by T=32). Interpolated inference cost at 80% validity was 24.3× higher for CoT than looped and 26.1× higher than std_c; at 50% validity both ratios were 8.1×. These are pilot cost ratios on one synthetic task, not an acceleration trend.
  - Diversity and probe summaries are in `results/pilot_validation/summary.md`; the diversity/probe rows were refreshed with the final probe-candidate validity fix after the pilot training run. `results/pilot_validation/` holds compact summary artifacts only (no raw pilot per-condition JSONs or checkpoints); raw official artifacts are in `results/default/`.

No exponential trend fitting, forecasting, or chart extrapolation is performed anywhere in the code or summaries.

## Limitations and interpretation

- **Not a forecast.** No exponential curves, trend fits, or extrapolations are produced; the cost interpolation is only between evaluated configurations.
- **Single seed per condition in the default config.** Results are noisy at this scale; the sweep should not be over-interpreted and R curves can be non-monotonic due to optimisation. Multiple seeds are easy to add by running configs with different `seed` values into different output directories.
- **No single baseline matches both parameter count and FLOPs** for weight-tied vs untied depth; both `std_c` and `std_p` are reported. Loop embeddings add a small number of parameters.
- **Loop/optimisation confound:** all looped R values use the same epochs and LR, which may under-train larger R relative to smaller R or untied models. Parameter-matched `std_p` is chosen for R=8.
- **Zero-shot OOD on geometry** (compositions of seen components) is intentionally hard; low OOD accuracy is a finding about this tiny setup, not proof about composition in general.
- **CoT has extra oracle-trace supervision and protocol caveats:** generated trace tokens and forced markers are included in its FLOPs, and CoT uses an 8-layer standard model. Training cutoffs are drawn from configured budgets `{0, 8, 16, 32}` below the trace length, whereas inference allows `ANSWER_MARK` at any even step; this train/inference mismatch likely matters more for temperature-1 sampling than greedy evaluation. For coloring, CoT trace faithfulness/correctness is not scored; only final-answer validity under constrained syntax is. Cost ratios depend on these architecture and protocol choices.
- **Diversity is conditional and partial:** the “given valid” means cover graphs with at least one valid sample, not only graphs reaching K=8; graphs below K contribute fewer draws, and normalised entropy depends on how many valid draws were collected. Rows use row-specific deterministic sampling seeds, raw validity differs across rows, and graph coloring has at most 12 canonical solutions per graph, so coverage/entropy are bounded.
- **Probes and monitoring caveat:** linear probes use controlled, non-balanced candidates (6 valid permutations + invalid single-vertex recolorings; about 37% valid) and the final-layer hidden state after the complete candidate answer — not internal loop states or an online monitor; CoT probes use oracle-trace prefixes rather than model-generated traces. They are weak toy proxies, and no harmful-action, deception, or misalignment monitoring is implemented or claimed.
- **FLOPs are analytic matmul counts, not measured hardware energy or wall-clock;** padding, embeddings, softmax/LayerNorm, biases and sampling overhead are excluded. They match this repo's no-KV-cache decoding, which re-runs the whole growing prefix at every generated token; KV-cached decoding would charge far less for the long CoT trace+answer phase, so the CoT/direct cost ratios are implementation-specific and would be smaller under KV caching. Wall-clock is noisy on shared hardware.
- **Graph pool/trace conditioning:** eligible graphs are conditioned on 2–12 canonical solutions and deterministic DFS trace length ≤40, so they are not a uniform sample of 6-node graphs.
